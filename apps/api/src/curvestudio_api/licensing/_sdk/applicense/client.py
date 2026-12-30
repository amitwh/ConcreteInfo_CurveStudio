import base64
import contextlib
import hashlib
import json
import os
import platform
import threading
import time
import uuid
from dataclasses import dataclass, field, fields, replace
from datetime import UTC, datetime
from pathlib import Path

import httpx

try:  # PyJWT is the primary verifier; apps without it fall back to cryptography.
    import jwt  # PyJWT
except ImportError:  # pragma: no cover - exercised by the fallback tests
    jwt = None

# Tolerance for system clock rollback before offline verification is rejected (5 minutes).
ROLLBACK_TOLERANCE_MS = 300000


class _TokenError(ValueError):
    """Raised for any malformed or unverifiable licence token."""


class LicenseConfigError(ValueError):
    """Raised when the SDK client lacks credentials its chosen mode requires."""


def _b64url_decode(segment: str) -> bytes:
    padding_needed = (-len(segment)) % 4
    return base64.urlsafe_b64decode(segment + "=" * padding_needed)


def _unverified_header(token: str) -> dict:
    if jwt is not None:
        try:
            return jwt.get_unverified_header(token)
        except Exception as exc:
            raise _TokenError("Malformed token") from exc
    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise _TokenError("Malformed token")
    try:
        header = json.loads(_b64url_decode(parts[0]))
    except (ValueError, TypeError) as exc:
        raise _TokenError("Malformed token") from exc
    if not isinstance(header, dict):
        raise _TokenError("Malformed token")
    return header


def _decode_rs256(
    token: str,
    public_key_pem: str,
    *,
    audience: str | None = None,
    issuer: str | None = None,
) -> dict:
    """Verify an RS256 JWT signature and return its claims (expiry handled by callers).

    ``audience`` and ``issuer`` are checked when configured; when ``None`` (the default)
    those claims are not verified, because the licence service does not always issue them.
    """
    if jwt is not None:
        try:
            return jwt.decode(
                token,
                key=public_key_pem,
                algorithms=["RS256"],
                audience=audience,
                issuer=issuer,
                options={
                    "verify_exp": False,
                    "verify_aud": audience is not None,
                    "verify_iat": False,
                    "verify_nbf": False,
                },
            )
        except Exception as exc:
            raise _TokenError("Invalid token signature or claims") from exc

    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    parts = token.split(".")
    if len(parts) != 3 or not all(parts):
        raise _TokenError("Malformed token")
    header = _unverified_header(token)
    if header.get("alg") != "RS256":
        raise _TokenError("Unsupported token algorithm")
    try:
        signature = _b64url_decode(parts[2])
        payload = json.loads(_b64url_decode(parts[1]))
    except (ValueError, TypeError) as exc:
        raise _TokenError("Malformed token") from exc
    if not isinstance(payload, dict):
        raise _TokenError("Malformed token")
    try:
        key = serialization.load_pem_public_key(public_key_pem.encode())
        key.verify(
            signature,
            f"{parts[0]}.{parts[1]}".encode(),
            padding.PKCS1v15(),
            hashes.SHA256(),
        )
    except (InvalidSignature, ValueError, TypeError) as exc:
        raise _TokenError("Invalid token signature") from exc
    if audience is not None:
        aud = payload.get("aud")
        audiences = [aud] if isinstance(aud, str) else aud
        if not isinstance(audiences, list) or audience not in audiences:
            raise _TokenError("Invalid token audience")
    if issuer is not None and payload.get("iss") != issuer:
        raise _TokenError("Invalid token issuer")
    return payload


def _now_ms() -> int:
    """Current time as epoch milliseconds."""
    return int(time.time() * 1000)


def _parse_iso_datetime(value: object) -> datetime | None:
    """Parse an ISO-8601 timestamp (trailing "Z" accepted) to an aware datetime, or None."""
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed


class LicenseClient:
    """
    Python SDK for AppLicense server.

    Usage:
        client = LicenseClient(
            app_slug="my-app",
            server_url="https://license.example.com",
            public_key_pem=PUBLIC_KEY_PEM,  # pinned by the integrating application
        )
        if not client.activate("XXXX-XXXX-XXXX-XXXX"):
            raise SystemExit("License activation failed")
        result = client.verify()
        if not result:
            raise SystemExit(f"License invalid: {result.reason}")
    """

    def __init__(
        self,
        app_slug: str,
        server_url: str,
        storage_path: str | None = None,
        *,
        public_key_pem: str,
        api_key: str | None = None,
        license_key: str | None = None,
        call_home_grace_seconds: int = 72 * 3600,
        device_fingerprint: str | None = None,
        audience: str | None = None,
        issuer: str | None = None,
    ):
        if api_key and license_key:
            raise LicenseConfigError("Configure exactly one of api_key or license_key")
        self.app_slug = app_slug
        self.server_url = server_url.rstrip("/")
        self.public_key_pem = public_key_pem
        self.api_key = api_key
        self.license_key = license_key
        self.call_home_grace_seconds = call_home_grace_seconds
        self.device_fingerprint = device_fingerprint or self.get_device_fingerprint()
        # Optional JWT claim checks; None means "not configured" and skips the check.
        self.audience = audience
        self.issuer = issuer
        self.storage_path = Path(storage_path or Path.home() / ".applicense" / f"{app_slug}.json")
        self._token: str | None = None
        self._last_seen_at: int | None = None
        self._state_token: str | None = None
        self._state_checked_at: int | None = None
        self._state: dict | None = None
        self.last_verify_result: VerifyResult | None = None
        self._heartbeat_thread: threading.Thread | None = None
        self._heartbeat_stop: threading.Event = threading.Event()
        self._load_stored_token()
        if self._token:
            self._start_heartbeat()

    def _load_stored_token(self):
        if self.storage_path.exists():
            try:
                data = json.loads(self.storage_path.read_text())
                token = data.get("token")
                if isinstance(token, str):
                    self._token = token
                last_seen_at = data.get("last_seen_at")
                if isinstance(last_seen_at, (int, float)) and not isinstance(last_seen_at, bool):
                    self._last_seen_at = int(last_seen_at)
                state_token = data.get("state_token")
                if isinstance(state_token, str):
                    self._state_token = state_token
                state_checked_at = data.get("state_checked_at")
                if isinstance(state_checked_at, (int, float)) and not isinstance(
                    state_checked_at, bool
                ):
                    self._state_checked_at = int(state_checked_at)
                state = data.get("state")
                if isinstance(state, dict):
                    self._state = state
            except json.JSONDecodeError, OSError:
                pass

    def _persist(self):
        """Write all cached state with owner-only (0600) permissions."""
        self.storage_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        payload = json.dumps(
            {
                "token": self._token,
                "last_seen_at": self._last_seen_at,
                "state_token": self._state_token,
                "state_checked_at": self._state_checked_at,
                "state": self._state,
            }
        )
        fd = os.open(self.storage_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        os.chmod(self.storage_path, 0o600)

    def _save_state(self, token: str | None = None):
        """Persist token + last_seen_at with owner-only permissions.

        Called after every successful verification (online or offline) and on
        activation. ``last_seen_at`` is informational only: offline freshness comes from the
        token's signed ``iat``/``nbf`` claims, never from this unsigned file field.
        """
        if token is not None:
            self._token = token
        self._last_seen_at = _now_ms()
        self._persist()

    @staticmethod
    def get_device_fingerprint() -> str:
        raw = f"{platform.system()}{platform.processor()}{hex(uuid.getnode())}"
        return hashlib.sha256(raw.encode()).hexdigest()

    def activate(self, license_key: str, device_name: str | None = None) -> bool:
        """Activate a license key on this device. Returns True on success."""
        resp = httpx.post(
            f"{self.server_url}/api/verify/activate",
            json={
                "key": license_key,
                "app_slug": self.app_slug,
                "device_fingerprint": self.device_fingerprint,
                "device_name": device_name or platform.node(),
                "device_os": platform.system(),
            },
            timeout=10,
        )
        if not 200 <= resp.status_code < 300:
            return False
        data = resp.json()
        if data.get("valid"):
            if self.license_key is None and self.api_key is None:
                self.license_key = license_key
            self._save_state(data["license_jwt"])
            self._start_heartbeat()
            return True
        return False

    def verify(self) -> VerifyResult:
        """Check license validity. Falls back to offline JWT check if server is unreachable."""
        if not self._token:
            return VerifyResult(valid=False, reason="No license token stored")

        # Try online check first
        try:
            resp = httpx.post(
                f"{self.server_url}/api/verify/check",
                json={"app_slug": self.app_slug},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=5,
            )
            if not 200 <= resp.status_code < 300:
                return VerifyResult(
                    valid=False, reason=f"License check failed: HTTP {resp.status_code}"
                )
            data = resp.json()
            if data.get("valid"):
                self._save_state(data["license_jwt"])
                return VerifyResult(valid=True)
            return VerifyResult(valid=False, reason=data.get("message", "License check failed"))
        except Exception:
            pass

        # Offline grace period check
        return self._verify_offline()

    def _verify_offline(self) -> VerifyResult:
        """Verify locally against the application-pinned public key. No network access.

        Checks: exact RS256 algorithm, RS256 signature over the pinned key (and configured
        ``aud``/``iss``), app slug match, signed ``iat``/``nbf`` freshness (a system clock
        moved back past either is refused), grace window, and licence expiry. The public
        key is never read from disk, and the unsigned ``last_seen_at`` storage field is not
        trusted, so a user-supplied storage file cannot forge a valid offline state.
        """
        now = datetime.now(UTC)
        now_ms = _now_ms()

        token = self._token or ""
        try:
            header = _unverified_header(token)
        except _TokenError:
            return VerifyResult(valid=False, reason="Malformed token")
        if header.get("alg") != "RS256":
            return VerifyResult(valid=False, reason="Unsupported token algorithm")

        try:
            payload = _decode_rs256(
                token,
                self.public_key_pem,
                audience=self.audience,
                issuer=self.issuer,
            )
        except _TokenError as exc:
            return VerifyResult(valid=False, reason=str(exc))

        if payload.get("app_slug") != self.app_slug:
            return VerifyResult(valid=False, reason="Token issued for a different application")

        for claim, reason in (
            ("iat", "Token issued in the future"),
            ("nbf", "Token not yet valid"),
        ):
            value = payload.get(claim)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int | float):
                return VerifyResult(valid=False, reason=f"Malformed token {claim}")
            if now_ms + ROLLBACK_TOLERANCE_MS < int(value * 1000):
                return VerifyResult(valid=False, reason=reason)

        grace_until = _parse_iso_datetime(payload.get("grace_until"))
        if grace_until is None:
            return VerifyResult(valid=False, reason="No grace period in token")
        if now >= grace_until:
            return VerifyResult(valid=False, reason="Offline grace period expired")

        expires_at = _parse_iso_datetime(payload.get("expires_at"))
        if expires_at is not None and now >= expires_at:
            return VerifyResult(valid=False, reason="License expired")

        self._save_state()
        return VerifyResult(valid=True, offline=True)

    def info(self) -> dict:
        """
        Read-only license status for UI display — no DB write, no heartbeat update.
        Returns expiry countdown, feature flags, grace window, and seat info.
        Use verify() for enforcement; use info() for display only.
        Returns a dict with keys: valid, status, expires_at, days_remaining,
        grace_until, features, max_activations, last_verified_at, message.
        """
        if not self._token:
            return {"valid": False, "message": "No license token stored"}
        try:
            resp = httpx.get(
                f"{self.server_url}/api/verify/info",
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=5,
            )
            return resp.json()
        except Exception:
            return {"valid": False, "message": "License server unreachable"}

    def list_activations(self) -> dict:
        """
        List all active device activations for this license.
        Useful for "N of M seats in use" UI and presenting devices to deactivate.
        Returns a dict with keys: license_id, max_activations, active_count, activations[].
        Each activation has: id, device_fingerprint, device_name, device_os,
        location_country, location_city, last_verified_at, is_current.
        """
        if not self._token:
            return {"active_count": 0, "activations": []}
        try:
            resp = httpx.get(
                f"{self.server_url}/api/verify/activations",
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=5,
            )
            return resp.json()
        except Exception:
            return {"active_count": 0, "activations": []}

    def deactivate(self) -> bool:
        """Deactivate this device's license. Returns True on success."""
        if not self._token:
            return False
        try:
            resp = httpx.post(
                f"{self.server_url}/api/verify/deactivate",
                json={"app_slug": self.app_slug, "device_fingerprint": self.device_fingerprint},
                headers={"Authorization": f"Bearer {self._token}"},
                timeout=10,
            )
            if resp.status_code == 200:
                if self.storage_path.exists():
                    self.storage_path.unlink()
                self._heartbeat_stop.set()  # Stop the heartbeat
                self._token = None
                self._state_token = None
                self._state_checked_at = None
                self._state = None
                return True
        except Exception:
            pass
        return False

    def _call_home_auth(self) -> tuple[str, dict]:
        """Return the endpoint prefix and auth headers for call-home calls."""
        if not self.api_key and not self.license_key:
            raise LicenseConfigError("api_key or license_key is required for call-home state")
        if self.api_key:
            return "/api/v1/licensing", {"Authorization": f"Bearer {self.api_key}"}
        return "/api/verify", {"X-License-Key": self.license_key}

    def _store_call_home_state(self, data: dict) -> LicenseState:
        self._state_token = data.get("state_token")
        self._state_checked_at = _now_ms()
        self._state = data
        self._persist()
        return LicenseState.from_dict(data)

    def _call_home(
        self,
        action: str,
        subject_type: str,
        subject_value: str | None,
        device_fingerprint: str | None,
        app_version: str | None,
        *,
        license_key: str | None = None,
        timeout: float = 10,
        error_label: str,
    ) -> LicenseState:
        prefix, headers = self._call_home_auth()
        if subject_value is None:
            if subject_type == "device":
                subject_value = device_fingerprint or self.device_fingerprint
            else:
                raise ValueError("subject_value is required for non-device subjects")
        body: dict = {
            "app_slug": self.app_slug,
            "subject": {"type": subject_type, "value": subject_value},
        }
        if device_fingerprint is not None:
            body["device_fingerprint"] = device_fingerprint
        elif subject_type == "device":
            body["device_fingerprint"] = self.device_fingerprint
        if app_version is not None:
            body["app_version"] = app_version
        if license_key is not None:
            body["license_key"] = license_key
        resp = httpx.post(
            f"{self.server_url}{prefix}/{action}",
            json=body,
            headers=headers,
            timeout=timeout,
        )
        if not 200 <= resp.status_code < 300:
            raise RuntimeError(f"Call-home {error_label} failed: HTTP {resp.status_code}")
        return self._store_call_home_state(resp.json())

    def get_state(
        self,
        subject_type: str = "device",
        subject_value: str | None = None,
        device_fingerprint: str | None = None,
        app_version: str | None = None,
        *,
        timeout: float = 10,
    ) -> LicenseState:
        """Fetch current licensing state from the server and cache it."""
        return self._call_home(
            "state",
            subject_type,
            subject_value,
            device_fingerprint,
            app_version,
            timeout=timeout,
            error_label="state",
        )

    def bind(
        self,
        subject_type: str = "device",
        subject_value: str | None = None,
        device_fingerprint: str | None = None,
        app_version: str | None = None,
        license_key: str | None = None,
        *,
        timeout: float = 10,
    ) -> LicenseState:
        """Bind a subject (optionally redeeming a licence key) and cache the new state."""
        return self._call_home(
            "bind",
            subject_type,
            subject_value,
            device_fingerprint,
            app_version,
            license_key=license_key,
            timeout=timeout,
            error_label="bind",
        )

    def verify_state_token(self, token: str | None = None) -> dict:
        """Verify a signed state token offline against the pinned public key."""
        token = token or self._state_token
        if not token:
            raise ValueError("No state token to verify")
        try:
            header = _unverified_header(token)
        except _TokenError as exc:
            raise ValueError("Malformed state token") from exc
        if header.get("alg") != "RS256":
            raise ValueError("Unsupported state token algorithm")
        try:
            claims = _decode_rs256(
                token,
                self.public_key_pem,
                audience=self.audience,
                issuer=self.issuer,
            )
        except _TokenError as exc:
            raise ValueError("Invalid state token signature") from exc
        if claims.get("app_slug") != self.app_slug:
            raise ValueError("State token issued for a different application")
        return claims

    def _verified_cache(self) -> tuple[LicenseState, int] | None:
        """Return (cached state, age in ms) when the cache verifies, else None.

        The state is reconstructed solely from the verified token claims and
        freshness is anchored to the signed ``iat`` claim — unsigned storage
        fields (``state``, ``state_checked_at``) are never trusted.
        """
        if not self._state_token:
            return None
        try:
            claims = self.verify_state_token(self._state_token)
        except ValueError:
            return None
        iat = claims.get("iat")
        if not isinstance(iat, (int, float)) or isinstance(iat, bool):
            return None
        iat_ms = int(iat * 1000)
        now_ms = _now_ms()
        if now_ms + ROLLBACK_TOLERANCE_MS < iat_ms:
            return None
        age_ms = max(0, now_ms - iat_ms)
        return LicenseState.from_claims(claims, self._state_token), age_ms

    def _effective_cached_state(self, cached: LicenseState, age_ms: int) -> LicenseState:
        next_ms = cached.next_check_seconds * 1000
        if age_ms < next_ms:
            return cached
        if not cached.licensed:
            return cached
        if age_ms < next_ms + self.call_home_grace_seconds * 1000:
            return replace(cached, licensed=True, status="grace", reason="call_home_grace")
        return replace(cached, licensed=False, status="unlicensed", reason="call_home_overdue")

    def check_state(
        self,
        subject_type: str = "device",
        subject_value: str | None = None,
        device_fingerprint: str | None = None,
        app_version: str | None = None,
        *,
        force: bool = False,
    ) -> LicenseState:
        """Return cached state while fresh, refresh when due, degrade offline via grace."""
        if subject_type != "device" and subject_value is None:
            raise ValueError("subject_value is required for non-device subjects")
        cached: LicenseState | None = None
        age_ms = 0
        cache = self._verified_cache()
        if cache is not None:
            cached, age_ms = cache
            if not force and age_ms < cached.next_check_seconds * 1000:
                return cached
        try:
            return self.get_state(
                subject_type,
                subject_value,
                device_fingerprint,
                app_version,
            )
        except httpx.HTTPError, RuntimeError:
            if cached is not None:
                return self._effective_cached_state(cached, age_ms)
            raise

    def fetch_integration(
        self,
        slug: str | None = None,
        *,
        timeout: float = 10,
    ) -> dict:
        """Fetch the public integration metadata for an application."""
        resp = httpx.get(
            f"{self.server_url}/api/public/apps/{slug or self.app_slug}/integration",
            timeout=timeout,
        )
        if not 200 <= resp.status_code < 300:
            raise RuntimeError(f"Integration fetch failed: HTTP {resp.status_code}")
        return resp.json()

    def _heartbeat_once(self) -> bool:
        """One heartbeat check; an invalid result forgets the token and stops the thread."""
        result = self.verify()
        self.last_verify_result = result
        if not result.valid:
            self._invalidate_token()
            return False
        return True

    def _invalidate_token(self) -> None:
        """Forget a token a verification rejected so the app no longer reads licensed."""
        self._token = None
        self._last_seen_at = None
        self._heartbeat_stop.set()
        with contextlib.suppress(OSError):
            self.storage_path.unlink(missing_ok=True)

    def stop_heartbeat(self) -> None:
        """Ask the background heartbeat to stop and wait briefly for it to wind down."""
        self._heartbeat_stop.set()
        thread = self._heartbeat_thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2)
        self._heartbeat_thread = None

    def _start_heartbeat(self):
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            return
        self._heartbeat_stop.clear()

        def _heartbeat():
            while not self._heartbeat_stop.wait(86400):  # Returns True when stop is set
                if not self._heartbeat_once():
                    break

        self._heartbeat_thread = threading.Thread(target=_heartbeat, daemon=True)
        self._heartbeat_thread.start()


class VerifyResult:
    """Result of a license verification check."""

    def __init__(self, valid: bool, reason: str | None = None, offline: bool = False):
        self.valid = valid
        self.reason = reason
        self.offline = offline

    def __bool__(self):
        return self.valid

    def __repr__(self):
        return f"VerifyResult(valid={self.valid}, offline={self.offline}, reason={self.reason!r})"


@dataclass
class LicenseState:
    """Licensing state returned by the call-home state/bind endpoints."""

    licensed: bool = False
    status: str = ""
    app_slug: str = ""
    subject_type: str = ""
    subject_value: str = ""
    plan: str | None = None
    features: list = field(default_factory=list)
    seats_used: int = 0
    seat_limit: int | None = None
    expires_at: str | None = None
    grace_until: str | None = None
    next_check_seconds: int = 0
    reason: str = ""
    entitlement_id: str | None = None
    license_id: str | None = None
    state_token: str = ""

    def to_dict(self) -> dict:
        return {item.name: getattr(self, item.name) for item in fields(self)}

    @classmethod
    def from_dict(cls, data: dict) -> LicenseState:
        known = {item.name for item in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})

    @classmethod
    def from_claims(cls, claims: dict, token: str) -> LicenseState:
        """Build cached state from verified state-token claims only."""
        licensed = claims.get("licensed")
        status = claims.get("status")
        app_slug = claims.get("app_slug")
        subject_type = claims.get("subject_type")
        subject_value = claims.get("subject_value")
        plan = claims.get("plan")
        raw_features = claims.get("features")
        features = (
            [item for item in raw_features if isinstance(item, str)]
            if isinstance(raw_features, list)
            else []
        )
        seats_used = claims.get("seats_used")
        seat_limit = claims.get("seat_limit")
        expires_at = claims.get("expires_at")
        grace_until = claims.get("grace_until")
        next_check_seconds = claims.get("next_check_seconds")
        reason = claims.get("reason")
        entitlement_id = claims.get("entitlement_id")
        license_id = claims.get("license_id")
        return cls(
            licensed=licensed if isinstance(licensed, bool) else False,
            status=status if isinstance(status, str) else "",
            app_slug=app_slug if isinstance(app_slug, str) else "",
            subject_type=subject_type if isinstance(subject_type, str) else "",
            subject_value=subject_value if isinstance(subject_value, str) else "",
            plan=plan if isinstance(plan, str) else None,
            features=features,
            seats_used=(
                int(seats_used)
                if isinstance(seats_used, (int, float)) and not isinstance(seats_used, bool)
                else 0
            ),
            seat_limit=(
                int(seat_limit)
                if isinstance(seat_limit, (int, float)) and not isinstance(seat_limit, bool)
                else None
            ),
            expires_at=expires_at if isinstance(expires_at, str) else None,
            grace_until=grace_until if isinstance(grace_until, str) else None,
            next_check_seconds=(
                int(next_check_seconds)
                if isinstance(next_check_seconds, (int, float))
                and not isinstance(next_check_seconds, bool)
                else 0
            ),
            reason=reason if isinstance(reason, str) else "",
            entitlement_id=entitlement_id if isinstance(entitlement_id, str) else None,
            license_id=license_id if isinstance(license_id, str) else None,
            state_token=token,
        )
