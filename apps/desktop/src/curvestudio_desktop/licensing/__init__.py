"""Zero-configuration ConcreteInfo licensing integration for Python apps.

The package ships with its ``config.json`` (app slug, licence server URL,
pinned RS256 public key and call-home cadence) and a vendored copy of the
``applicense`` SDK, so application code only needs::

    from licensing import check_state, activate, require_licensed

Runtime configuration comes from environment variables, all optional except
the credential for the chosen auth path:

- ``LICENSING_KEY``         serial key for on-prem / user-entered activation
- ``LICENSING_API_KEY``     server-side API key (cloud/hosted apps)
- ``LICENSING_SERVER_URL``  override the baked server URL
- ``LICENSING_APP_SLUG``    override the baked app slug
- ``LICENSING_PUBLIC_KEY``  override the pinned public key (PEM)
- ``LICENSING_CALL_HOME_ENFORCED`` boolean override for ``call_home.enforced``
- ``LICENSING_STORAGE_PATH`` cache file location (default ~/.applicense/<slug>.json)
- ``LICENSING_DEVICE_FINGERPRINT`` override the derived device fingerprint
- ``LICENSING_AUDIENCE`` optional expected ``aud`` claim in licence/state tokens
- ``LICENSING_ISSUER`` optional expected ``iss`` claim in licence/state tokens

``aud``/``iss`` verification is disabled unless one of the two expected values is
configured (in ``config.json`` or the environment variables above).
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
from pathlib import Path
from typing import Any

from ._sdk.applicense import LicenseClient, LicenseState, VerifyResult
from ._sdk.applicense.client import LicenseConfigError

__all__ = [
    "LicenseClient",
    "LicenseState",
    "LicensingError",
    "VerifyResult",
    "activate",
    "check_state",
    "config",
    "deactivate",
    "get_client",
    "has_feature",
    "require_licensed",
    "reset_client",
    "set_license_key",
    "state",
    "status",
    "verify",
]

_CONFIG_PATH = Path(__file__).with_name("config.json")
_DEFAULT_CONFIG: dict[str, Any] = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))

_lock = threading.RLock()
_client: LicenseClient | None = None
_client_signature: tuple | None = None
_runtime_license_key: str | None = None


class LicensingError(RuntimeError):
    """Raised when a required licence check fails or cannot be evaluated.

    ``kind`` distinguishes an account/device that is not licensed (``UNLICENSED``) from a
    package whose configuration or credentials are unusable (``MISCONFIGURED``), so callers
    can tell "buy or activate a licence" apart from "this installation is broken".
    """

    UNLICENSED = "unlicensed"
    MISCONFIGURED = "misconfigured"

    def __init__(
        self,
        message: str,
        *,
        state: LicenseState | None = None,
        reason: str | None = None,
        kind: str = "unlicensed",
    ):
        super().__init__(message)
        self.state = state
        self.reason = reason or message
        self.kind = kind

    @property
    def unlicensed(self) -> bool:
        return self.kind == self.UNLICENSED

    @property
    def misconfigured(self) -> bool:
        return self.kind == self.MISCONFIGURED


def _wrapped_error(message: str, exc: Exception) -> LicensingError:
    """Wrap a failure: missing SDK configuration is misconfigured, everything else unlicensed."""
    kind = (
        LicensingError.MISCONFIGURED
        if isinstance(exc, LicenseConfigError)
        else LicensingError.UNLICENSED
    )
    return LicensingError(message, kind=kind)


_BOOL_ENV_NAMES = (
    "LICENSING_CALL_HOME_ENFORCED",
    "CALL_HOME_ENFORCED",
    "call_home.enforced",
)


def _env_bool(names: tuple[str, ...]) -> bool | None:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        value = raw.strip().lower()
        if value in ("1", "true", "yes", "on"):
            return True
        if value in ("0", "false", "no", "off"):
            return False
    return None


def config() -> dict[str, Any]:
    """Return the baked integration config with environment overrides applied."""
    cfg = json.loads(json.dumps(_DEFAULT_CONFIG))
    if os.environ.get("LICENSING_SERVER_URL"):
        cfg["server_url"] = os.environ["LICENSING_SERVER_URL"]
    if os.environ.get("LICENSING_APP_SLUG"):
        cfg["app_slug"] = os.environ["LICENSING_APP_SLUG"]
    if os.environ.get("LICENSING_PUBLIC_KEY"):
        cfg["public_key"] = os.environ["LICENSING_PUBLIC_KEY"]
    enforced = _env_bool(_BOOL_ENV_NAMES)
    if enforced is not None:
        call_home = dict(cfg.get("call_home") or {})
        call_home["enforced"] = enforced
        cfg["call_home"] = call_home
    return cfg


def _resolve_credentials() -> tuple[str | None, str | None]:
    api_key = os.environ.get("LICENSING_API_KEY") or None
    license_key = os.environ.get("LICENSING_KEY") or _runtime_license_key
    if api_key and license_key:
        raise LicensingError(
            "Set only one of LICENSING_API_KEY (server-side) or LICENSING_KEY (serial)",
            kind=LicensingError.MISCONFIGURED,
        )
    return api_key, license_key


def get_client() -> LicenseClient:
    """Return the process-wide configured SDK client (lazily constructed)."""
    global _client, _client_signature
    cfg = config()
    missing = [name for name in ("server_url", "app_slug", "public_key") if not cfg.get(name)]
    if missing:
        raise LicensingError(
            f"Licensing is not configured: missing {', '.join(missing)}",
            kind=LicensingError.MISCONFIGURED,
        )
    api_key, license_key = _resolve_credentials()
    grace_hours = int((cfg.get("call_home") or {}).get("grace_hours") or 72)
    audience = os.environ.get("LICENSING_AUDIENCE") or cfg.get("audience")
    issuer = os.environ.get("LICENSING_ISSUER") or cfg.get("issuer")
    signature = (
        cfg["server_url"],
        cfg["app_slug"],
        cfg["public_key"],
        api_key,
        license_key,
        grace_hours,
        audience,
        issuer,
        os.environ.get("LICENSING_STORAGE_PATH"),
        os.environ.get("LICENSING_DEVICE_FINGERPRINT"),
    )
    with _lock:
        if _client is not None and _client_signature == signature:
            return _client
        if _client is not None:
            with contextlib.suppress(Exception):
                _client.stop_heartbeat()
        _client = LicenseClient(
            app_slug=cfg["app_slug"],
            server_url=cfg["server_url"],
            storage_path=os.environ.get("LICENSING_STORAGE_PATH") or None,
            public_key_pem=cfg["public_key"],
            api_key=api_key,
            license_key=license_key,
            call_home_grace_seconds=grace_hours * 3600,
            device_fingerprint=os.environ.get("LICENSING_DEVICE_FINGERPRINT") or None,
            audience=audience,
            issuer=issuer,
        )
        _client_signature = signature
        return _client


def reset_client() -> None:
    """Drop the cached client (useful after changing credentials in tests)."""
    global _client, _client_signature, _runtime_license_key
    with _lock:
        if _client is not None:
            with contextlib.suppress(Exception):
                _client.stop_heartbeat()
        _client = None
        _client_signature = None
        _runtime_license_key = None


def set_license_key(license_key: str) -> None:
    """Use a user-entered serial key for this process."""
    global _runtime_license_key, _client_signature
    with _lock:
        _runtime_license_key = license_key
        _client_signature = None


def activate(license_key: str, device_name: str | None = None) -> bool:
    """Activate a serial key on this device and cache the resulting token."""
    global _runtime_license_key, _client_signature
    try:
        client = get_client()
        ok = client.activate(license_key, device_name)
    except LicensingError:
        raise
    except Exception as exc:
        raise _wrapped_error(f"License activation failed: {exc}", exc) from exc
    if ok:
        with _lock:
            _runtime_license_key = license_key
            # Rebuild on next access with serial auth for call-home state.
            _client_signature = None
    return bool(ok)


def deactivate() -> bool:
    """Release this device activation on the licence server."""
    try:
        return bool(get_client().deactivate())
    except LicensingError:
        raise
    except Exception as exc:
        raise _wrapped_error(f"License deactivation failed: {exc}", exc) from exc


def verify() -> VerifyResult:
    """Online check with offline grace fallback using the cached licence JWT."""
    try:
        return get_client().verify()
    except LicensingError:
        raise
    except Exception as exc:
        raise _wrapped_error(f"License verification failed: {exc}", exc) from exc


def check_state(
    *,
    subject_type: str = "device",
    subject_value: str | None = None,
    device_fingerprint: str | None = None,
    app_version: str | None = None,
    refresh: bool = False,
) -> LicenseState:
    """Return the signed call-home state, refreshing when due or forced."""
    try:
        return get_client().check_state(
            subject_type=subject_type,
            subject_value=subject_value,
            device_fingerprint=device_fingerprint,
            app_version=app_version,
            force=refresh,
        )
    except LicensingError:
        raise
    except Exception as exc:
        raise _wrapped_error(f"License state unavailable: {exc}", exc) from exc


state = check_state


def status(**kwargs: Any) -> dict[str, Any]:
    """Non-raising status dictionary for health pages and UI badges."""
    try:
        result = check_state(**kwargs)
        return result.to_dict()
    except LicensingError as exc:
        return {
            "licensed": False,
            "status": "unavailable",
            "app_slug": config()["app_slug"],
            "subject_type": kwargs.get("subject_type") or "device",
            "subject_value": kwargs.get("subject_value") or "",
            "plan": None,
            "features": [],
            "seats_used": 0,
            "seat_limit": None,
            "expires_at": None,
            "grace_until": None,
            "next_check_seconds": 0,
            "reason": str(exc),
            "entitlement_id": None,
            "license_id": None,
            "state_token": "",
        }


def require_licensed(**kwargs: Any) -> LicenseState:
    """Raise :class:`LicensingError` unless the current state is licensed."""
    result = check_state(**kwargs)
    if not result.licensed:
        reason = result.reason or result.status or "License required"
        raise LicensingError(
            f"License required: {reason}",
            state=result,
            reason=reason,
            kind=LicensingError.UNLICENSED,
        )
    return result


def has_feature(feature: str, **kwargs: Any) -> bool:
    """True when the current state is licensed and includes ``feature``."""
    try:
        result = check_state(**kwargs)
    except LicensingError:
        return False
    return bool(result.licensed and feature in (result.features or []))
