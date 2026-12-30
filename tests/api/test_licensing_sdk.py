"""The vendored applicense SDK: HTTP status checks, signed freshness, aud/iss, heartbeat
and the wrapper's error classification."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from curvestudio_api import licensing
from curvestudio_api.licensing._sdk.applicense import LicenseClient, LicenseState, VerifyResult
from curvestudio_api.licensing._sdk.applicense import client as sdk
from curvestudio_api.timeutil import utcnow

APP = "curvestudio"
SERVER = "https://licence.example.test"
AUDIENCE = "curvestudio"
ISSUER = "https://licence.example.test"


def _key_pair() -> tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    public_pem = (
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode("ascii")
    )
    return private_pem, public_pem


def _claims(**overrides: Any) -> dict[str, Any]:
    now = utcnow()
    claims: dict[str, Any] = {
        "app_slug": APP,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=1)).timestamp()),
        "grace_until": (now + timedelta(days=7)).isoformat(),
        "expires_at": (now + timedelta(days=30)).isoformat(),
    }
    claims.update(overrides)
    return claims


def _token(private_pem: str, **overrides: Any) -> str:
    return jwt.encode(_claims(**overrides), private_pem, algorithm="RS256")


def _client(tmp_path: Path, public_pem: str, **kwargs: Any) -> LicenseClient:
    return LicenseClient(
        app_slug=APP,
        server_url=SERVER,
        storage_path=str(tmp_path / "licence.json"),
        public_key_pem=public_pem,
        device_fingerprint="test-device",
        **kwargs,
    )


class FakeResponse:
    """A response whose body screams if a caller parses it for a non-2xx status."""

    def __init__(
        self, status_code: int = 200, payload: dict[str, Any] | None = None, *, json_raises=False
    ) -> None:
        self.status_code = status_code
        self._payload = payload
        self._json_raises = json_raises
        self.json_calls = 0

    def json(self) -> dict[str, Any]:
        self.json_calls += 1
        if self._json_raises:
            raise AssertionError("response body parsed despite non-2xx status")
        return self._payload or {}


@pytest.fixture
def keys() -> tuple[str, str]:
    return _key_pair()


def test_activate_returns_false_before_parsing_a_non_2xx_body(
    tmp_path: Path,
    keys: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _private, public = keys
    for status in (400, 500):
        response = FakeResponse(status, {"valid": True}, json_raises=True)
        monkeypatch.setattr(sdk.httpx, "post", lambda *a, _r=response, **k: _r)
        client = _client(tmp_path, public)
        assert client.activate("KEY") is False
        assert response.json_calls == 0
        assert client._token is None


def test_activate_parses_a_2xx_valid_response(
    tmp_path: Path,
    keys: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, public = keys
    token = _token(private)
    response = FakeResponse(200, {"valid": True, "license_jwt": token})
    monkeypatch.setattr(sdk.httpx, "post", lambda *a, **k: response)
    client = _client(tmp_path, public)
    try:
        assert client.activate("KEY") is True
        assert response.json_calls == 1
        assert client._token == token
    finally:
        client.stop_heartbeat()


def test_verify_returns_invalid_before_parsing_a_non_2xx_body(
    tmp_path: Path,
    keys: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, public = keys
    response = FakeResponse(503, json_raises=True)
    monkeypatch.setattr(sdk.httpx, "post", lambda *a, **k: response)
    client = _client(tmp_path, public)
    client._token = _token(private)
    result = client.verify()
    assert not result.valid
    assert result.offline is False
    assert "503" in (result.reason or "")
    assert response.json_calls == 0


def test_verify_acts_on_a_200_invalid_answer(
    tmp_path: Path,
    keys: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, public = keys
    response = FakeResponse(200, {"valid": False, "message": "licence revoked"})
    monkeypatch.setattr(sdk.httpx, "post", lambda *a, **k: response)
    client = _client(tmp_path, public)
    client._token = _token(private)
    result = client.verify()
    assert not result.valid
    assert result.reason == "licence revoked"


def test_offline_verification_ignores_the_unsigned_last_seen_marker(
    tmp_path: Path, keys: tuple[str, str]
) -> None:
    private, public = keys
    client = _client(tmp_path, public)
    client._token = _token(private)
    # A tampered storage file can set last_seen_at arbitrarily far ahead.
    client._last_seen_at = sdk._now_ms() + 10_000_000_000
    result = client._verify_offline()
    assert result.valid and result.offline


def test_offline_verification_rejects_future_signed_iat_and_nbf(
    tmp_path: Path, keys: tuple[str, str]
) -> None:
    private, public = keys
    future = int(utcnow().timestamp()) + 3600
    client = _client(tmp_path, public)

    client._token = _token(private, iat=future)
    refused = client._verify_offline()
    assert not refused.valid
    assert "future" in (refused.reason or "")

    client._token = _token(private, nbf=future)
    refused = client._verify_offline()
    assert not refused.valid
    assert "not yet valid" in (refused.reason or "")


def test_audience_and_issuer_are_checked_only_when_configured(
    tmp_path: Path, keys: tuple[str, str]
) -> None:
    private, public = keys
    # Unconfigured: a token without aud/iss is accepted (the documented default).
    plain = _client(tmp_path / "plain", public)
    plain._token = _token(private)
    assert plain._verify_offline().valid

    configured = _client(tmp_path / "configured", public, audience=AUDIENCE, issuer=ISSUER)
    configured._token = _token(private, aud=AUDIENCE, iss=ISSUER)
    assert configured._verify_offline().valid

    configured._token = _token(private, aud="other-app", iss=ISSUER)
    assert not configured._verify_offline().valid

    configured._token = _token(private, aud=AUDIENCE, iss="https://other.test")
    assert not configured._verify_offline().valid

    configured._token = _token(private)  # missing both claims
    assert not configured._verify_offline().valid


def test_audience_and_issuer_are_checked_on_the_cryptography_fallback(
    keys: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    private, public = keys
    good = _token(private, aud=AUDIENCE, iss=ISSUER)
    bad_aud = _token(private, aud="other-app", iss=ISSUER)
    bad_iss = _token(private, aud=AUDIENCE, iss="https://other.test")
    monkeypatch.setattr(sdk, "jwt", None)
    claims = sdk._decode_rs256(good, public, audience=AUDIENCE, issuer=ISSUER)
    assert claims["aud"] == AUDIENCE
    for bad in (bad_aud, bad_iss, _token(private)):
        with pytest.raises(sdk._TokenError):
            sdk._decode_rs256(bad, public, audience=AUDIENCE, issuer=ISSUER)


def test_heartbeat_clears_an_invalid_verification_and_stops(
    tmp_path: Path,
    keys: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    private, public = keys
    client = _client(tmp_path, public)
    client._token = _token(private)
    client.storage_path.write_text('{"token":"x"}', encoding="utf-8")
    monkeypatch.setattr(client, "verify", lambda: VerifyResult(valid=False, reason="revoked"))
    assert not client._heartbeat_stop.is_set()

    assert client._heartbeat_once() is False
    assert client._token is None
    assert not client.storage_path.exists()
    assert client._heartbeat_stop.is_set()
    assert client.last_verify_result is not None
    assert not client.last_verify_result.valid


def test_heartbeat_keeps_a_valid_verification(
    tmp_path: Path, keys: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    private, public = keys
    client = _client(tmp_path, public)
    token = _token(private)
    client._token = token
    monkeypatch.setattr(client, "verify", lambda: VerifyResult(valid=True))
    assert client._heartbeat_once() is True
    assert client._token == token
    assert not client._heartbeat_stop.is_set()


def test_licensing_error_separates_unlicensed_from_misconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LICENSING_API_KEY", "server-key")
    monkeypatch.setenv("LICENSING_KEY", "serial-key")
    licensing.reset_client()
    try:
        with pytest.raises(licensing.LicensingError) as both:
            licensing.get_client()
        assert both.value.misconfigured
        assert both.value.kind == licensing.LicensingError.MISCONFIGURED
        assert not both.value.unlicensed
    finally:
        licensing.reset_client()

    monkeypatch.delenv("LICENSING_API_KEY", raising=False)
    monkeypatch.delenv("LICENSING_KEY", raising=False)
    monkeypatch.setattr(
        licensing,
        "config",
        lambda: {"server_url": "", "app_slug": APP, "public_key": "PEM"},
    )
    with pytest.raises(licensing.LicensingError) as missing:
        licensing.get_client()
    assert missing.value.misconfigured
    assert "server_url" in str(missing.value)


def test_require_licensed_is_unlicensed_not_misconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = LicenseState(licensed=False, status="unlicensed", reason="expired")

    class FakeClient:
        def check_state(self, **kwargs: Any) -> LicenseState:
            return state

    monkeypatch.setattr(licensing, "get_client", lambda: FakeClient())
    with pytest.raises(licensing.LicensingError) as refusal:
        licensing.require_licensed()
    assert refusal.value.unlicensed
    assert refusal.value.kind == licensing.LicensingError.UNLICENSED
    assert not refusal.value.misconfigured
    assert refusal.value.state is state


def test_both_vendored_copies_stay_identical() -> None:
    repo = Path(__file__).resolve().parents[2]
    api = repo / "apps/api/src/curvestudio_api/licensing"
    desktop = repo / "apps/desktop/src/curvestudio_desktop/licensing"
    for relative in ("_sdk/applicense/client.py", "__init__.py"):
        assert (api / relative).read_bytes() == (desktop / relative).read_bytes(), relative
