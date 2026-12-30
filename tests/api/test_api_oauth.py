"""Social sign-in: providers, PKCE start, callback, single-use exchange, error redirects."""

import base64
import hashlib
import logging
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import pytest
from alembic import command
from api_test_helpers import PASSWORD, make_settings, new_email
from fastapi.testclient import TestClient
from sqlalchemy import Engine, func, inspect, select, update

from curvestudio_api import oauth
from curvestudio_api.app import create_app
from curvestudio_api.migrations import _config, current_revision, upgrade_to_head
from curvestudio_api.orm import AuditLog, OAuthCode, OAuthIdentity, User
from curvestudio_api.security import hash_password
from curvestudio_api.settings import Settings
from curvestudio_api.timeutil import utcnow

API = "/api/v1"
COOKIE = "oauth_flow"
APP_URL = "http://localhost:5173"  # Settings.app_url default
GOOGLE_AUTHORIZE = "https://accounts.google.com/o/oauth2/v2/auth"


def oauth_settings(settings_factory: Callable[..., Settings], **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "oauth_google_client_id": "google-client",
        "oauth_google_client_secret": "google-secret",
        "oauth_microsoft_client_id": "microsoft-client",
        "oauth_microsoft_client_secret": "microsoft-secret",
        "oauth_microsoft_tenant": "common",
        "oauth_linkedin_client_id": "linkedin-client",
        "oauth_linkedin_client_secret": "linkedin-secret",
    }
    values.update(overrides)
    return settings_factory(**values)


@pytest.fixture
def provider_calls(monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, Any]]:
    """Replace the network with token and userinfo payloads the test controls."""
    payloads: dict[str, dict[str, Any]] = {
        "token": {"access_token": "provider-access-token"},
        "identity": {},
    }

    def fake_http_json(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del data, headers
        if url.lower().endswith("token"):  # every provider token endpoint ends in "token"
            return dict(payloads["token"])
        return dict(payloads["identity"])

    monkeypatch.setattr(oauth, "_http_json", fake_http_json)
    return payloads


def start(client: TestClient, provider: str = "google") -> tuple[str, str]:
    """Start a flow; returns the provider location and its state."""
    response = client.get(f"{API}/auth/oauth/{provider}/start", follow_redirects=False)
    assert response.status_code == 302, response.text
    location = response.headers["location"]
    return location, parse_qs(urlparse(location).query)["state"][0]


def callback(
    client: TestClient,
    provider: str,
    *,
    state: str,
    code: str | None = "auth-code",
    **extra: str,
) -> Any:
    params: dict[str, str] = {"state": state, **extra}
    if code is not None:
        params["code"] = code
    return client.get(
        f"{API}/auth/oauth/{provider}/callback", params=params, follow_redirects=False
    )


def exchange_code_from(location: str) -> str:
    return parse_qs(urlparse(location).query)["code"][0]


def stored_identities(
    client: TestClient, provider: str, subject: str | None = None
) -> list[tuple[str, Any, str | None]]:
    """``(subject, user_id, issuer)`` for the provider's stored identities."""
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        query = select(OAuthIdentity).where(OAuthIdentity.provider == provider)
        if subject is not None:
            query = query.where(OAuthIdentity.subject == subject)
        return [(row.subject, row.user_id, row.issuer) for row in db.scalars(query)]


def stored_user(client: TestClient, email: str) -> dict[str, Any] | None:
    """A snapshot of the account at ``email``, read after the request finished."""
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        user = db.scalar(select(User).where(func.lower(User.email) == email))
        if user is None:
            return None
        return {
            "id": user.id,
            "email": user.email,
            "password_hash": user.password_hash,
            "email_verified_at": user.email_verified_at,
            "is_active": user.is_active,
        }


def test_providers_lists_only_configured_providers(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
) -> None:
    empty = client_factory(settings_factory())
    assert empty.get(f"{API}/auth/oauth/providers").json() == {"providers": []}

    google_only = client_factory(
        oauth_settings(
            settings_factory,
            oauth_microsoft_client_id="",
            oauth_microsoft_client_secret="",
            oauth_linkedin_client_id="",
            oauth_linkedin_client_secret="",
        )
    )
    listed = google_only.get(f"{API}/auth/oauth/providers")
    assert listed.status_code == 200
    assert listed.json() == {"providers": ["google"]}


def test_microsoft_scopes_are_oidc_only() -> None:
    """Microsoft needs only openid/email/profile for the userinfo read (OAUTH_SETUP.md)."""
    assert oauth._PROVIDERS["microsoft"].scopes == "openid email profile"
    assert oauth._PROVIDERS["google"].scopes == "openid email profile"
    assert oauth._PROVIDERS["linkedin"].scopes == "openid profile email"


def test_start_redirects_with_state_and_pkce_and_sets_the_flow_cookie(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    response = client.get(f"{API}/auth/oauth/google/start", follow_redirects=False)

    assert response.status_code == 302
    parsed = urlparse(response.headers["location"])
    assert f"{parsed.scheme}://{parsed.netloc}{parsed.path}" == GOOGLE_AUTHORIZE
    query = parse_qs(parsed.query)
    assert query["response_type"] == ["code"]
    assert query["client_id"] == ["google-client"]
    assert query["redirect_uri"] == [f"{APP_URL}/api/v1/auth/oauth/google/callback"]
    assert query["scope"] == ["openid email profile"]
    assert query["code_challenge_method"] == ["S256"]

    set_cookie = response.headers["set-cookie"]
    assert "HttpOnly" in set_cookie
    assert f"{COOKIE}=" in set_cookie

    value = response.cookies.get(COOKIE)
    assert value is not None
    provider, state, verifier = value.split(":")
    assert provider == "google"
    assert state == query["state"][0]
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    )
    assert query["code_challenge"] == [challenge]


def test_google_callback_exchanges_a_single_use_code_for_tokens(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    provider_calls["identity"] = {
        "sub": "google-sub",
        "email": email,
        "email_verified": True,
        "name": "Grace Hopper",
    }
    _, state = start(client)
    redirect = callback(client, "google", state=state)

    assert redirect.status_code == 302
    location = redirect.headers["location"]
    assert location.startswith(f"{APP_URL}/oauth/callback?code=")
    raw = exchange_code_from(location)
    assert client.cookies.get(COOKIE) is None  # the flow cookie is cleared

    exchanged = client.post(f"{API}/auth/oauth/exchange", json={"code": raw})
    assert exchanged.status_code == 200
    tokens = exchanged.json()
    assert tokens["token_type"] == "bearer"
    me = client.get(f"{API}/me", headers={"Authorization": f"Bearer {tokens['access_token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == email
    assert me.json()["email_verified"] is True
    assert me.json()["name"] == "Grace Hopper"

    reused = client.post(f"{API}/auth/oauth/exchange", json={"code": raw})
    assert reused.status_code == 400
    assert reused.json()["error"] == "INVALID_TOKEN"
    assert reused.json()["message"] == "this sign-in link is invalid or has expired"

    # The random, unknowable stored hash means password sign-in cannot be used.
    refused = client.post(f"{API}/auth/login", json={"email": email, "password": PASSWORD})
    assert refused.status_code == 401


def test_an_existing_accounts_email_is_refused_under_the_common_microsoft_tenant(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """The nOAuth hole: Microsoft's address claim is attacker-controlled under "common".

    A token naming a registered account's address is refused with ``email_in_use``; the
    account, its password and its tokens are untouched, and no identity is stored.
    """
    client = client_factory(oauth_settings(settings_factory))  # tenant: common
    email = new_email()
    assert (
        client.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD}).status_code
        == 201
    )
    login = client.post(f"{API}/auth/login", json={"email": email, "password": PASSWORD})
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    before = stored_user(client, email)
    assert before is not None

    provider_calls["identity"] = {
        "sub": "microsoft-impostor",
        "email": email.upper(),
        "email_verified": True,
        "tid": "attacker-tenant",
        "name": "Impostor",
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"{APP_URL}/login?oauth_error=email_in_use"
    assert stored_identities(client, "microsoft") == []
    assert stored_user(client, email) == before
    assert client.get(f"{API}/me", headers=headers).status_code == 200


def test_a_verified_google_address_links_an_existing_account_once(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """Google verifies the address and only its owner controls it, so it may link once."""
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    assert (
        client.post(f"{API}/auth/register", json={"email": email, "password": PASSWORD}).status_code
        == 201
    )
    before = stored_user(client, email)
    assert before is not None

    provider_calls["identity"] = {
        "sub": "google-owner",
        "email": email,
        "email_verified": True,
        "name": "Owner",
    }
    _, state = start(client, "google")
    redirect = callback(client, "google", state=state)
    assert redirect.status_code == 302
    assert redirect.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")
    identities = stored_identities(client, "google")
    assert len(identities) == 1
    subject, user_id, _issuer = identities[0]
    assert subject == "google-owner" and user_id == before["id"]
    assert stored_user(client, email) == before  # the address and password are untouched
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        actions = [row.action for row in db.scalars(select(AuditLog))]
        assert "auth.oauth_link" in actions
    # From now on the subject signs in, also when the provider's address changed.
    provider_calls["identity"] = {
        "sub": "google-owner",
        "email": new_email(),
        "email_verified": True,
        "name": "Owner",
    }
    _, state = start(client, "google")
    again = callback(client, "google", state=state)
    assert again.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")


def test_the_same_subject_signs_in_again_even_when_the_provider_email_changes(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """A new subject and address create an account plus its identity row; the identity — never
    the address — is what a later sign-in matches, so a changed provider e-mail still lands on
    the same account."""
    client = client_factory(oauth_settings(settings_factory))
    first_email = new_email()
    provider_calls["identity"] = {
        "sub": "google-stable-subject",
        "email": first_email,
        "email_verified": True,
        "name": "Grace Hopper",
        "iss": "https://accounts.google.com",
    }
    _, state = start(client)
    redirect = callback(client, "google", state=state)
    first = client.post(
        f"{API}/auth/oauth/exchange",
        json={"code": exchange_code_from(redirect.headers["location"])},
    )
    assert first.status_code == 200
    first_me = client.get(
        f"{API}/me", headers={"Authorization": f"Bearer {first.json()['access_token']}"}
    ).json()
    user_id = first_me["id"]
    assert first_me["email"] == first_email

    stored = stored_identities(client, "google", "google-stable-subject")
    assert len(stored) == 1
    assert str(stored[0][1]) == user_id
    assert stored[0][2] == "https://accounts.google.com"

    # The provider now reports a different address for the same subject.
    provider_calls["identity"] = {
        "sub": "google-stable-subject",
        "email": new_email(),
        "email_verified": True,
        "name": "Grace Hopper",
    }
    _, state = start(client)
    redirect = callback(client, "google", state=state)
    second = client.post(
        f"{API}/auth/oauth/exchange",
        json={"code": exchange_code_from(redirect.headers["location"])},
    )
    assert second.status_code == 200
    second_me = client.get(
        f"{API}/me", headers={"Authorization": f"Bearer {second.json()['access_token']}"}
    ).json()
    assert second_me["id"] == user_id
    # The account's address does not follow the provider's claim.
    assert second_me["email"] == first_email
    assert len(stored_identities(client, "google", "google-stable-subject")) == 1


def test_a_new_subject_and_email_creates_an_account_and_an_identity(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    provider_calls["identity"] = {
        "sub": "microsoft-new-subject",
        "email": email,
        "email_verified": True,
        "name": "New Person",
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")

    user = stored_user(client, email)
    assert user is not None
    stored = stored_identities(client, "microsoft", "microsoft-new-subject")
    assert len(stored) == 1
    assert str(stored[0][1]) == str(user["id"])
    assert stored[0][2] is None


def test_an_unverified_microsoft_claim_creates_an_unverified_account(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """Under the ``common`` tenant an absent ``email_verified`` is not a verification."""
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    provider_calls["identity"] = {"sub": "ms-unverified", "email": email, "name": "Unverified"}
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")

    user = stored_user(client, email)
    assert user is not None
    assert user["email_verified_at"] is None


def test_an_unverified_microsoft_claim_is_refused_when_verification_is_required(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """Under the ``common`` tenant an absent ``email_verified`` is not a verification, and
    with verification required it must not create an account or bind an identity."""
    client = client_factory(oauth_settings(settings_factory, require_email_verification=True))
    email = new_email()
    provider_calls["identity"] = {"sub": "ms-unverified-blocked", "email": email, "name": "New"}
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"{APP_URL}/login?oauth_error=email_unverified"
    assert client.cookies.get(COOKIE) is None
    assert stored_user(client, email) is None
    assert stored_identities(client, "microsoft") == []


def test_a_bound_identity_with_an_unverified_claim_is_refused_when_verification_is_required(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """Pre-hijack: an identity bound to a verified account must not sign in on an unverified
    claim (e.g. after the owner reset their password but the identity stayed bound)."""
    client = client_factory(oauth_settings(settings_factory, require_email_verification=True))
    email = new_email()
    now = utcnow()
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        user = User(
            email=email,
            password_hash=hash_password(PASSWORD),
            name="Owner",
            email_verified_at=now,
        )
        db.add(user)
        db.flush()
        user_id = user.id
        db.add(
            OAuthIdentity(
                user_id=user_id,
                provider="microsoft",
                subject="ms-bound-unverified",
                issuer=None,
            )
        )
        db.commit()

    provider_calls["identity"] = {
        "sub": "ms-bound-unverified",
        "email": email,
        "name": "Owner",
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"{APP_URL}/login?oauth_error=email_unverified"
    assert client.cookies.get(COOKIE) is None
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        assert db.scalars(select(OAuthCode)).all() == []
        assert db.scalars(select(OAuthIdentity)).all()[0].user_id == user_id


def test_a_verified_microsoft_claim_marks_the_account_verified(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    provider_calls["identity"] = {
        "sub": "ms-verified",
        "email": email,
        "email_verified": True,
        "name": "Verified",
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")

    user = stored_user(client, email)
    assert user is not None
    assert user["email_verified_at"] is not None


def test_microsoft_token_from_another_tenant_is_refused(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(
        oauth_settings(settings_factory, oauth_microsoft_tenant="pinned-tenant")
    )
    email = new_email()
    provider_calls["identity"] = {
        "sub": "ms-other-tenant",
        "email": email,
        "tid": "other-tenant",
        "email_verified": True,
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"{APP_URL}/login?oauth_error=provider"
    assert stored_identities(client, "microsoft") == []
    assert stored_user(client, email) is None


def test_microsoft_token_from_the_pinned_tenant_is_accepted(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """With no ``tid`` the issuer's tenant segment decides; the pinned tenant vouches for an
    absent ``email_verified`` claim."""
    client = client_factory(
        oauth_settings(settings_factory, oauth_microsoft_tenant="pinned-tenant")
    )
    email = new_email()
    provider_calls["identity"] = {
        "sub": "ms-pinned",
        "email": email,
        "iss": "https://login.microsoftonline.com/pinned-tenant/v2.0",
    }
    _, state = start(client, "microsoft")
    redirect = callback(client, "microsoft", state=state)
    assert redirect.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")

    user = stored_user(client, email)
    assert user is not None
    assert user["email_verified_at"] is not None
    assert len(stored_identities(client, "microsoft", "ms-pinned")) == 1


def test_migration_0018_round_trip(tmp_path: Path) -> None:
    engine: Engine = create_app(make_settings(tmp_path)).state.ctx.engine
    upgrade_to_head(engine)
    assert current_revision(engine) == "0021"
    assert "oauth_identities" in inspect(engine).get_table_names()
    columns = {column["name"] for column in inspect(engine).get_columns("oauth_identities")}
    assert columns == {
        "id",
        "user_id",
        "provider",
        "subject",
        "issuer",
        "created_at",
        "updated_at",
    }
    unique = {
        tuple(constraint["column_names"])
        for constraint in inspect(engine).get_unique_constraints("oauth_identities")
    }
    assert ("provider", "subject") in unique
    assert ("user_id",) in unique
    indexes = {index["name"] for index in inspect(engine).get_indexes("oauth_identities")}
    assert "ix_oauth_identities_user_id" in indexes

    command.downgrade(_config(engine), "0017")
    assert current_revision(engine) == "0017"
    assert "oauth_identities" not in inspect(engine).get_table_names()

    upgrade_to_head(engine)
    assert current_revision(engine) == "0021"
    assert "oauth_identities" in inspect(engine).get_table_names()


def test_state_mismatch_redirects_to_login_and_clears_the_cookie(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    _, state = start(client)

    mismatch = callback(client, "google", state="not-the-state")
    assert mismatch.status_code == 302
    assert mismatch.headers["location"] == f"{APP_URL}/login?oauth_error=state"
    assert client.cookies.get(COOKIE) is None

    _, state = start(client)
    cross_provider = callback(client, "microsoft", state=state)
    assert cross_provider.headers["location"] == f"{APP_URL}/login?oauth_error=state"


def test_provider_error_redirects_to_login(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    _, state = start(client)

    denied = callback(client, "google", state=state, code=None, error="access_denied")
    assert denied.status_code == 302
    assert denied.headers["location"] == f"{APP_URL}/login?oauth_error=provider"


def test_callback_log_carries_the_provider_error_code(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The provider's own error code (AADSTS…) must reach the callback warning log."""

    def failing(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del url, data, headers
        raise oauth.OAuthError(
            "the provider returned HTTP 401 (invalid_client: AADSTS7000215: "
            "Invalid client secret is provided.)"
        )

    client = client_factory(oauth_settings(settings_factory))
    monkeypatch.setattr(oauth, "_http_json", failing)
    _, state = start(client, "microsoft")

    with caplog.at_level(logging.WARNING, logger="curvestudio_api.routers.oauth"):
        redirect = callback(client, "microsoft", state=state)

    assert redirect.status_code == 302
    assert redirect.headers["location"] == f"{APP_URL}/login?oauth_error=provider"
    assert "AADSTS7000215" in caplog.text


def test_unverified_google_identity_is_rejected(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    provider_calls["identity"] = {
        "sub": "google-sub",
        "email": new_email(),
        "email_verified": False,
        "name": "Unverified",
    }
    _, state = start(client)

    rejected = callback(client, "google", state=state)
    assert rejected.status_code == 302
    assert rejected.headers["location"] == f"{APP_URL}/login?oauth_error=provider"


def test_microsoft_identity_without_email_is_rejected(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    provider_calls["identity"] = {"sub": "microsoft-sub", "name": "No Email"}
    _, state = start(client, "microsoft")

    rejected = callback(client, "microsoft", state=state)
    assert rejected.status_code == 302
    assert rejected.headers["location"] == f"{APP_URL}/login?oauth_error=provider"


def test_microsoft_identity_is_accepted_when_it_returns_an_email(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    # No email_verified claim: Microsoft vouches for the address by policy.
    provider_calls["identity"] = {"sub": "microsoft-sub", "email": email, "name": "Satya Nadella"}
    _, state = start(client, "microsoft")

    accepted = callback(client, "microsoft", state=state)
    assert accepted.status_code == 302
    assert accepted.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")


def test_microsoft_identity_falls_back_to_preferred_username(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    """Personal Microsoft accounts may carry the address in ``preferred_username``."""
    client = client_factory(oauth_settings(settings_factory))
    email = new_email()
    provider_calls["identity"] = {
        "sub": "microsoft-personal-sub",
        "preferred_username": email,
        "name": "Personal Account",
    }
    _, state = start(client, "microsoft")

    accepted = callback(client, "microsoft", state=state)
    assert accepted.status_code == 302
    assert accepted.headers["location"].startswith(f"{APP_URL}/oauth/callback?code=")


def test_start_for_a_disabled_or_unknown_provider_is_404(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
) -> None:
    client = client_factory(
        oauth_settings(
            settings_factory,
            oauth_linkedin_client_id="",
            oauth_linkedin_client_secret="",
        )
    )
    for provider in ("linkedin", "github"):
        response = client.get(f"{API}/auth/oauth/{provider}/start", follow_redirects=False)
        assert response.status_code == 404, provider


def test_exchange_rejects_an_expired_code(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    provider_calls: dict[str, dict[str, Any]],
) -> None:
    client = client_factory(oauth_settings(settings_factory))
    provider_calls["identity"] = {
        "sub": "google-sub",
        "email": new_email(),
        "email_verified": True,
        "name": "Late",
    }
    _, state = start(client)
    redirect = callback(client, "google", state=state)
    raw = exchange_code_from(redirect.headers["location"])
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        db.execute(update(OAuthCode).values(expires_at=utcnow() - timedelta(seconds=1)))
        db.commit()

    expired = client.post(f"{API}/auth/oauth/exchange", json={"code": raw})
    assert expired.status_code == 400
    assert expired.json()["error"] == "INVALID_TOKEN"
    assert expired.json()["message"] == "this sign-in link is invalid or has expired"


def test_http_error_keeps_the_provider_reason(monkeypatch) -> None:
    """The token error body names the cause (AADSTS…); it must reach the callback log."""
    import io
    import json
    import urllib.error

    from curvestudio_api import oauth as oauth_module

    body = json.dumps(
        {"error": "invalid_client", "error_description": "AADSTS7000215: Invalid client secret"}
    ).encode()

    def failing(*args: object, **kwargs: object) -> object:
        raise urllib.error.HTTPError(
            "https://example.test", 401, "Unauthorized", {}, io.BytesIO(body)
        )

    monkeypatch.setattr(oauth_module.urllib.request, "urlopen", failing)
    with pytest.raises(oauth_module.OAuthError) as caught:
        oauth_module._http_json("https://example.test", data={"grant_type": "authorization_code"})
    assert "HTTP 401" in str(caught.value)
    assert "invalid_client" in str(caught.value)
    assert "AADSTS7000215" in str(caught.value)


def test_exchange_error_keeps_the_cause_text(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token endpoint's failure reason rides along in the exchange error message."""

    def failing(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del url, data, headers
        raise oauth.OAuthError("the provider returned HTTP 502")

    monkeypatch.setattr(oauth, "_http_json", failing)
    settings = oauth_settings(settings_factory)
    with pytest.raises(oauth.OAuthExchangeError) as caught:
        oauth.exchange_code(
            "microsoft",
            settings,
            "auth-code",
            oauth.callback_url(settings, "microsoft"),
            "verifier",
        )
    message = str(caught.value)
    assert "rejected the token exchange" in message
    assert "HTTP 502" in message


def test_exchange_error_keeps_network_cause(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del url, data, headers
        raise oauth.OAuthError("could not reach the provider")

    monkeypatch.setattr(oauth, "_http_json", unreachable)
    settings = oauth_settings(settings_factory)
    with pytest.raises(oauth.OAuthExchangeError) as caught:
        oauth.exchange_code(
            "microsoft",
            settings,
            "auth-code",
            oauth.callback_url(settings, "microsoft"),
            "verifier",
        )
    message = str(caught.value)
    assert "rejected the token exchange" in message
    assert "could not reach the provider" in message


def test_exchange_error_logs_when_no_access_token(
    settings_factory: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A token response without ``access_token`` still names the rejected exchange."""

    def no_token(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del url, data, headers
        return {"token_type": "bearer"}

    monkeypatch.setattr(oauth, "_http_json", no_token)
    settings = oauth_settings(settings_factory)
    with pytest.raises(oauth.OAuthExchangeError) as caught:
        oauth.exchange_code(
            "microsoft",
            settings,
            "auth-code",
            oauth.callback_url(settings, "microsoft"),
            "verifier",
        )
    assert "rejected the token exchange" in str(caught.value)


def test_identity_error_keeps_the_cause_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """The userinfo failure reason rides along in the identity error message."""

    def failing(
        url: str, data: dict[str, str] | None = None, headers: dict[str, str] | None = None
    ) -> dict[str, Any]:
        del url, data, headers
        raise oauth.OAuthError("the provider returned HTTP 401")

    monkeypatch.setattr(oauth, "_http_json", failing)
    with pytest.raises(oauth.OAuthIdentityError) as caught:
        oauth.fetch_identity("microsoft", "provider-access-token")
    message = str(caught.value)
    assert "could not read the provider profile" in message
    assert "HTTP 401" in message
