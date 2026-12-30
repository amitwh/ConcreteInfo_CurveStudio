"""``POST /api/v1/feedback``: anonymous and signed-in posts, validation, the hourly
throttle, the owner's e-mail and its Reply-To, the audit line's discipline, the migration.

The mailer is a fake: a captured ``send_email`` answers every test, so no test ever opens
an SMTP connection and every assertion reads exactly what the owner would have received.
"""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from api_test_helpers import PASSWORD, signup
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, select

from curvestudio_api import mailer
from curvestudio_api.app import create_app
from curvestudio_api.migrations import _config, upgrade_to_head
from curvestudio_api.modules.feedback import service
from curvestudio_api.modules.feedback.models import Feedback
from curvestudio_api.orm import AuditLog
from curvestudio_api.settings import Settings

API = "/api/v1/feedback"


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Capture every owner copy the app would send as ``(to, subject, body, reply_to)``."""
    captured: list[dict[str, Any]] = []

    def fake(to: str, subject: str, body: str, reply_to: str | None = None) -> bool:
        captured.append({"to": to, "subject": subject, "body": body, "reply_to": reply_to})
        return True

    monkeypatch.setattr(mailer, "send_email", fake)
    return captured


@pytest.fixture
def client(
    client_factory: Callable[..., TestClient],
    settings_factory: Callable[..., Settings],
    sent: list[dict[str, Any]],
) -> TestClient:
    """An app whose e-mails are captured (and therefore never really sent)."""
    return client_factory(settings_factory())


def post(client: TestClient, headers: dict[str, str] | None = None, **payload: Any) -> Any:
    """A post of ``payload`` as the body; ``headers`` is the request's, never the body's."""
    return client.post(API, json=payload, headers=headers)


def rows(client: TestClient) -> list[Feedback]:
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        return list(db.scalars(select(Feedback)))


def audits(client: TestClient, action: str) -> list[AuditLog]:
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        return list(db.scalars(select(AuditLog).where(AuditLog.action == action)))


# -- storing ---------------------------------------------------------------------------------------


def test_an_anonymous_post_is_stored_and_answered_received(
    client: TestClient, sent: list[dict[str, Any]]
) -> None:
    answer = post(client, category="works", message="  The fit table is great  ", page="/fits")
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"received": True}

    [row] = rows(client)
    assert row.message == "The fit table is great"  # stripped
    assert row.category == "works"
    assert row.page == "/fits"
    assert row.user_id is None
    assert row.email is None
    assert row.name is None
    assert row.emailed_at is not None  # the fake send succeeded
    # The address survives only as its digest — and the raw value nowhere in the row.
    assert row.ip_hash == hashlib.sha256(b"testclient").hexdigest()
    assert "testclient" not in json.dumps(
        {"ip_hash": row.ip_hash, "message": row.message, "page": row.page}
    )
    assert len(sent) == 1


def test_a_signed_in_post_attaches_the_account(client: TestClient) -> None:
    headers = signup(client)
    me = client.get("/api/v1/me", headers=headers).json()
    assert (
        post(
            client, category="missing", message="No way to export the audit", headers=headers
        ).status_code
        == 200
    )

    [row] = rows(client)
    assert row.user_id is not None
    assert str(row.user_id) == me["id"]


def test_an_invalid_token_is_refused_not_treated_as_anonymous(client: TestClient) -> None:
    answer = post(
        client,
        category="works",
        message="hello",
        headers={"Authorization": "Bearer not-a-token"},
    )
    assert answer.status_code == 401
    assert answer.json()["error"] == "UNAUTHORIZED"
    assert rows(client) == []


# -- validation ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"category": "works", "message": "   "},
        {"category": "works", "message": "x" * 4001},
        {"category": "shouts", "message": "the category is not one of the four"},
        {"category": "works"},  # no message at all
        {"message": "no category"},
        {"category": "works", "message": "hi", "email": "not-an-address"},
        {"category": "works", "message": "hi", "sneaky": "unknown field"},
    ],
)
def test_an_invalid_body_is_a_422_and_stores_nothing(
    client: TestClient, payload: dict[str, Any]
) -> None:
    answer = post(client, **payload)
    assert answer.status_code == 422
    assert answer.json()["error"] == "VALIDATION_ERROR"
    assert rows(client) == []


def test_an_overlong_name_and_page_are_refused(client: TestClient) -> None:
    assert post(client, category="works", message="hi", name="x" * 101).status_code == 422
    assert post(client, category="works", message="hi", page="x" * 201).status_code == 422
    assert post(client, category="works", message="hi", name="x" * 100).status_code == 200
    assert post(client, category="works", message="hi", page="x" * 200).status_code == 200


# -- the throttle ----------------------------------------------------------------------------------


def test_the_sixth_message_in_an_hour_is_refused_and_a_new_address_is_not(
    client: TestClient,
) -> None:
    for expected in (200, 200, 200, 200, 200):
        assert post(client, category="other", message="again").status_code == expected
    assert len(rows(client)) == 5

    throttled = post(client, category="other", message="one too many")
    assert throttled.status_code == 429
    assert throttled.json()["error"] == "RATE_LIMITED"
    assert throttled.json()["detail"] == {"code": "RATE_LIMITED"}
    assert len(rows(client)) == 5  # the refused one stored nothing

    # A different address is a different key: the proxy vouches for it, so it goes through.
    elsewhere = client.post(
        API,
        json={"category": "other", "message": "from another desk"},
        headers={"X-Forwarded-For": "198.51.100.9"},
    )
    assert elsewhere.status_code == 200
    assert len(rows(client)) == 6


# -- the owner's copy ------------------------------------------------------------------------------


def test_the_owner_copy_carries_the_reply_to_and_the_digest(
    client: TestClient, sent: list[dict[str, Any]]
) -> None:
    headers = signup(client)
    me = client.get("/api/v1/me", headers=headers).json()
    assert (
        post(
            client,
            category="incorrect",
            message="The R² number is off by one",
            name="Jane\nDoe",  # a line break cannot ride into a mail header
            email="jane@example.org",
            page="/fits/audit",
            headers=headers,
        ).status_code
        == 200
    )

    [mail] = sent
    assert mail["to"] == service.CONTACT_EMAIL
    assert mail["reply_to"] == "jane@example.org"
    assert mail["subject"] == "[CurveStudio feedback] incorrect — Jane Doe"
    body = mail["body"]
    assert "Category: incorrect" in body
    assert "Page: /fits/audit" in body
    assert "Name: Jane Doe" in body
    assert "Reply to: jane@example.org" in body
    assert f"Account: {me['id']}" in body
    assert "Received: " in body and "+05:30" in body
    assert "The R² number is off by one" in body

    [row] = rows(client)
    assert row.emailed_at is not None


def test_an_anonymous_copy_names_anonymous_and_has_no_reply_to(
    client: TestClient, sent: list[dict[str, Any]]
) -> None:
    assert post(client, category="works", message="works for me").status_code == 200
    [mail] = sent
    assert mail["subject"] == "[CurveStudio feedback] works — anonymous"
    assert mail["reply_to"] is None
    assert "Account:" not in mail["body"]


def test_a_failed_send_still_stores_the_row_and_answers_200(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*args: Any, **kwargs: Any) -> bool:
        return False

    monkeypatch.setattr(mailer, "send_email", failing)
    answer = post(client, category="other", message="the mail server is down")
    assert answer.status_code == 200, answer.text
    assert answer.json() == {"received": True}
    [row] = rows(client)
    assert row.message == "the mail server is down"
    assert row.emailed_at is None  # logged, never lost


# -- the audit line --------------------------------------------------------------------------------


def test_the_audit_line_names_no_message_and_no_address(
    client: TestClient, sent: list[dict[str, Any]]
) -> None:
    secret = "the secret-0123 message nobody should find in the trail"
    assert (
        post(client, category="works", message=secret, email="jane@example.org").status_code == 200
    )
    [record] = audits(client, "feedback.received")
    assert record.user_id is None
    assert record.entity_id == str(rows(client)[0].id)
    assert record.detail == {"category": "works", "chars": len(secret), "has_email": True}
    trail = json.dumps(record.detail)
    assert secret not in trail
    assert "jane@example.org" not in trail


def test_the_anonymous_audit_line_says_there_was_no_email(client: TestClient) -> None:
    assert post(client, category="missing", message="nothing here").status_code == 200
    [record] = audits(client, "feedback.received")
    assert record.detail == {
        "category": "missing",
        "chars": len("nothing here"),
        "has_email": False,
    }


# -- the migration ---------------------------------------------------------------------------------


def test_migration_0021_upgrades_and_downgrades(tmp_path: Path) -> None:
    settings = Settings(env="test", database_url=f"sqlite:///{tmp_path}/m.db", data_dir=tmp_path)
    app = create_app(settings)
    engine: Engine = app.state.ctx.engine
    upgrade_to_head(engine)
    with engine.connect() as connection:
        inspector = inspect(connection)
        assert "feedback" in set(inspector.get_table_names())
        columns = {column["name"]: column for column in inspector.get_columns("feedback")}
        assert set(columns) == {
            "id",
            "user_id",
            "email",
            "name",
            "category",
            "message",
            "page",
            "ip_hash",
            "emailed_at",
            "created_at",
            "updated_at",
        }
        for nullable in ("user_id", "email", "name", "page", "ip_hash", "emailed_at"):
            assert columns[nullable]["nullable"] is True, nullable
        for required in ("category", "message", "created_at", "updated_at"):
            assert columns[required]["nullable"] is False, required
        assert {item["name"] for item in inspector.get_indexes("feedback")} == {
            "ix_feedback_created_at"
        }
        [fk] = inspector.get_foreign_keys("feedback")
        assert fk["name"] == "fk_feedback_user_id_users"
        assert fk["referred_table"] == "users"
        assert fk["options"]["ondelete"] == "SET NULL"

    command.downgrade(_config(engine), "0020")
    with engine.connect() as connection:
        assert "feedback" not in set(inspect(connection).get_table_names())
    upgrade_to_head(engine)
    with engine.connect() as connection:
        assert "feedback" in set(inspect(connection).get_table_names())


def test_feedback_survives_its_account(client: TestClient) -> None:
    """The delete rule is SET NULL, not CASCADE: the owner keeps what he has not read."""
    headers = signup(client)
    me = client.get("/api/v1/me", headers=headers).json()
    assert post(client, category="works", message="keep this", headers=headers).status_code == 200

    # The account deletes itself the way the API does: DELETE /me, confirmed by typing the
    # part of the address before the @.
    deleted = client.request(
        "DELETE",
        "/api/v1/me",
        headers=headers,
        json={"confirm": me["email"].partition("@")[0], "password": PASSWORD},
    )
    assert deleted.status_code == 204, deleted.text

    [row] = rows(client)
    assert row.message == "keep this"
    assert row.user_id is None  # unlinked, not gone
