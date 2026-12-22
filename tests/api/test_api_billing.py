"""The Razorpay subscription connector: settings, the opening-date gate, subscribe, cancel,
the webhooks, the lapse pass and the migration.

Razorpay is a fake: a stubbed ``_razorpay_json`` answers the connector's two calls (create,
cancel) and the webhooks arrive as this server would receive them — a JSON body and the HMAC
of it, keyed with the known test secret.
"""

import hashlib
import hmac
import itertools
import json
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from alembic import command
from api_test_helpers import make_settings, signup
from fastapi.testclient import TestClient
from sqlalchemy import Engine, inspect, select, text
from sqlalchemy.orm import Session

from curvestudio_api import quotas
from curvestudio_api.app import create_app
from curvestudio_api.db import make_engine, make_session_factory
from curvestudio_api.housekeeping import Housekeeper
from curvestudio_api.migrations import _config, upgrade_to_head
from curvestudio_api.modules.admin.requeststats import RequestStats
from curvestudio_api.modules.billing import service
from curvestudio_api.modules.billing.models import BillingEvent, Subscription
from curvestudio_api.modules.billing.service import (
    ENABLED_FROM_DEFAULT,
    BillingError,
    RazorpayUnreachable,
)
from curvestudio_api.orm import AuditLog, User
from curvestudio_api.settings import Settings
from curvestudio_api.timeutil import IST, utcnow

WEBHOOK_SECRET = "whsec-test-0001"
OPEN_FROM = datetime(2020, 1, 27, 0, 0, 0, tzinfo=IST)
"""A past opening date: the gate is open for real, whatever the machine's clock says."""
CLOSED_FROM = datetime(2099, 1, 27, 0, 0, 0, tzinfo=IST)
"""A future one: the gate is closed for real, again whatever the clock says."""

CONFIGURED = {
    "razorpay_key_id": "rzp_test_0001",
    "razorpay_key_secret": "key-secret",
    "razorpay_webhook_secret": WEBHOOK_SECRET,
    "razorpay_plan_id": "plan_test0001",
}

_event_ids = itertools.count(1)


def billing_settings(directory: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "env": "test",
        "database_url": f"sqlite:///{directory}/api.db",
        "data_dir": directory,
        "require_email_verification": False,
        **CONFIGURED,
        # Open now; the default launch date's side of the gate is tested explicitly below.
        "billing_enabled_at": OPEN_FROM,
    }
    values.update(overrides)
    return Settings(**values)


@dataclass
class Call:
    """One request the connector made to the fake Razorpay."""

    path: str
    payload: dict[str, Any] | None


@dataclass
class Razorpay:
    """A fake Razorpay over a real app and its database."""

    client: TestClient
    settings: Settings
    subscription_id: str = "sub_test123"
    checkout_url: str = "https://rzp.io/i/test"
    down: bool = False
    refuse: BillingError | None = None
    calls: list[Call] = field(default_factory=list)
    notes: dict[str, str] = field(default_factory=dict)
    """The ``notes`` the last create carried, replayed into the webhooks' entities."""

    @property
    def sessions(self) -> Callable[[], Session]:
        return self.client.app.state.ctx.session_factory  # type: ignore[no-any-return]

    def handle(
        self, settings: Settings, path: str, payload: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        self.calls.append(Call(path, payload))
        if self.down:
            raise RazorpayUnreachable()
        if self.refuse is not None:
            raise self.refuse
        if path == "/subscriptions":
            assert isinstance(payload, dict)
            self.notes = {str(key): str(value) for key, value in payload.get("notes", {}).items()}
            return {
                "id": self.subscription_id,
                "status": "created",
                "short_url": self.checkout_url,
                "current_end": None,
            }
        if path.endswith("/cancel"):
            # A cycle-end cancellation leaves the subscription active until the cycle ends.
            return {"id": self.subscription_id, "status": "active"}
        raise AssertionError(f"unexpected path {path}")

    def event(
        self,
        event_type: str,
        *,
        status: str,
        subscription_id: str | None = None,
        current_end: int | None = None,
        payment: dict[str, Any] | None = None,
    ) -> bytes:
        """A webhook body as Razorpay builds one: the entities nested under ``payload``."""
        entity: dict[str, Any] = {
            "id": subscription_id or self.subscription_id,
            "status": status,
            "notes": self.notes or {"user_id": "00000000-0000-0000-0000-000000000000"},
        }
        if current_end is not None:
            entity["current_end"] = current_end
        body: dict[str, Any] = {
            "event": event_type,
            "contains": ["subscription"],
            "payload": {"subscription": {"entity": entity}},
            "created_at": int(utcnow().timestamp()),
        }
        if payment is not None:
            body["payload"]["payment"] = {"entity": payment}
        return json.dumps(body).encode("utf-8")


def _signed(body: bytes, secret: str = WEBHOOK_SECRET) -> str:
    """The X-Razorpay-Signature value: HMAC-SHA256 of the raw body, keyed with the secret."""
    return hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()


def _deliver(
    client: TestClient,
    body: bytes,
    *,
    signature: str | None = None,
    event_id: str | None = None,
) -> Any:
    return client.post(
        "/api/v1/billing/webhook",
        content=body,
        headers={
            "Content-Type": "application/json",
            "X-Razorpay-Signature": signature if signature is not None else _signed(body),
            "X-Razorpay-Event-Id": event_id or f"evt_{next(_event_ids):08d}",
        },
    )


@pytest.fixture
def connector(
    tmp_path: Path,
    client_factory: Callable[..., TestClient],
    monkeypatch: pytest.MonkeyPatch,
) -> Razorpay:
    client = client_factory(billing_settings(tmp_path))
    fake = Razorpay(client, billing_settings(tmp_path))
    monkeypatch.setattr(service, "_razorpay_json", fake.handle)
    return fake


def _sign_up(client: TestClient) -> dict[str, str]:
    return signup(client, email=f"billing-{uuid.uuid4().hex[:8]}@example.org")


def _subscribe(client: TestClient, headers: dict[str, str]) -> Any:
    return client.post("/api/v1/billing/subscribe", headers=headers)


def _activate(connector: Razorpay, **event_kwargs: Any) -> Any:
    """Deliver the ``subscription.activated`` webhook for the subscription the fake created."""
    return _deliver(connector.client, connector.event("subscription.activated", **event_kwargs))


def user_of(connector: Razorpay, db: Session) -> User:
    row = db.scalar(select(Subscription))
    assert row is not None
    user = db.get(User, row.user_id)
    assert user is not None
    return user


def stored(connector: Razorpay) -> Subscription | None:
    with connector.sessions() as db:
        return db.scalar(select(Subscription))


def stored_rows(client: TestClient) -> list[Subscription]:
    with client.app.state.ctx.session_factory() as db:  # type: ignore[attr-defined]
        return list(db.scalars(select(Subscription)))


def events(connector: Razorpay) -> list[BillingEvent]:
    with connector.sessions() as db:
        return list(db.scalars(select(BillingEvent)))


def audits(db: Session, action: str) -> list[AuditLog]:
    return list(db.scalars(select(AuditLog).where(AuditLog.action == action)))


# -- settings --------------------------------------------------------------------------------------


def test_the_connector_is_configured_only_with_every_value() -> None:
    assert not service.razorpay_configured(Settings(env="test"))
    for missing in CONFIGURED:
        partial = {key: value for key, value in CONFIGURED.items() if key != missing}
        assert not service.razorpay_configured(Settings(env="test", **partial)), missing
    assert service.razorpay_configured(Settings(env="test", **CONFIGURED))


def test_the_default_opening_date_is_the_launch_and_blank_means_it() -> None:
    assert service.enabled_from(Settings(env="test")) == ENABLED_FROM_DEFAULT
    assert service.enabled_from(Settings(env="test", billing_enabled_at="")) == (
        ENABLED_FROM_DEFAULT
    )


def test_open_at_brackets_the_launch_date() -> None:
    settings = Settings(env="test", **CONFIGURED)
    assert service.enabled_from(settings) == ENABLED_FROM_DEFAULT
    assert not service.open_at(settings, now=ENABLED_FROM_DEFAULT - timedelta(seconds=1))
    assert service.open_at(settings, now=ENABLED_FROM_DEFAULT)
    assert not service.open_at(Settings(env="test", **CONFIGURED, billing_enabled_at=CLOSED_FROM))
    assert not service.open_at(Settings(env="test"))  # unconfigured: closed however late


# -- status ----------------------------------------------------------------------------------------


def test_status_answers_while_the_connector_is_unconfigured(
    tmp_path: Path, client_factory: Callable[..., TestClient]
) -> None:
    client = client_factory(make_settings(tmp_path))
    answer = client.get("/api/v1/billing/status", headers=_sign_up(client))
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["configured"] is False
    assert body["open"] is False
    assert body["enabled_at"] is None
    assert body["subscription"] is None
    assert body["price_paise"] == 9900
    assert body["currency"] == "INR"
    assert body["plan"] == "hosted"


def test_status_reports_the_launch_date_with_its_offset(
    tmp_path: Path, client_factory: Callable[..., TestClient]
) -> None:
    client = client_factory(billing_settings(tmp_path, billing_enabled_at=None))
    body = client.get("/api/v1/billing/status", headers=_sign_up(client)).json()
    assert body["configured"] is True
    assert body["enabled_at"] == "2027-01-27T00:00:00+05:30"
    assert body["open"] is False  # the launch date is still ahead of us


def test_status_reports_an_open_connector(connector: Razorpay) -> None:
    body = connector.client.get("/api/v1/billing/status", headers=_sign_up(connector.client)).json()
    assert body["configured"] is True
    assert body["open"] is True
    assert body["enabled_at"] == OPEN_FROM.astimezone(IST).isoformat()
    assert body["subscription"] is None


# -- subscribe -------------------------------------------------------------------------------------


def test_subscribe_stores_the_row_and_hands_over_the_checkout_link(connector: Razorpay) -> None:
    client = connector.client
    headers = _sign_up(client)
    me = client.get("/api/v1/me", headers=headers).json()
    answer = _subscribe(client, headers)
    assert answer.status_code == 200, answer.text
    body = answer.json()
    assert body["checkout_url"] == connector.checkout_url
    assert body["subscription"]["status"] == "created"
    assert body["subscription"]["plan"] == "hosted"
    assert body["subscription"]["cancel_at_cycle_end"] is False

    [create] = [call for call in connector.calls if call.path == "/subscriptions"]
    assert create.payload == {
        "plan_id": connector.settings.razorpay_plan_id,
        "total_count": 12,  # the setting's default
        "customer_notify": 1,
        "notes": {"user_id": me["id"], "email": me["email"]},
    }
    row = stored(connector)
    assert row is not None
    assert row.razorpay_subscription_id == connector.subscription_id
    assert row.status == "created"
    assert row.plan == "hosted"
    assert row.current_period_end is None
    with connector.sessions() as db:
        created = audits(db, "user.subscription_created")
        assert len(created) == 1
        assert created[0].detail == {"subscription_id": connector.subscription_id}


def test_a_total_count_past_the_ceiling_is_clamped(
    tmp_path: Path, client_factory: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = billing_settings(tmp_path, razorpay_total_cycles=5000)
    client = client_factory(settings)
    fake = Razorpay(client, settings)
    monkeypatch.setattr(service, "_razorpay_json", fake.handle)
    assert _subscribe(client, _sign_up(client)).status_code == 200
    [create] = [call for call in fake.calls if call.path == "/subscriptions"]
    assert create.payload is not None
    assert create.payload["total_count"] == 1200  # Razorpay's 100-year ceiling for monthly


def test_a_second_subscribe_while_active_is_refused(connector: Razorpay) -> None:
    client = connector.client
    headers = _sign_up(client)
    assert _subscribe(client, headers).status_code == 200
    assert _activate(connector, status="active").status_code == 200
    answer = _subscribe(client, headers)
    assert answer.status_code == 409
    assert answer.json()["detail"] == {"code": "BILLING_INVALID"}


def test_subscribe_while_unconfigured_is_refused(
    tmp_path: Path, client_factory: Callable[..., TestClient]
) -> None:
    client = client_factory(make_settings(tmp_path))
    answer = _subscribe(client, _sign_up(client))
    assert answer.status_code == 503
    assert answer.json()["detail"] == {"code": "BILLING_OFF"}


def test_subscribe_before_the_opening_date_is_refused(
    tmp_path: Path, client_factory: Callable[..., TestClient]
) -> None:
    client = client_factory(billing_settings(tmp_path, billing_enabled_at=CLOSED_FROM))
    answer = _subscribe(client, _sign_up(client))
    assert answer.status_code == 403
    assert answer.json()["detail"] == {"code": "BILLING_NOT_ENABLED"}
    assert stored_rows(client) == []


def test_an_unreachable_razorpay_is_a_502_and_stores_nothing(connector: Razorpay) -> None:
    connector.down = True
    answer = _subscribe(connector.client, _sign_up(connector.client))
    assert answer.status_code == 502
    assert answer.json()["detail"] == {"code": "RAZORPAY_UNREACHABLE"}
    assert stored_rows(connector.client) == []


def test_a_razorpay_refusal_is_a_502_with_its_code(connector: Razorpay) -> None:
    connector.refuse = BillingError("RAZORPAY_ERROR", "the plan is not active")
    answer = _subscribe(connector.client, _sign_up(connector.client))
    assert answer.status_code == 502
    assert answer.json()["detail"] == {"code": "RAZORPAY_ERROR"}


def test_an_answer_without_a_subscription_id_is_refused(
    tmp_path: Path, client_factory: Callable[..., TestClient], monkeypatch: pytest.MonkeyPatch
) -> None:
    client = client_factory(billing_settings(tmp_path))
    monkeypatch.setattr(service, "_razorpay_json", lambda *_args, **_kw: {"status": "created"})
    answer = _subscribe(client, _sign_up(client))
    assert answer.status_code == 502
    assert answer.json()["detail"] == {"code": "RAZORPAY_ERROR"}
    assert stored_rows(client) == []


# -- the subscription read and the cancel ----------------------------------------------------------


def test_the_subscription_read_needs_a_row(connector: Razorpay) -> None:
    client = connector.client
    headers = _sign_up(client)
    missing = client.get("/api/v1/billing/subscription", headers=headers)
    assert missing.status_code == 404
    assert missing.json()["error"] == "NOT_FOUND"
    assert _subscribe(client, headers).status_code == 200
    found = client.get("/api/v1/billing/subscription", headers=headers)
    assert found.status_code == 200
    assert found.json()["status"] == "created"


def test_cancel_schedules_the_cycle_end_and_keeps_the_plan(connector: Razorpay) -> None:
    client = connector.client
    headers = _sign_up(client)
    assert _subscribe(client, headers).status_code == 200
    assert _activate(connector, status="active").status_code == 200

    answer = client.post("/api/v1/billing/subscription/cancel", headers=headers)
    assert answer.status_code == 200, answer.text
    assert answer.json()["cancel_at_cycle_end"] is True
    [cancel_call] = [call for call in connector.calls if call.path.endswith("/cancel")]
    assert cancel_call.payload == {"cancel_at_cycle_end": True}
    row = stored(connector)
    assert row is not None
    assert row.cancel_at_cycle_end is True
    assert row.status == "active"  # the webhook, not this route, ends it
    with connector.sessions() as db:
        assert user_of(connector, db).plan_override == "hosted"  # paid through the cycle's end
        assert len(audits(db, "user.subscription_cancelled")) == 1


def test_cancelling_without_a_subscription_is_refused(connector: Razorpay) -> None:
    answer = connector.client.post(
        "/api/v1/billing/subscription/cancel", headers=_sign_up(connector.client)
    )
    assert answer.status_code == 409
    assert answer.json()["detail"] == {"code": "BILLING_INVALID"}


# -- webhooks --------------------------------------------------------------------------------------


def test_an_activation_moves_the_account_to_hosted(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    answer = _activate(connector, status="active")
    assert answer.status_code == 200
    assert answer.json() == {"received": True}

    row = stored(connector)
    assert row is not None
    assert row.status == "active"
    with connector.sessions() as db:
        assert user_of(connector, db).plan_override == "hosted"
        assert [change.detail for change in audits(db, "user.plan_change")] == [
            {"from": None, "to": "hosted"}
        ]
        activated = audits(db, "user.subscription_activated")
        assert len(activated) == 1
        assert activated[0].detail["subscription_id"] == connector.subscription_id
        assert activated[0].user_id is None  # Razorpay's word, not the account's own act


def test_a_replayed_event_changes_nothing(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    body = connector.event("subscription.activated", status="active")
    assert _deliver(client, body, event_id="evt_fixed").status_code == 200
    # Razorpay's automatic retries keep the event id; the answer is the same no-op.
    assert _deliver(client, body, event_id="evt_fixed").status_code == 200

    with connector.sessions() as db:
        assert len(db.scalars(select(BillingEvent)).all()) == 1
        assert len(audits(db, "user.subscription_activated")) == 1
        assert [change.detail for change in audits(db, "user.plan_change")] == [
            {"from": None, "to": "hosted"}
        ]


def test_a_bad_signature_is_a_400(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    body = connector.event("subscription.activated", status="active")
    answer = _deliver(client, body, signature="0" * 64)
    assert answer.status_code == 400
    assert answer.json()["error"] == "BAD_REQUEST"
    assert answer.json()["detail"] == {"code": "BILLING_INVALID"}
    row = stored(connector)
    assert row is not None
    assert row.status == "created"  # nothing was applied
    assert events(connector) == []  # and nothing was stored


def test_an_unknown_subscription_is_recorded_but_ignored(connector: Razorpay) -> None:
    body = connector.event("subscription.activated", status="active", subscription_id="sub_unknown")
    assert _deliver(connector.client, body).status_code == 200
    [event] = events(connector)
    assert event.event_type == "subscription.activated"
    assert event.subscription_row_id is None
    assert stored_rows(connector.client) == []  # webhooks never create rows


def test_a_charge_records_the_payment_and_renews_the_period(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    period_end = int((utcnow() + timedelta(days=30)).timestamp())
    body = connector.event(
        "subscription.charged",
        status="active",
        current_end=period_end,
        payment={"id": "pay_test123", "amount": 9900, "currency": "INR", "status": "captured"},
    )
    assert _deliver(client, body).status_code == 200
    row = stored(connector)
    assert row is not None
    assert row.status == "active"
    assert row.last_payment_id == "pay_test123"
    assert row.current_period_end == datetime.fromtimestamp(period_end, tz=UTC)
    with connector.sessions() as db:
        assert len(audits(db, "user.subscription_charged")) == 1
        # The charge itself brought the account over (no activated webhook came first).
        assert [change.detail for change in audits(db, "user.plan_change")] == [
            {"from": None, "to": "hosted"}
        ]


def test_a_charge_with_an_unexpected_amount_is_still_applied(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    body = connector.event(
        "subscription.charged",
        status="active",
        payment={"id": "pay_odd", "amount": 1, "currency": "INR"},
    )
    assert _deliver(client, body).status_code == 200  # logged, never failed
    row = stored(connector)
    assert row is not None
    assert row.last_payment_id == "pay_odd"


def test_a_cancellation_clears_the_override(connector: Razorpay) -> None:
    client = connector.client
    assert _subscribe(client, _sign_up(client)).status_code == 200
    assert _activate(connector, status="active").status_code == 200
    assert (
        _deliver(client, connector.event("subscription.cancelled", status="cancelled")).status_code
        == 200
    )
    row = stored(connector)
    assert row is not None
    assert row.status == "cancelled"
    with connector.sessions() as db:
        assert user_of(connector, db).plan_override is None
        assert len(audits(db, "user.subscription_ended")) == 1


def test_an_unusable_but_genuinely_signed_body_is_a_no_op(connector: Razorpay) -> None:
    body = json.dumps({"payload": {"subscription": {"entity": {}}}}).encode("utf-8")
    answer = _deliver(connector.client, body)
    assert answer.status_code == 200  # a verified delivery is not retried into anything better
    assert events(connector) == []


# -- the lapse pass --------------------------------------------------------------------------------


def _active_subscription(db: Session, user: User, *, ended: datetime) -> Subscription:
    quotas.set_plan_override(db, user, "hosted", actor=None)
    row = Subscription(
        user_id=user.id,
        razorpay_subscription_id=f"sub_{uuid.uuid4().hex[:12]}",
        status="active",
        current_period_end=ended,
    )
    db.add(row)
    db.commit()
    return row


def test_an_overdue_subscription_lapses_and_one_within_grace_does_not(
    connector: Razorpay,
) -> None:
    with connector.sessions() as db:
        overdue = User(email=f"overdue-{uuid.uuid4().hex[:8]}@example.org", password_hash="x")
        within = User(email=f"grace-{uuid.uuid4().hex[:8]}@example.org", password_hash="x")
        db.add_all([overdue, within])
        db.commit()
        _active_subscription(db, overdue, ended=utcnow() - service.LAPSE_GRACE - timedelta(days=1))
        _active_subscription(db, within, ended=utcnow() - service.LAPSE_GRACE + timedelta(days=1))
        overdue_id, within_id = overdue.id, within.id
    with connector.sessions() as db:
        assert service.lapse_overdue(db, connector.settings) == 1
    with connector.sessions() as db:
        rows = {row.user_id: row for row in db.scalars(select(Subscription))}
        assert rows[overdue_id].status == "expired"
        assert rows[within_id].status == "active"
        assert db.get(User, overdue_id).plan_override is None
        assert db.get(User, within_id).plan_override == "hosted"
        lapsed = audits(db, "user.subscription_lapsed")
        assert len(lapsed) == 1
        assert lapsed[0].user_id is None
        assert lapsed[0].entity_id == str(overdue_id)


def test_the_lapse_pass_refuses_while_unconfigured(connector: Razorpay) -> None:
    off = billing_settings(Path(connector.settings.data_dir), **dict.fromkeys(CONFIGURED, ""))
    with connector.sessions() as db, pytest.raises(BillingError) as failure:
        service.lapse_overdue(db, off)
    assert failure.value.code == "BILLING_OFF"


# -- the housekeeping hook -------------------------------------------------------------------------


def _housekeeper(settings: Settings, lapse: Any) -> Housekeeper:
    engine = make_engine(settings)
    upgrade_to_head(engine)
    return Housekeeper(
        make_session_factory(engine),
        1.0,
        settings=settings,
        stats=RequestStats(),
        lapse=lapse,
    )


def test_the_housekeeper_lapses_when_due(tmp_path: Path) -> None:
    calls: list[Session] = []

    def spy(db: Session, settings: Settings, now: Any = None) -> int:
        calls.append(db)
        return 0

    keeper = _housekeeper(billing_settings(tmp_path), spy)
    keeper.run_once()
    assert len(calls) == 1
    keeper.run_once()
    assert len(calls) == 1  # the hour has not passed
    keeper._last_lapse = time.monotonic() - 3601.0  # type: ignore[attr-defined]
    keeper.run_once()
    assert len(calls) == 2


def test_the_housekeeper_does_not_lapse_while_unconfigured(tmp_path: Path) -> None:
    calls: list[Session] = []

    def spy(db: Session, settings: Settings, now: Any = None) -> int:
        calls.append(db)
        return 0

    keeper = _housekeeper(make_settings(tmp_path), spy)
    keeper.run_once()
    keeper._last_lapse = None  # type: ignore[attr-defined]
    keeper.run_once()
    assert calls == []


# -- the migration ---------------------------------------------------------------------------------


def test_migration_0020_upgrades_and_downgrades(tmp_path: Path) -> None:
    settings = Settings(env="test", database_url=f"sqlite:///{tmp_path}/m.db", data_dir=tmp_path)
    app = create_app(settings)
    engine: Engine = app.state.ctx.engine
    upgrade_to_head(engine)
    with engine.connect() as connection:
        inspector = inspect(connection)
        assert {"subscriptions", "billing_events"} <= set(inspector.get_table_names())
        columns = {column["name"]: column for column in inspector.get_columns("subscriptions")}
        assert set(columns) == {
            "id",
            "user_id",
            "razorpay_subscription_id",
            "status",
            "plan",
            "current_period_end",
            "last_payment_id",
            "cancel_at_cycle_end",
            "created_at",
            "updated_at",
        }
        assert columns["current_period_end"]["nullable"] is True
        assert columns["last_payment_id"]["nullable"] is True
        assert {column["name"] for column in inspector.get_columns("billing_events")} == {
            "id",
            "event_id",
            "event_type",
            "subscription_row_id",
            "payload",
            "created_at",
            "updated_at",
        }
        assert {item["name"] for item in inspector.get_unique_constraints("subscriptions")} == {
            "uq_subscriptions_razorpay_subscription_id"
        }
        assert {item["name"] for item in inspector.get_unique_constraints("billing_events")} == {
            "uq_billing_events_event_id"
        }
        assert {item["name"] for item in inspector.get_indexes("subscriptions")} == {
            "ix_subscriptions_user_id"
        }
        assert {item["name"] for item in inspector.get_indexes("billing_events")} == {
            "ix_billing_events_subscription_row_id"
        }
        subscriptions_fk = inspector.get_foreign_keys("subscriptions")
        assert len(subscriptions_fk) == 1
        assert subscriptions_fk[0]["name"] == "fk_subscriptions_user_id_users"
        assert subscriptions_fk[0]["referred_table"] == "users"
        assert subscriptions_fk[0]["options"]["ondelete"] == "CASCADE"
        events_fk = inspector.get_foreign_keys("billing_events")
        assert len(events_fk) == 1
        assert events_fk[0]["name"] == "fk_billing_events_subscription_row_id_subscriptions"
        assert events_fk[0]["referred_table"] == "subscriptions"
        assert events_fk[0]["options"]["ondelete"] == "CASCADE"
        hosted = connection.execute(
            text("select limits from plans where name = 'hosted'")
        ).scalar_one()
        assert json.loads(hosted) == {
            "max_datasets": 200,
            "max_dataset_bytes": 500000000,
            "max_fits": 2000,
            "max_autofits_per_day": 100,
        }

    command.downgrade(_config(engine), "0019")
    with engine.connect() as connection:
        names = set(inspect(connection).get_table_names())
        assert "subscriptions" not in names
        assert "billing_events" not in names
        assert (
            connection.execute(
                text("select count(*) from plans where name = 'hosted'")
            ).scalar_one()
            == 0
        )
    upgrade_to_head(engine)
    with engine.connect() as connection:
        assert {"subscriptions", "billing_events"} <= set(inspect(connection).get_table_names())
        assert "hosted" in {name for (name,) in connection.execute(text("select name from plans"))}


def test_a_subscription_leaves_with_its_account(connector: Razorpay) -> None:
    with connector.sessions() as db:
        user = User(email=f"gone-{uuid.uuid4().hex[:8]}@example.org", password_hash="x")
        db.add(user)
        db.commit()
        row = Subscription(user_id=user.id, razorpay_subscription_id="sub_gone", status="active")
        db.add(row)
        db.commit()
        db.add(
            BillingEvent(
                event_id="evt_gone",
                event_type="subscription.activated",
                subscription_row_id=row.id,
                payload={},
            )
        )
        db.commit()
        db.delete(user)
        db.commit()
    assert stored_rows(connector.client) == []
    assert events(connector) == []  # the events cascade with the subscription they name
