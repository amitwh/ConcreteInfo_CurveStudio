"""The bodies of the billing domain: what the subscription endpoints answer."""

from uuid import UUID

from pydantic import BaseModel

from curvestudio_api.timeutil import IstDatetime


class SubscriptionOut(BaseModel):
    """The account's subscription row (Razorpay's status mirrored on it)."""

    id: UUID
    status: str
    plan: str
    current_period_end: IstDatetime | None
    cancel_at_cycle_end: bool
    created_at: IstDatetime


class SubscribeOut(BaseModel):
    """A started subscription and the link to its hosted Razorpay page, which the web app
    opens in a new tab."""

    subscription: SubscriptionOut
    checkout_url: str


class BillingStatusOut(BaseModel):
    """What the billing page draws: the connector's state, the plan it sells and the
    account's subscription, if any. ``enabled_at`` is ``None`` while unconfigured."""

    configured: bool
    open: bool
    enabled_at: str | None
    price_paise: int
    currency: str
    plan: str
    subscription: SubscriptionOut | None
