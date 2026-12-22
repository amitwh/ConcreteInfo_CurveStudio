"""What a visitor may send as feedback, and what the endpoint answers."""

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field

from curvestudio_api.schemas import RegisterEmail, _Body, _require_utf8

MAX_MESSAGE = 4_000
MAX_NAME = 100
MAX_PAGE = 200

Category = Literal["works", "incorrect", "missing", "other"]
"""Why the message was written: it works, something is wrong, something is missing, other."""


def _message(value: str) -> str:
    """Surrounding spaces are dropped; what is left must be 1 to 4000 characters."""
    value = _require_utf8(value).strip()
    if not 1 <= len(value) <= MAX_MESSAGE:
        raise ValueError(f"the message must be between 1 and {MAX_MESSAGE} characters")
    return value


def _name(value: str | None) -> str | None:
    """Runs of whitespace collapse to one space and an all-blank name is no name.

    The collapse is not only cosmetic: the name lands in the mail's Subject header, and a
    header value must not carry line breaks.
    """
    if value is None:
        return None
    value = re.sub(r"\s+", " ", _require_utf8(value)).strip()
    return value or None


def _page(value: str | None) -> str | None:
    if value is None:
        return None
    value = _require_utf8(value).strip()
    return value or None


class FeedbackIn(_Body):
    """One message about the app. Anonymous is fine: only ``category`` and ``message`` are
    required, and an unknown field is refused, so a report cannot smuggle anything else."""

    category: Category
    message: Annotated[str, AfterValidator(_message)]
    # An address only for the reply, validated loosely; it is never matched against accounts.
    email: RegisterEmail | None = None
    name: Annotated[str | None, AfterValidator(_name)] = Field(default=None, max_length=MAX_NAME)
    # Where in the app the feedback came from (a route or a screen name, as the client says).
    page: Annotated[str | None, AfterValidator(_page)] = Field(default=None, max_length=MAX_PAGE)


class FeedbackReceivedOut(BaseModel):
    """The only thing the endpoint says: the message is in."""

    received: bool
