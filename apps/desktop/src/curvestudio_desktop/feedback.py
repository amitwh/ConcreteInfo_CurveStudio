"""The one network call the user asks for: feedback, sent only when they press Send.

Help → Send feedback… opens a dialog (``views/feedback_dialog.py``) and, when the user
presses Send, this module posts one small JSON body to ``FEEDBACK_URL``: which of the
four categories the report falls in, the message itself (at most 4000 characters), the
optional contact address the user typed so the team can reply, and the page word
``desktop``. Nothing else is added — no installation id, no version, no operating
system, no project data. The destination is part of the app, not part of the interface:
the user never sees it.

The rules, all enforced by :func:`send_feedback`:

* A report goes out only when the user presses Send; nothing here runs by itself, so a
  build must never reach the endpoint (the packaging posts with an empty destination).
* The destination is the ``CURVESTUDIO_FEEDBACK_URL`` environment variable, else the
  package constant; an empty one means never send, and not even a transport is built.
* Unlike the install record, a failure is not silent: the dialog says so inline and
  keeps the message so the user can retry.

This is the second module of the package that imports ``PySide6.QtNetwork``, beside
:mod:`curvestudio_desktop.install_record` — its transport is mirrored there, not shared,
so the two destinations stay independent of each other.
``tests/desktop/test_desktop_offline.py`` pins both importers and the union of their two
destinations; Python's own network stacks (``http``, ``urllib``, ``socket``) stay
forbidden everywhere. Settings are read on the GUI thread, as everywhere else in the app.
"""

import json
import os
from collections.abc import Callable
from typing import Protocol

from PySide6.QtCore import QByteArray, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from curvestudio_desktop import FEEDBACK_URL

FEEDBACK_URL_ENV = "CURVESTUDIO_FEEDBACK_URL"
"""Overrides the destination (a test, a private deployment); an empty value means never send."""

DEFAULT_TIMEOUT_MS = 10_000
"""How long a request may go unanswered before the transport gives up on it."""

MAX_MESSAGE_LENGTH = 4_000
"""The server's cap for ``message``; the dialog counts down to it while the user types."""

CATEGORIES = ("works", "incorrect", "missing", "other")
"""The server's four words for what the report is about; the dialog's buttons hold these."""

DEFAULT_CATEGORY = "other"
"""What a report says when the user picked nothing: the neutral word, never a blank."""

PAGE = "desktop"
"""Where the report comes from, in the server's words."""


class Transport(Protocol):
    """What feedback needs from a network: one JSON POST, and one answer."""

    def post(
        self, url: str, body: bytes, *, timeout_ms: int, on_done: Callable[[bool], None]
    ) -> None:
        """Send ``body`` to ``url``; later, call ``on_done`` with whether the server said 2xx."""


class QtTransport:
    """The real transport: one ``QNetworkAccessManager``, a JSON content type, a timeout.

    The same shape as ``install_record.QtTransport``: every outcome that is not a 2xx
    from the server reaches ``on_done`` as ``False`` — a refused or rate-limited answer,
    a connection error, a request that went unanswered for ``timeout_ms``. ``on_done``
    runs on the thread that called ``post`` (Qt delivers a reply on its manager's
    thread), the GUI thread in the app. The transport keeps itself and its replies alive
    until then, so the caller need not hold a reference.
    """

    def __init__(self, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
        self._timeout_ms = timeout_ms
        self._manager = QNetworkAccessManager()
        self._replies: set[QNetworkReply] = set()

    def post(
        self,
        url: str,
        body: bytes,
        *,
        timeout_ms: int | None = None,
        on_done: Callable[[bool], None],
    ) -> None:
        request = QNetworkRequest(QUrl(url))
        request.setHeader(
            QNetworkRequest.KnownHeaders.ContentTypeHeader, QByteArray(b"application/json")
        )
        # An inactivity limit, counted from the start of the request: a name that never
        # resolves, a connection that never opens, a server that never answers.
        request.setTransferTimeout(self._timeout_ms if timeout_ms is None else timeout_ms)
        reply = self._manager.post(request, body)
        self._replies.add(reply)
        reply.finished.connect(lambda: self._settled(reply, on_done))

    def _settled(self, reply: QNetworkReply, on_done: Callable[[bool], None]) -> None:
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        ok = (
            reply.error() == QNetworkReply.NetworkError.NoError
            and isinstance(status, int)
            and 200 <= status < 300
        )
        self._replies.discard(reply)
        reply.deleteLater()
        on_done(ok)


def build_payload(category: str, message: str, email: str = "") -> dict[str, str]:
    """The report in the server's words: the category, the message, ``page``, maybe the address.

    An unknown category falls back to ``other`` and a longer message is cut to
    :data:`MAX_MESSAGE_LENGTH`; a message that is empty once trimmed raises
    ``ValueError``, because an empty report is not a report (the dialog keeps Send
    disabled while its text box is). The address joins only when there is one: the field
    is optional, and the server accepts its absence.
    """
    text = message.strip()
    if not text:
        raise ValueError("a feedback report needs a message")
    payload = {
        "category": category if category in CATEGORIES else DEFAULT_CATEGORY,
        "message": text[:MAX_MESSAGE_LENGTH],
        "page": PAGE,
    }
    address = email.strip()
    if address:
        payload["email"] = address
    return payload


_transport: QtTransport | None = None
"""The app's one feedback transport, built the first time a report is actually sent."""


def send_feedback(
    payload: dict[str, str],
    *,
    on_done: Callable[[bool], None],
    transport: Transport | None = None,
    url: str | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> bool:
    """Start one feedback POST; return whether a request was started.

    Call on the GUI thread. The destination is ``url``, else the ``CURVESTUDIO_FEEDBACK_URL``
    environment variable, else :data:`FEEDBACK_URL`; an empty one means never send, and
    ``False`` comes back without a transport being built — the dialog then reports a
    failure, exactly as it would for one the server refused. ``on_done`` receives whether
    the server said 2xx, and runs on the thread that called this.
    """
    global _transport

    default_target = os.environ.get(FEEDBACK_URL_ENV, FEEDBACK_URL)
    target = url if url is not None else default_target
    if not target:
        return False
    if transport is None:
        if _transport is None:
            _transport = QtTransport()
        transport = _transport

    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    try:
        transport.post(target, body, timeout_ms=timeout_ms, on_done=on_done)
    except Exception:
        # A transport that cannot even start the request is a failure like any other;
        # the dialog says so and keeps the message for a retry.
        return False
    return True


__all__ = [
    "CATEGORIES",
    "DEFAULT_CATEGORY",
    "DEFAULT_TIMEOUT_MS",
    "FEEDBACK_URL_ENV",
    "MAX_MESSAGE_LENGTH",
    "PAGE",
    "QtTransport",
    "Transport",
    "build_payload",
    "send_feedback",
]
