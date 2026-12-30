"""The manual update check: one HTTPS GET, only when the user asks for it.

Help → Check for updates… contacts GitHub's latest-release endpoint for the project and
compares the release tag (``vX.Y.Z``) with the running desktop version. Nothing here runs
by itself: no timer, no launch call, no background poll. The request never blocks the
GUI — it goes over ``PySide6.QtNetwork`` with a transfer timeout, and the result reaches
:func:`check_for_updates`'s callback on the GUI thread when the reply lands.

A failure — offline, a timeout, a non-2xx answer, unreadable JSON — becomes an
``"error"`` :class:`UpdateCheck` with a short detail for the dialog. The app never
installs or downloads anything; a newer release is shown with a link its page opens in
the browser.

This is the third, and last, module of the package that imports ``PySide6.QtNetwork``,
beside :mod:`curvestudio_desktop.install_record` and :mod:`curvestudio_desktop.feedback`.
``tests/desktop/test_desktop_offline.py`` pins the three importers and the destinations.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

from PySide6.QtCore import QCoreApplication, QTimer, QUrl
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkReply, QNetworkRequest

from curvestudio_desktop import LATEST_RELEASE_URL, RELEASES_URL, __version__

DEFAULT_TIMEOUT_MS = 10_000
"""How long a request may go unanswered before the transport gives up on it."""


@dataclass(frozen=True)
class LatestRelease:
    """The latest published release: its tag, parsed version and page URL."""

    tag: str
    version: tuple[int, ...]
    release_url: str

    @property
    def display_version(self) -> str:
        """The tag without its leading ``v`` (``v1.16.0`` -> ``1.16.0``)."""
        return self.tag[1:] if self.tag[:1] in {"v", "V"} else self.tag


@dataclass(frozen=True)
class UpdateCheck:
    """The outcome the dialog shows: a newer release, the latest already, or a failure."""

    outcome: Literal["available", "current", "error"]
    current_version: str
    latest: LatestRelease | None = None
    detail: str = ""


class Transport(Protocol):
    """What the update check needs from a network: one GET and an answer."""

    def get(self, url: str, *, timeout_ms: int, on_done: Callable[[int, bytes], None]) -> None:
        """Fetch ``url``; later call ``on_done(status, body)`` (status 0 = network error)."""
        ...  # pragma: no cover - protocol


class QtTransport:
    """The real transport: one ``QNetworkAccessManager`` GET, GitHub headers, a timeout.

    Every outcome that is not a 2xx answer reaches ``on_done`` as status ``0`` with an
    empty body, so the caller never has to inspect ``QNetworkReply`` enum values. A
    2xx passes its body through unchanged. ``on_done`` runs on the thread that called
    :meth:`get` (Qt delivers a reply on its manager's thread), the GUI thread in the
    app. The transport keeps its replies alive until they settle.
    """

    def __init__(self, *, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> None:
        self._timeout_ms = timeout_ms
        self._manager = QNetworkAccessManager()
        self._replies: set[QNetworkReply] = set()

    def get(
        self,
        url: str,
        *,
        timeout_ms: int | None = None,
        on_done: Callable[[int, bytes], None],
    ) -> None:
        request = QNetworkRequest(QUrl(url))
        # GitHub's API asks clients to identify themselves and picks the JSON media type.
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", f"CurveStudio-desktop/{__version__}".encode("ascii"))
        request.setTransferTimeout(self._timeout_ms if timeout_ms is None else timeout_ms)
        reply = self._manager.get(request)
        self._replies.add(reply)
        reply.finished.connect(lambda: self._settled(reply, on_done))

    def _settled(self, reply: QNetworkReply, on_done: Callable[[int, bytes], None]) -> None:
        status = reply.attribute(QNetworkRequest.Attribute.HttpStatusCodeAttribute)
        code = status if isinstance(status, int) else 0
        ok = reply.error() == QNetworkReply.NetworkError.NoError and 200 <= code < 300
        if ok:
            raw = reply.readAll().data()
            body = raw if isinstance(raw, bytes) else bytes(raw)
        else:
            body = b""
        self._replies.discard(reply)
        # Delete on the next event-loop turn, never during the finished signal itself.
        if QCoreApplication.instance() is not None:
            QTimer.singleShot(0, reply.deleteLater)
        else:
            reply.deleteLater()
        on_done(code if ok else 0, body)


def parse_version(text: str) -> tuple[int, ...]:
    """A semantic version's numeric parts: ``v1.16.0`` -> ``(1, 16, 0)``.

    A leading ``v`` or ``V``, a pre-release suffix after ``-`` and build metadata after
    ``+`` are ignored; the remaining dot-separated parts must all be digits. Anything
    else raises ``ValueError``.
    """
    raw = text.strip()
    if raw[:1] in {"v", "V"}:
        raw = raw[1:]
    raw = raw.split("+", 1)[0].split("-", 1)[0]
    parts = raw.split(".")
    if not raw or any(not part.isdigit() for part in parts):
        raise ValueError(f"not a version: {text!r}")
    return tuple(int(part) for part in parts)


def _padded(version: tuple[int, ...], width: int) -> tuple[int, ...]:
    return version + (0,) * (width - len(version))


def version_is_newer(latest: tuple[int, ...], current: tuple[int, ...]) -> bool:
    """Whether ``latest`` is a higher version than ``current`` (zero-padded comparison)."""
    width = max(len(latest), len(current))
    return _padded(latest, width) > _padded(current, width)


def is_newer(latest_tag: str, current_version: str) -> bool:
    """Whether the release ``latest_tag`` is newer than ``current_version``."""
    return version_is_newer(parse_version(latest_tag), parse_version(current_version))


def _usable_release_url(value: object) -> str | None:
    """``value`` when it is an absolute HTTP(S) URL, else ``None``."""
    if not isinstance(value, str) or not value:
        return None
    url = QUrl(value)
    if not url.isValid() or url.scheme() not in {"http", "https"}:
        return None
    return value


def parse_latest_release(body: bytes) -> LatestRelease:
    """Read GitHub's latest-release JSON; raise ``ValueError`` when it is not usable."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("the update check got an unreadable answer") from exc
    if not isinstance(payload, dict):
        raise ValueError("the update check got an unexpected answer")
    tag = payload.get("tag_name")
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("the update check found no release tag")
    tag = tag.strip()
    version = parse_version(tag)
    release_url = _usable_release_url(payload.get("html_url")) or RELEASES_URL
    return LatestRelease(tag=tag, version=version, release_url=release_url)


def build_result(status: int, body: bytes, current_version: str = __version__) -> UpdateCheck:
    """Turn one transport answer into what the dialog shows."""
    if not 200 <= status < 300:
        detail = (
            "the request could not reach the update service"
            if status <= 0
            else f"the update service answered with status {status}"
        )
        return UpdateCheck("error", current_version, detail=detail)
    try:
        latest = parse_latest_release(body)
        current = parse_version(current_version)
    except ValueError as exc:
        return UpdateCheck("error", current_version, detail=str(exc))
    if version_is_newer(latest.version, current):
        return UpdateCheck("available", current_version, latest=latest)
    return UpdateCheck("current", current_version, latest=latest)


_transport: QtTransport | None = None
"""The app's one update-check transport, built the first time the user checks."""


def check_for_updates(
    *,
    on_result: Callable[[UpdateCheck], None],
    current_version: str = __version__,
    transport: Transport | None = None,
    url: str | None = None,
    timeout_ms: int = DEFAULT_TIMEOUT_MS,
) -> bool:
    """Start one latest-release GET; return whether a request was started.

    Call on the GUI thread. The destination is :data:`LATEST_RELEASE_URL` unless ``url``
    overrides it (tests). ``on_result`` receives the :class:`UpdateCheck` on the thread
    that called this. A transport that cannot even start the request returns ``False``
    and calls nothing; the caller reports that failure itself.
    """
    global _transport

    target = LATEST_RELEASE_URL if url is None else url
    if transport is None:
        if _transport is None:
            _transport = QtTransport()
        transport = _transport

    def settled(status: int, body: bytes) -> None:
        on_result(build_result(status, body, current_version))

    try:
        transport.get(target, timeout_ms=timeout_ms, on_done=settled)
    except Exception:
        # A transport that cannot start is a failure like any other; the window shows
        # the friendly offline message instead of a traceback.
        return False
    return True


__all__ = [
    "DEFAULT_TIMEOUT_MS",
    "LatestRelease",
    "QtTransport",
    "Transport",
    "UpdateCheck",
    "build_result",
    "check_for_updates",
    "is_newer",
    "parse_latest_release",
    "parse_version",
    "version_is_newer",
]
