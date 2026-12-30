"""Help → Check for updates…: the manual release check, its transport and its dialog.

The module makes one GET to GitHub's latest-release endpoint only when the user asks;
nothing runs at construction or on a timer. These tests drive the check through a
recording transport (newer, current, offline/bad answers), exercise the real Qt transport
against a mocked ``QNetworkReply`` and a local HTTP server, and pin the menu wiring so a
newer release offers its page while every failure stays a friendly message.
"""

import json
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtCore import QByteArray, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkReply
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QPushButton

from curvestudio_desktop import (
    LATEST_RELEASE_URL,
    RELEASES_URL,
    __version__,
    updates,
)
from curvestudio_desktop.updates import (
    DEFAULT_TIMEOUT_MS,
    LatestRelease,
    QtTransport,
    UpdateCheck,
    build_result,
    check_for_updates,
    is_newer,
    parse_latest_release,
    parse_version,
    version_is_newer,
)
from curvestudio_desktop.views.update_dialog import (
    AVAILABLE_TEXT,
    ERROR_TEXT,
    LATEST_TEXT,
    OPEN_RELEASE_TEXT,
    TITLE,
    UpdateDialog,
)

RELEASE_URL = "https://github.com/amitwh/ConcreteInfo_CurveStudio/releases/tag/v1.16.0"


def release_body(tag: str, url: str | None = RELEASE_URL) -> bytes:
    payload: dict[str, str] = {"tag_name": tag}
    if url is not None:
        payload["html_url"] = url
    return json.dumps(payload).encode("utf-8")


class RecordingTransport:
    """Stands in for the network: records each GET and answers from the test's script."""

    def __init__(self, status: int = 200, body: bytes = b"", *, settle: bool = True) -> None:
        self.status = status
        self.body = body
        self.settle = settle
        self.requests: list[tuple[str, int, Callable[[int, bytes], None]]] = []

    def get(self, url: str, *, timeout_ms: int, on_done: Callable[[int, bytes], None]) -> None:
        self.requests.append((url, timeout_ms, on_done))
        if self.settle:
            on_done(self.status, self.body)

    def urls(self) -> list[str]:
        return [url for url, _timeout, _done in self.requests]


@pytest.fixture(autouse=True)
def _a_clean_start(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts with no transport carried over."""
    monkeypatch.setattr(updates, "_transport", None)
    yield
    monkeypatch.setattr(updates, "_transport", None)


# -- versions ------------------------------------------------------------------------------------


def test_parse_version_accepts_v_prefix_and_suffixes() -> None:
    assert parse_version("v1.16.0") == (1, 16, 0)
    assert parse_version("1.15.0") == (1, 15, 0)
    assert parse_version(" V2.0 ") == (2, 0)
    assert parse_version("v1.16.0-rc1") == (1, 16, 0)
    assert parse_version("v1.16.0+build.5") == (1, 16, 0)
    for bad in ("", "latest", "v1.x.0", "1..2", "v"):
        with pytest.raises(ValueError):
            parse_version(bad)


def test_is_newer_compares_version_tuples_not_strings() -> None:
    assert is_newer("v1.16.0", "1.15.0") is True
    assert is_newer("1.15.0", "1.15.0") is False
    assert is_newer("v1.15.0.0", "1.15.0") is False  # zero padding is equal
    assert is_newer("v1.15.1", "1.15.0") is True
    assert is_newer("v1.10.0", "1.9.0") is True  # 10 > 9, not lexicographic
    assert is_newer("v1.9.0", "1.10.0") is False
    assert version_is_newer((2,), (1, 99, 99)) is True


def test_parse_latest_release_reads_tag_and_page_and_falls_back() -> None:
    latest = parse_latest_release(release_body("v1.16.0"))
    assert latest.tag == "v1.16.0"
    assert latest.version == (1, 16, 0)
    assert latest.display_version == "1.16.0"
    assert latest.release_url == RELEASE_URL

    # no usable html_url: the package's releases page is the fallback
    for missing in (None, "", "ftp://example.invalid/release"):
        fallback = parse_latest_release(release_body("v1.16.0", missing))
        assert fallback.release_url == RELEASES_URL

    for bad in (b"not json", b"[]", b"{}", b'{"tag_name": "v?"}', b'{"tag_name": 3}'):
        with pytest.raises(ValueError):
            parse_latest_release(bad)


# -- the check, through a fake transport ---------------------------------------------------------


def test_a_newer_release_is_reported_with_its_page() -> None:
    transport = RecordingTransport(body=release_body("v1.16.0"))
    results: list[UpdateCheck] = []

    assert (
        check_for_updates(
            on_result=results.append,
            current_version="1.15.0",
            transport=transport,
        )
        is True
    )

    url, timeout_ms, _done = transport.requests[0]
    assert url == LATEST_RELEASE_URL
    assert timeout_ms == DEFAULT_TIMEOUT_MS == 10_000
    result = results[0]
    assert result.outcome == "available"
    assert result.current_version == "1.15.0"
    assert result.latest is not None
    assert result.latest.tag == "v1.16.0"
    assert result.latest.display_version == "1.16.0"
    assert result.latest.release_url == RELEASE_URL
    assert result.detail == ""


def test_the_current_version_is_reported_as_latest() -> None:
    transport = RecordingTransport(body=release_body("v1.15.0"))
    results: list[UpdateCheck] = []
    assert check_for_updates(
        on_result=results.append, current_version="1.15.0", transport=transport
    )
    assert results[0].outcome == "current"
    assert results[0].latest is not None and results[0].latest.display_version == "1.15.0"


def test_an_offline_answer_is_a_friendly_error() -> None:
    transport = RecordingTransport(status=0, body=b"")
    results: list[UpdateCheck] = []
    assert check_for_updates(
        on_result=results.append, current_version="1.15.0", transport=transport
    )
    result = results[0]
    assert result.outcome == "error"
    assert result.latest is None
    assert result.detail == "the request could not reach the update service"


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (404, b""),
        (500, b""),
        (200, b"not json"),
        (200, b"{}"),
        (200, release_body("v?")),
    ],
)
def test_a_bad_answer_is_an_error(status: int, body: bytes) -> None:
    result = build_result(status, body, "1.15.0")
    assert result.outcome == "error"
    assert result.latest is None
    assert result.detail


def test_a_transport_that_cannot_start_reports_false_and_no_result() -> None:
    class BrokenTransport:
        def get(self, _url: str, *, timeout_ms: int, on_done: Callable[[int, bytes], None]) -> None:
            raise OSError("no network stack at all")

    results: list[UpdateCheck] = []
    assert (
        check_for_updates(
            on_result=results.append, current_version="1.15.0", transport=BrokenTransport()
        )
        is False
    )
    assert results == []


def test_check_for_updates_is_never_started_by_importing_or_building() -> None:
    """The module is manual: no transport is built until a caller starts a check."""
    assert updates._transport is None


# -- the real Qt transport -----------------------------------------------------------------------


class FakeReply:
    """A mocked ``QNetworkReply``: the fields ``QtTransport._settled`` reads."""

    def __init__(
        self,
        *,
        status: object,
        error: QNetworkReply.NetworkError = QNetworkReply.NetworkError.NoError,
        body: bytes = b"",
    ) -> None:
        self._status = status
        self._error = error
        self._body = body
        self.deleted = False

    def attribute(self, _attribute: object) -> object:
        return self._status

    def error(self) -> QNetworkReply.NetworkError:
        return self._error

    def readAll(self) -> QByteArray:
        return QByteArray(self._body)

    def deleteLater(self) -> None:
        self.deleted = True


def test_the_qt_transport_passes_a_2xx_body_and_maps_failures(qtbot) -> None:
    transport = QtTransport()
    body = release_body("v1.16.0")
    ok_reply = FakeReply(status=200, body=body)
    transport._replies.add(ok_reply)
    answers: list[tuple[int, bytes]] = []

    transport._settled(ok_reply, lambda status, payload: answers.append((status, payload)))

    assert answers == [(200, body)]
    qtbot.waitUntil(lambda: ok_reply.deleted, timeout=1000)
    assert ok_reply not in transport._replies

    # an HTTP error and a connection error both reach the caller as status 0
    for reply in (
        FakeReply(status=500),
        FakeReply(status=0, error=QNetworkReply.NetworkError.ConnectionRefusedError),
        FakeReply(status=None),
    ):
        transport._replies.add(reply)
        transport._settled(reply, lambda status, payload: answers.append((status, payload)))
        assert answers[-1] == (0, b"")
        qtbot.waitUntil(lambda reply=reply: reply.deleted, timeout=1000)
    assert transport._replies == set()


def test_the_result_builds_a_newer_check_from_the_mocked_reply_body() -> None:
    reply = FakeReply(status=200, body=release_body("v1.16.0"))
    results: list[UpdateCheck] = []
    QtTransport()._settled(
        reply,
        lambda status, body: results.append(build_result(status, body, "1.15.0")),
    )
    assert results[0].outcome == "available"
    assert results[0].latest is not None
    assert results[0].latest.release_url == RELEASE_URL


@contextmanager
def serving_get(status: int, body: bytes) -> Iterator[tuple[str, list[str]]]:
    """A local server answering every GET with ``status`` and ``body``."""
    paths: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            paths.append(self.path)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, _format: str, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/releases/latest", paths
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_the_real_transport_gets_the_release_json(qtbot) -> None:
    with serving_get(200, release_body("v1.16.0")) as (url, paths):
        transport = QtTransport(timeout_ms=2000)
        results: list[UpdateCheck] = []
        assert check_for_updates(
            on_result=results.append,
            current_version="1.15.0",
            transport=transport,
            url=url,
        )
        qtbot.waitUntil(lambda: bool(results), timeout=10_000)

    assert paths == ["/releases/latest"]
    assert results[0].outcome == "available"
    assert results[0].latest is not None and results[0].latest.display_version == "1.16.0"


def test_the_real_transport_reports_an_http_error_as_an_offline_error(qtbot) -> None:
    with serving_get(500, b"") as (url, _paths):
        transport = QtTransport(timeout_ms=2000)
        results: list[UpdateCheck] = []
        assert check_for_updates(
            on_result=results.append,
            current_version="1.15.0",
            transport=transport,
            url=url,
        )
        qtbot.waitUntil(lambda: bool(results), timeout=10_000)
    assert results[0].outcome == "error"


# -- the dialog ----------------------------------------------------------------------------------


def _available() -> UpdateCheck:
    return UpdateCheck(
        "available",
        "1.15.0",
        latest=LatestRelease("v1.16.0", (1, 16, 0), RELEASE_URL),
    )


def test_the_available_dialog_offers_the_release_page_and_opens_it(qtbot, monkeypatch) -> None:
    dialog = UpdateDialog(_available())
    qtbot.addWidget(dialog)
    assert dialog.windowTitle() == TITLE
    assert dialog.isModal()
    assert dialog.message_label.text() == AVAILABLE_TEXT.format(version="1.16.0", current="1.15.0")
    assert dialog.open_button is not None
    assert dialog.open_button.text() == OPEN_RELEASE_TEXT

    opened: list[QUrl] = []
    monkeypatch.setattr(
        QDesktopServices, "openUrl", staticmethod(lambda url: opened.append(url) or True)
    )
    dialog.open_button.click()
    assert opened == [QUrl(RELEASE_URL)]
    assert dialog.result() == QDialog.DialogCode.Accepted


def test_the_current_dialog_says_so_with_no_release_button(qtbot) -> None:
    dialog = UpdateDialog(UpdateCheck("current", "1.15.0"))
    qtbot.addWidget(dialog)
    assert dialog.message_label.text() == LATEST_TEXT.format(version="1.15.0")
    assert dialog.open_button is None


def test_the_error_dialog_is_friendly_and_keeps_the_detail(qtbot) -> None:
    dialog = UpdateDialog(
        UpdateCheck("error", "1.15.0", detail="the request could not reach the update service")
    )
    qtbot.addWidget(dialog)
    text = dialog.message_label.text()
    assert text.startswith(ERROR_TEXT)
    assert "the request could not reach the update service" in text
    assert dialog.open_button is None
    assert isinstance(dialog.buttons.button(QDialogButtonBox.StandardButton.Close), QPushButton)


# -- the Help menu and window wiring -------------------------------------------------------------


def test_the_help_menu_offers_check_for_updates_and_never_calls_it_on_build(
    make_window, qtbot, monkeypatch
) -> None:
    calls: list[dict[str, object]] = []

    def fake_check(**kwargs: object) -> bool:
        calls.append(kwargs)
        return True

    monkeypatch.setattr(updates, "check_for_updates", fake_check)
    window = make_window()
    qtbot.addWidget(window)

    assert calls == []  # opening a window never checks the network
    action = window.action_check_updates
    assert action.text() == "Check for updates…"
    assert action in window.help_menu.actions()
    assert action.statusTip() == "Check GitHub for a newer CurveStudio release"
    assert action.isEnabled() is True
    # the feedback entry still sits before the separator (its own test pins that)
    actions = window.help_menu.actions()
    following = actions[actions.index(window.action_send_feedback) + 1]
    assert following.isSeparator() is True


def test_triggering_the_action_starts_one_check_and_reports_newer(
    make_window, qtbot, monkeypatch
) -> None:
    pending: list[Callable[[UpdateCheck], None]] = []

    def fake_check(*, on_result: Callable[[UpdateCheck], None]) -> bool:
        pending.append(on_result)
        return True

    monkeypatch.setattr(updates, "check_for_updates", fake_check)
    window = make_window()
    qtbot.addWidget(window)
    shown: list[UpdateCheck] = []
    monkeypatch.setattr(window, "show_update_result", shown.append)

    window.action_check_updates.trigger()

    assert len(pending) == 1
    assert window.action_check_updates.isEnabled() is False  # disabled while waiting
    assert "Checking for updates" in window.statusBar().currentMessage()

    pending[0](_available())
    assert window.action_check_updates.isEnabled() is True
    assert shown == [_available()]
    assert "1.16.0" in window.statusBar().currentMessage()


def test_a_check_that_cannot_start_shows_the_friendly_error(
    make_window, qtbot, monkeypatch
) -> None:
    monkeypatch.setattr(updates, "check_for_updates", lambda **_kwargs: False)
    window = make_window()
    qtbot.addWidget(window)
    shown: list[UpdateCheck] = []
    monkeypatch.setattr(window, "show_update_result", shown.append)

    window.action_check_updates.trigger()

    assert window.action_check_updates.isEnabled() is True
    assert len(shown) == 1
    assert shown[0].outcome == "error"
    assert shown[0].detail == "the request could not be started"
    assert window.statusBar().currentMessage() == "Could not check for updates"


def test_the_real_module_runs_through_the_window_with_a_fake_transport(
    make_window, qtbot, monkeypatch
) -> None:
    transport = RecordingTransport(body=release_body("v99.0.0", None))
    monkeypatch.setattr(updates, "_transport", transport)
    window = make_window()
    qtbot.addWidget(window)
    shown: list[UpdateCheck] = []
    monkeypatch.setattr(window, "show_update_result", shown.append)

    window.action_check_updates.trigger()

    assert transport.urls() == [LATEST_RELEASE_URL]
    assert len(shown) == 1 and shown[0].outcome == "available"
    assert shown[0].current_version == __version__
    assert shown[0].latest is not None
    assert shown[0].latest.release_url == RELEASES_URL
    assert window.action_check_updates.isEnabled() is True


def test_show_update_result_shows_the_dialog_with_the_result(
    make_window, qtbot, monkeypatch
) -> None:
    from curvestudio_desktop.views import update_dialog

    shown: list[UpdateCheck] = []

    class FakeDialog:
        def __init__(self, result: UpdateCheck, _parent: object = None) -> None:
            shown.append(result)

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(update_dialog, "UpdateDialog", FakeDialog)
    window = make_window()
    qtbot.addWidget(window)
    result = UpdateCheck("current", "1.15.0")
    window.show_update_result(result)
    assert shown == [result]


def test_the_update_destinations_are_github_and_the_product_host_is_untouched() -> None:
    assert LATEST_RELEASE_URL == (
        "https://api.github.com/repos/amitwh/ConcreteInfo_CurveStudio/releases/latest"
    )
    assert RELEASES_URL == "https://github.com/amitwh/ConcreteInfo_CurveStudio/releases"
