"""The second sanctioned network call: the feedback report the user asks to send.

Help → Send feedback… posts exactly what the form holds — the category's word, the
message (at most 4000 characters), the optional reply address and the page word — and
nothing else, to the product host's feedback endpoint. A failure is not silent, unlike
the install record: the dialog says so and keeps the message for a retry.

The real transport is exercised against a local ``http.server``: a test may import
``http``, the package never does (``test_desktop_offline.py`` keeps that true, and
pins this module beside the install record as the only QtNetwork importers).
"""

import json
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PySide6.QtWidgets import QDialogButtonBox, QPushButton

from curvestudio_desktop import FEEDBACK_URL, feedback
from curvestudio_desktop.feedback import (
    CATEGORIES,
    DEFAULT_CATEGORY,
    DEFAULT_TIMEOUT_MS,
    FEEDBACK_URL_ENV,
    MAX_MESSAGE_LENGTH,
    QtTransport,
    build_payload,
    send_feedback,
)

Request = tuple[str, dict[str, str], int, Callable[[bool], None]]
"""``(url, body, timeout in ms, the completion callback)`` of one posted report."""


class RecordingTransport:
    """Stands in for the network: records each request, answers from the test's script."""

    def __init__(self, *, ok: bool = True, settle: bool = True) -> None:
        self.ok = ok
        self.settle = settle  # False keeps the request "in flight" until the test says otherwise
        self.requests: list[Request] = []

    def post(
        self, url: str, body: bytes, *, timeout_ms: int, on_done: Callable[[bool], None]
    ) -> None:
        self.requests.append((url, json.loads(body), timeout_ms, on_done))
        if self.settle:
            on_done(self.ok)

    def payload(self, index: int = 0) -> dict[str, str]:
        return self.requests[index][1]

    def urls(self) -> list[str]:
        return [request[0] for request in self.requests]


@pytest.fixture(autouse=True)
def _a_clean_start(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Every test starts clean: no variable set, no transport carried over.

    The directory's conftest switches feedback off through the environment; here the
    destination is the constant again, and only the fakes ever "send". A test that
    exercises the variable sets it itself.
    """
    monkeypatch.delenv(FEEDBACK_URL_ENV, raising=False)
    feedback._transport = None
    yield
    feedback._transport = None


# -- what is sent --------------------------------------------------------------------------------


def test_a_report_posts_exactly_the_listed_fields_to_the_constant() -> None:
    transport = RecordingTransport()

    assert (
        send_feedback(
            build_payload("missing", "A tiling tab would help"),
            on_done=lambda _ok: None,
            transport=transport,
        )
        is True
    )

    url, body, timeout_ms, _done = transport.requests[0]
    assert url == FEEDBACK_URL
    assert timeout_ms == DEFAULT_TIMEOUT_MS == 10_000
    assert body == {"category": "missing", "message": "A tiling tab would help", "page": "desktop"}
    assert set(body) == {"category", "message", "page"}  # no address, so none is invented


def test_the_payload_uses_the_servers_words_and_keeps_only_the_contract() -> None:
    # an unknown category is the neutral word, never a blank
    assert build_payload("broken", "It crashes")["category"] == DEFAULT_CATEGORY == "other"
    for word in CATEGORIES:
        assert build_payload(word, "x")["category"] == word

    # the message is trimmed and cut to the server's cap
    long = build_payload("works", f"  {'x' * (MAX_MESSAGE_LENGTH + 50)}  ")
    assert long["message"] == "x" * MAX_MESSAGE_LENGTH
    assert len(build_payload("works", " spaced ")["message"]) < len(" spaced ")

    # the address joins only when there is one: the field is optional
    assert "email" not in build_payload("works", "It works", "  ")
    assert build_payload("works", "It works", " someone@example.org ")["email"] == (
        "someone@example.org"
    )


def test_a_blank_message_is_not_a_report() -> None:
    with pytest.raises(ValueError):
        build_payload("works", "   ")
    with pytest.raises(ValueError):
        build_payload("works", "")


# -- where it is sent, and when not --------------------------------------------------------------


def test_the_environment_overrides_the_constant_and_empty_means_never_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = RecordingTransport()
    override = "https://example.invalid/api/v1/feedback"

    # an empty URL, given or in the environment, means never send — and no transport
    assert send_feedback({"page": "desktop"}, on_done=lambda _ok: None, url="") is False
    monkeypatch.setenv(FEEDBACK_URL_ENV, "")
    assert send_feedback({"page": "desktop"}, on_done=lambda _ok: None) is False
    assert transport.requests == []

    # the environment variable overrides the constant
    monkeypatch.setenv(FEEDBACK_URL_ENV, override)
    assert send_feedback({"page": "desktop"}, on_done=lambda _ok: None, transport=transport) is True
    assert transport.urls() == [override]

    # an unset variable falls back to the constant
    monkeypatch.delenv(FEEDBACK_URL_ENV)
    assert send_feedback({"page": "desktop"}, on_done=lambda _ok: None, transport=transport) is True
    assert transport.urls() == [override, FEEDBACK_URL]


def test_no_transport_is_built_when_the_destination_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(FEEDBACK_URL_ENV, "")

    def forbidden(*_args: object, **_kwargs: object) -> None:
        pytest.fail("a transport was built although the destination is empty")

    monkeypatch.setattr(feedback, "QtTransport", forbidden)
    assert send_feedback({"page": "desktop"}, on_done=lambda _ok: None) is False


def test_a_transport_that_cannot_start_is_reported_as_not_started() -> None:
    class BrokenTransport:
        def post(
            self,
            _url: str,
            _body: bytes,
            *,
            timeout_ms: int,
            on_done: Callable[[bool], None],
        ) -> None:
            raise OSError("no network stack at all")

    answers: list[bool] = []
    assert (
        send_feedback({"page": "desktop"}, on_done=answers.append, transport=BrokenTransport())
        is False
    )
    assert answers == []  # nothing was sent, and the dialog learns it from the return value


# -- the real transport, against a local server --------------------------------------------------


@contextmanager
def serving(status: int) -> Iterator[tuple[str, list[tuple[str, bytes]]]]:
    """A local server answering every POST with ``status``; the bodies are recorded."""
    received: list[tuple[str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            received.append((self.path, self.rfile.read(length)))
            self.send_response(status)
            self.end_headers()

        def log_message(self, _format: str, *_args: object) -> None:
            pass  # the test log does not need the server's request lines

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/feedback", received
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def post_and_wait(qtbot, url: str, body: bytes) -> bool:
    """One real POST through the real transport; returns what it reported once done.

    The transport is held in a local: the manager owns the in-flight reply, so it must
    outlive the request (an inline argument would be collected before the answer lands).
    """
    transport = QtTransport(timeout_ms=2000)
    answers: list[bool] = []
    send_feedback(json.loads(body), on_done=answers.append, transport=transport, url=url)
    qtbot.waitUntil(lambda: bool(answers), timeout=10_000)
    return answers[0]


def test_the_real_transport_posts_json_and_reports_a_2xx(qtbot) -> None:
    # compact, exactly as send_feedback serialises it: the server sees these bytes
    body = json.dumps(build_payload("works", "It works"), separators=(",", ":")).encode()

    with serving(200) as (url, received):
        assert post_and_wait(qtbot, url, body) is True

    assert received == [("/feedback", body)]


@pytest.mark.parametrize("status", [422, 429])
def test_a_422_and_a_429_count_as_failures_so_the_dialog_can_say_so(qtbot, status: int) -> None:
    with serving(status) as (url, _received):
        assert post_and_wait(qtbot, url, b"{}") is False


def test_the_real_transport_reports_a_failure_when_nothing_listens(qtbot) -> None:
    with socket.socket() as probe:  # a port that was free a moment ago, with no listener behind it
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    transport = QtTransport(timeout_ms=2000)  # held, like post_and_wait: it owns the reply
    answers: list[bool] = []
    send_feedback(
        {"page": "desktop"},
        on_done=answers.append,
        transport=transport,
        url=f"http://127.0.0.1:{port}/feedback",
    )
    qtbot.waitUntil(lambda: bool(answers), timeout=10_000)
    assert answers == [False]


# -- the dialog ----------------------------------------------------------------------------------


@pytest.fixture()
def dialog(qtbot):
    """A shown feedback dialog standing in for Help → Send feedback…."""
    from curvestudio_desktop.views.feedback_dialog import FeedbackDialog

    window = FeedbackDialog()
    qtbot.addWidget(window)
    window.show()
    return window


def test_the_dialog_builds_with_the_intro_the_four_categories_and_send_off(dialog) -> None:
    from curvestudio_desktop.views.feedback_dialog import (
        CATEGORY_LABELS,
        INTRO_TEXT,
        NOTE_TEXT,
    )

    window = dialog

    assert window.intro_label.text() == INTRO_TEXT
    assert window.intro_label.text() == (
        "Tell us what works, what is wrong, or what to add — it goes to the team behind "
        "CurveStudio."
    )
    assert window.note_label.text() == NOTE_TEXT
    assert [button.text() for button in window._category_buttons.values()] == [
        label for _word, label in CATEGORY_LABELS
    ]
    assert [word for word, _label in CATEGORY_LABELS] == list(CATEGORIES)
    assert window.category() == DEFAULT_CATEGORY  # the neutral answer is checked, not a blank
    assert window.isModal()
    assert window.counter_label.text() == "0 / 4000"
    assert window.send_button.isEnabled() is False  # nothing to say yet


def test_the_category_radios_map_to_the_servers_words(dialog) -> None:
    for word, button in dialog._category_buttons.items():
        button.setChecked(True)
        assert dialog.category() == word


def test_typing_enables_send_and_the_counter_counts_down(dialog) -> None:
    dialog.message_edit.setPlainText("hello")
    assert dialog.counter_label.text() == "5 / 4000"
    assert dialog.send_button.isEnabled() is True

    dialog.message_edit.setPlainText("   ")
    assert dialog.send_button.isEnabled() is False  # whitespace is nothing to say


def test_the_message_is_hard_capped_at_4000_characters(dialog) -> None:
    dialog.message_edit.setPlainText("x" * (MAX_MESSAGE_LENGTH + 500))

    assert len(dialog.message()) == MAX_MESSAGE_LENGTH
    assert dialog.counter_label.text() == "4000 / 4000"


def test_send_posts_the_form_and_shows_the_thank_you(dialog) -> None:
    transport = RecordingTransport()
    dialog._transport = transport
    dialog.message_edit.setPlainText("  The ranking export forgets my byline.  ")
    dialog.email_edit.setText(" someone@example.org ")
    dialog._category_buttons["incorrect"].setChecked(True)

    dialog.send_button.click()

    url, payload, timeout_ms, _done = transport.requests[0]
    assert url == FEEDBACK_URL
    assert timeout_ms == DEFAULT_TIMEOUT_MS
    assert payload == {
        "category": "incorrect",
        "message": "The ranking export forgets my byline.",
        "page": "desktop",
        "email": "someone@example.org",
    }
    assert dialog._stack.currentIndex() == 1  # the form made way for the thank-you
    assert dialog.thank_you_label.text() == "Thank you — your feedback was sent."


def test_send_with_no_address_posts_exactly_the_three_fields(dialog) -> None:
    transport = RecordingTransport()
    dialog._transport = transport
    dialog.message_edit.setPlainText("It works well")

    dialog.send_button.click()

    assert "email" not in transport.payload()
    assert set(transport.payload()) == {"category", "message", "page"}


def test_while_a_request_is_in_flight_the_button_is_busy_until_the_answer(dialog) -> None:
    transport = RecordingTransport(settle=False)
    dialog._transport = transport
    dialog.message_edit.setPlainText("Waiting on the wire")

    dialog.send_button.click()

    assert dialog.send_button.isEnabled() is False
    assert dialog.send_button.text() == "Sending…"

    _url, _body, _timeout, done = transport.requests[0]
    done(True)
    assert dialog._stack.currentIndex() == 1
    assert dialog.send_button.text() == "Send"  # restored for nothing: the form is gone
    assert dialog.send_button.isEnabled() is True


def test_a_failure_shows_the_error_and_keeps_the_message_for_a_retry(dialog) -> None:
    transport = RecordingTransport(ok=False)
    dialog._transport = transport
    dialog.message_edit.setPlainText("Check my words before you drop them")
    dialog.error_label.hide()

    dialog.send_button.click()

    assert dialog.error_label.isHidden() is False
    assert dialog.error_label.text() == (
        "Feedback could not be sent — check your connection and try again."
    )
    assert dialog.message() == "Check my words before you drop them"
    assert dialog._stack.currentIndex() == 0  # still the form
    assert dialog.send_button.isEnabled() is True
    assert dialog.send_button.text() == "Send"

    # and the retry goes out with the same contents
    transport.ok = True
    dialog.send_button.click()
    assert len(transport.requests) == 2
    assert dialog._stack.currentIndex() == 1


def test_a_dialog_closed_while_in_flight_ignores_the_late_answer(dialog) -> None:
    transport = RecordingTransport(settle=False)
    dialog._transport = transport
    dialog.message_edit.setPlainText("Closing before the answer lands")
    dialog.send_button.click()

    dialog.reject()  # the user gives up: the app keeps working offline
    assert dialog._abandoned is True

    _url, _body, _timeout, done = transport.requests[0]
    done(False)  # the failure arrives late — and must reach nothing
    assert dialog._in_flight is True  # _on_sent returned before touching any state


# -- where the dialog hangs ----------------------------------------------------------------------


def test_the_help_menu_offers_send_feedback(make_window) -> None:
    window = make_window()

    action = window.action_send_feedback
    assert action.text() == "Send &feedback…"
    assert action in window.help_menu.actions()
    assert action.statusTip() == "Tell the team what works, what is wrong, or what to add"
    following = window.help_menu.actions()[window.help_menu.actions().index(action) + 1]
    assert following.isSeparator() is True  # the feedback entry sits with the help entries


def test_the_feedback_destination_is_the_product_host() -> None:
    """Beside the install record, on the same SaaS host whose endpoint accepts the report."""
    assert FEEDBACK_URL == "https://curvestudio.concreteinfo.online/api/v1/feedback"


def test_send_roles_are_send_and_close(dialog) -> None:
    """Send is the accept role (Enter), Close the reject role (Escape) — a dialog, as usual."""
    window = dialog

    assert window.buttons.buttonRole(window.send_button) == QDialogButtonBox.ButtonRole.AcceptRole
    close = window.buttons.findChild(QPushButton, "feedbackCloseButton")
    assert close is not None and close.text() == "Close"
    assert window.buttons.buttonRole(close) == QDialogButtonBox.ButtonRole.RejectRole
