"""Help → Send feedback…: what works, what is wrong, what to add — one POST, one answer.

The dialog is modal and holds four radio buttons, the message box (counted down to the
server's 4000-character cap), an optional reply address and a Send button. The report
leaves the computer only when Send is pressed (:mod:`curvestudio_desktop.feedback` does
the posting); while the request is out the button is busy, a 2xx replaces the form with
a short thank-you, and any other outcome — no connection, a refused answer, a build
that was never given a destination — shows an inline error and keeps every keystroke so
the user can simply try again. Closing the dialog while a request is out is allowed:
the app keeps working offline, and a late reply finds no dialog left to reach.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from curvestudio_desktop.feedback import (
    DEFAULT_CATEGORY,
    MAX_MESSAGE_LENGTH,
    Transport,
    build_payload,
    send_feedback,
)

TITLE = "Send feedback"
INTRO_TEXT = (
    "Tell us what works, what is wrong, or what to add — it goes to the team behind CurveStudio."
)
CATEGORY_LABELS: tuple[tuple[str, str], ...] = (
    ("works", "It works well"),
    ("incorrect", "Something is wrong or incorrect"),
    ("missing", "A feature is missing"),
    ("other", "Something else"),
)
"""(the server's word, the plain label) for each radio button, in that order."""

EMAIL_LABEL = "Contact e-mail (optional — so we can reply)"
NOTE_TEXT = "Sending feedback needs a connection; the app itself keeps working offline."
ERROR_TEXT = "Feedback could not be sent — check your connection and try again."
THANK_YOU_TEXT = "Thank you — your feedback was sent."
SENDING_TEXT = "Sending…"
COUNTER_FORMAT = "{} / {}"
"""The live count under the message box: characters typed, then the cap."""


class FeedbackDialog(QDialog):
    """Help → Send feedback…: a category, a message, an optional reply address, Send."""

    def __init__(
        self, parent: QWidget | None = None, *, transport: Transport | None = None
    ) -> None:
        super().__init__(parent)
        self._transport = transport  # None in the app: the real QtNetwork transport
        self._in_flight = False
        self._abandoned = False  # closed while a request was out: a late reply is dropped
        self.setObjectName("feedbackDialog")
        self.setWindowTitle(TITLE)
        self.setModal(True)
        # Wide enough for the intro and the radio labels; the texts wrap inside it.
        self.setMinimumWidth(520)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.setSpacing(8)
        self._stack = QStackedWidget()
        layout.addWidget(self._stack)
        self._stack.addWidget(self._build_form())
        self._stack.addWidget(self._build_thank_you())

    # -- construction ------------------------------------------------------------------------

    def _build_form(self) -> QWidget:
        """The report itself: the intro, the four categories, the message, the address."""
        form = QWidget()
        layout = QVBoxLayout(form)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.intro_label = QLabel(INTRO_TEXT)
        self.intro_label.setWordWrap(True)
        layout.addWidget(self.intro_label)

        self.category_group = QGroupBox("Category")
        choices = QVBoxLayout(self.category_group)
        self._category_buttons: dict[str, QRadioButton] = {}
        for word, label in CATEGORY_LABELS:
            button = QRadioButton(label)
            button.setObjectName(f"feedbackCategory{word.capitalize()}")
            self._category_buttons[word] = button
            choices.addWidget(button)
        self._category_buttons[DEFAULT_CATEGORY].setChecked(True)
        layout.addWidget(self.category_group)

        self.message_edit = QPlainTextEdit()
        self.message_edit.setObjectName("feedbackMessage")
        self.message_edit.setTabChangesFocus(True)
        self.message_edit.setFixedHeight(96)  # about four lines; longer reports scroll
        layout.addWidget(self.message_edit)
        counter_row = QHBoxLayout()
        counter_row.addStretch(1)
        self.counter_label = QLabel(COUNTER_FORMAT.format(0, MAX_MESSAGE_LENGTH))
        self.counter_label.setObjectName("feedbackCounter")
        counter_row.addWidget(self.counter_label)
        layout.addLayout(counter_row)

        self.email_label = QLabel(EMAIL_LABEL)
        layout.addWidget(self.email_label)
        self.email_edit = QLineEdit()
        self.email_edit.setObjectName("feedbackEmail")
        layout.addWidget(self.email_edit)

        self.note_label = QLabel(NOTE_TEXT)
        self.note_label.setWordWrap(True)
        self.note_label.setObjectName("feedbackNote")
        layout.addWidget(self.note_label)

        self.error_label = QLabel(ERROR_TEXT)
        self.error_label.setWordWrap(True)
        self.error_label.setObjectName("feedbackError")
        self.error_label.hide()
        layout.addWidget(self.error_label)

        self.buttons = QDialogButtonBox()
        self.send_button = self.buttons.addButton("Send", QDialogButtonBox.ButtonRole.AcceptRole)
        self.send_button.setObjectName("feedbackSendButton")
        self.send_button.setDefault(True)
        close = self.buttons.addButton("Close", QDialogButtonBox.ButtonRole.RejectRole)
        close.setObjectName("feedbackCloseButton")
        self.buttons.accepted.connect(self._send)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.message_edit.textChanged.connect(self._message_changed)
        self._refresh_send()  # nothing typed yet: Send stays off
        return form

    def _build_thank_you(self) -> QWidget:
        """The success page: one line and an OK button, where the form used to be."""
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addStretch(1)
        self.thank_you_label = QLabel(THANK_YOU_TEXT)
        self.thank_you_label.setWordWrap(True)
        self.thank_you_label.setObjectName("feedbackThankYou")
        self.thank_you_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.thank_you_label)
        layout.addStretch(1)
        ok = QPushButton("OK")
        ok.setObjectName("feedbackOkButton")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        layout.addWidget(ok, 0, Qt.AlignmentFlag.AlignRight)
        return page

    # -- reading the report ------------------------------------------------------------------

    def category(self) -> str:
        """The checked category's word for the server; the default is ``other``."""
        for word, button in self._category_buttons.items():
            if button.isChecked():
                return word
        return DEFAULT_CATEGORY  # unreachable through the UI: one button is always checked

    def message(self) -> str:
        """The message exactly as typed; trimming and the cap are ``build_payload``'s job."""
        return self.message_edit.toPlainText()

    def email(self) -> str:
        """The reply address, trimmed; empty means none."""
        return self.email_edit.text().strip()

    # -- the message box ---------------------------------------------------------------------

    def _message_changed(self) -> None:
        text = self.message_edit.toPlainText()
        if len(text) > MAX_MESSAGE_LENGTH:
            # a paste is the one way to overshoot the cap: cut back to it, keep the caret
            # near where it was (setPlainText resets the document, so a plain int survives)
            position = self.message_edit.textCursor().position()
            self.message_edit.setPlainText(text[:MAX_MESSAGE_LENGTH])
            cursor = self.message_edit.textCursor()
            cursor.setPosition(min(position, MAX_MESSAGE_LENGTH))
            self.message_edit.setTextCursor(cursor)
            text = self.message_edit.toPlainText()
        self.counter_label.setText(COUNTER_FORMAT.format(len(text), MAX_MESSAGE_LENGTH))
        self._refresh_send()

    def _refresh_send(self) -> None:
        """Send is on while there is something to say and no request is out."""
        self.send_button.setEnabled(bool(self.message().strip()) and not self._in_flight)

    # -- sending -----------------------------------------------------------------------------

    def _send(self) -> None:
        """Press Send: one POST of exactly the form's contents; the button waits on it."""
        if self._in_flight:
            return
        try:
            payload = build_payload(self.category(), self.message(), self.email())
        except ValueError:
            return  # no message to send: Send is disabled while the box is empty
        self._in_flight = True
        self.error_label.hide()
        self.send_button.setText(SENDING_TEXT)
        self._refresh_send()
        if not send_feedback(payload, on_done=self._on_sent, transport=self._transport):
            self._on_sent(False)  # never given a destination, or the transport gave up at once

    def _on_sent(self, sent: bool) -> None:
        """The answer landed: a 2xx shows the thank-you, anything else keeps the report."""
        if self._abandoned:
            return  # the dialog closed while the request was out; nothing left to reach
        self._in_flight = False
        self.send_button.setText("Send")
        self._refresh_send()
        if sent:
            self._stack.setCurrentIndex(1)
        else:
            self.error_label.show()  # the message stays in its box: one click retries

    def reject(self) -> None:
        """Close: a reply that arrives later finds no dialog left to reach."""
        self._abandoned = True
        super().reject()
