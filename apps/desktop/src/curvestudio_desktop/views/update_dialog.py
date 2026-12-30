"""Help → Check for updates…: show what the manual check found.

One small modal dialog for all three outcomes: up to date, a newer release (with the
"Open release page" button that sends the release URL to the browser — nothing is ever
downloaded or installed), or a friendly offline/failure message. The check itself runs
asynchronously in :mod:`curvestudio_desktop.updates`; this view only renders its result.
"""

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from curvestudio_desktop.updates import UpdateCheck

TITLE = "Check for updates"
AVAILABLE_TEXT = "Version {version} is available — you are on {current}."
LATEST_TEXT = "You are on the latest version {version}."
ERROR_TEXT = "Could not check for updates — check your connection and try again."
OPEN_RELEASE_TEXT = "Open release page"


class UpdateDialog(QDialog):
    """The result of one manual update check."""

    def __init__(self, result: UpdateCheck, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.check_result = result
        self.setObjectName("updateDialog")
        self.setWindowTitle(TITLE)
        self.setModal(True)
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.setSpacing(8)

        self.message_label = QLabel(self._message())
        self.message_label.setObjectName("updateMessage")
        self.message_label.setWordWrap(True)
        layout.addWidget(self.message_label)

        self.buttons = QDialogButtonBox(self)
        close = self.buttons.addButton(QDialogButtonBox.StandardButton.Close)
        close.setObjectName("updateCloseButton")
        self.open_button: QPushButton | None = None
        if result.outcome == "available" and result.latest is not None:
            self.open_button = QPushButton(OPEN_RELEASE_TEXT, self)
            self.open_button.setObjectName("openReleasePageButton")
            self.open_button.clicked.connect(self.open_release_page)
            self.buttons.addButton(self.open_button, QDialogButtonBox.ButtonRole.ActionRole)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _message(self) -> str:
        result = self.check_result
        if result.outcome == "available" and result.latest is not None:
            return AVAILABLE_TEXT.format(
                version=result.latest.display_version, current=result.current_version
            )
        if result.outcome == "current":
            return LATEST_TEXT.format(version=result.current_version)
        detail = result.detail.strip()
        return f"{ERROR_TEXT}\n{detail}" if detail else ERROR_TEXT

    def open_release_page(self) -> None:
        """Open the release page in the user's browser, then close the dialog."""
        if self.check_result.latest is None:
            return
        QDesktopServices.openUrl(QUrl(self.check_result.latest.release_url))
        self.accept()


__all__ = [
    "AVAILABLE_TEXT",
    "ERROR_TEXT",
    "LATEST_TEXT",
    "OPEN_RELEASE_TEXT",
    "TITLE",
    "UpdateDialog",
]
