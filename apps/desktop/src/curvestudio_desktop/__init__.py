"""ConcreteInfo CurveStudio desktop application (PySide6).

The package is organised model-view-controller: ``controllers`` hold the logic and
stay free of Qt widgets (usable headless), ``views`` are thin widgets, and every
engine call goes through :mod:`curvestudio.workflow`, :mod:`curvestudio.project`
or :mod:`curvestudio.data` types — never the maths layers directly.
"""

__version__ = "1.15.0"

APP_NAME = "ConcreteInfo CurveStudio"
ORG_NAME = "ConcreteInfo"

INSTALL_RECORD_URL = "https://curvestudio.concreteinfo.online/api/v1/installs"
"""The one address the desktop app ever connects to: its anonymous install record."""

FEEDBACK_URL = "https://curvestudio.concreteinfo.online/api/v1/feedback"
"""Where Help → Send feedback… posts, when the user asks it to: the second, and last,
address the app knows. Nothing else ever leaves the machine."""

NO_NETWORK_NOTE = "Offline-ready · no account"
"""What the status bar says: the app works fully offline and has no account. The only things
it ever sends are the install record (:mod:`curvestudio_desktop.install_record`) and, when
the user explicitly asks, their feedback (:mod:`curvestudio_desktop.feedback`)."""
