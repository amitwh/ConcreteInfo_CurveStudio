"""ConcreteInfo CurveStudio desktop application (PySide6).

The package is organised model-view-controller: ``controllers`` hold the logic and
stay free of Qt widgets (usable headless), ``views`` are thin widgets, and every
engine call goes through :mod:`curvestudio.workflow`, :mod:`curvestudio.project`
or :mod:`curvestudio.data` types — never the maths layers directly.
"""

__version__ = "1.16.0"

APP_NAME = "ConcreteInfo CurveStudio"
ORG_NAME = "ConcreteInfo"

INSTALL_RECORD_URL = "https://curvestudio.concreteinfo.online/api/v1/installs"
"""The one address the desktop app ever connects to: its anonymous install record."""

FEEDBACK_URL = "https://curvestudio.concreteinfo.online/api/v1/feedback"
"""Where Help → Send feedback… posts, when the user asks it to: the second address the
app knows. Nothing else ever leaves the machine unless the user asks for an update check."""

LATEST_RELEASE_URL = "https://api.github.com/repos/amitwh/ConcreteInfo_CurveStudio/releases/latest"
"""GitHub's latest-release endpoint: contacted only when the user chooses
Help → Check for updates… (:mod:`curvestudio_desktop.updates`). Nothing is downloaded or
installed; the result is a version comparison and an optional link to the release page."""

RELEASES_URL = "https://github.com/amitwh/ConcreteInfo_CurveStudio/releases"
"""The release page Help → Check for updates… opens when a newer version exists and the
GitHub answer carried no usable release page URL."""

NO_NETWORK_NOTE = "Offline-ready · no account"
"""What the status bar says: the app works fully offline and has no account. The only
network calls are the install record (:mod:`curvestudio_desktop.install_record`), the
feedback the user explicitly sends (:mod:`curvestudio_desktop.feedback`) and the release
check the user explicitly asks for (:mod:`curvestudio_desktop.updates`)."""
