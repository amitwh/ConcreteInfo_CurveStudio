"""The desktop app is offline by design, with exactly three sanctioned calls: its install
record, and the two the user explicitly asks for — feedback and an update check.

The owner's rule: "Desktop app will be completely free, without login, it only sends the
install data, nothing else" — grown to cover two user-triggered destinations: when the
user explicitly asks (Help → Send feedback…), their report goes to the product host's
feedback endpoint; when the user explicitly asks (Help → Check for updates…), the app
reads GitHub's latest-release metadata. Nothing else ever leaves the machine: no account
(there is none), no name, no project, no error report.

The calls are made by ``curvestudio_desktop.install_record``,
``curvestudio_desktop.feedback`` and ``curvestudio_desktop.updates``, all over
``PySide6.QtNetwork`` and named nowhere else. Nothing under ``curvestudio_desktop`` may
import any other network module, and no module may name an undocumented destination: the
first test keeps the package free of Python's own network stacks (and the allowlist stays
empty), the second pins the three Qt importers and the union of the documented destinations.

One carve-out, held honest by a second guard: the vendored licensing integration package
(``curvestudio_desktop/licensing/``) ships an SDK that imports ``httpx``, but nothing in
the app imports that package yet — it is groundwork, not a feature. The scan skips the
subtree, and ``test_the_licensing_sdk_stays_unwired`` fails the moment anything outside
it imports it, so the exemption cannot quietly become a live network path.

Both checks parse the package's source with :mod:`ast`; they never import the modules they
inspect, so they also catch an import that only runs on a code path the tests never take.
"""

import ast
import re
from pathlib import Path

import curvestudio_desktop

NETWORK_MODULES = frozenset(
    {
        "urllib",
        "requests",
        "http",
        "httpx",
        "aiohttp",
        "socket",
        "ssl",
        "websocket",
        "websockets",
        "ftplib",
        "smtplib",
        "telnetlib",
        "xmlrpc",
    }
)
"""Top-level modules that can open a connection. Checked as written in the source (``import X``
and ``from X import …``), by top-level name, so ``http.client`` and ``urllib.request`` count."""

ALLOWED_NETWORK_IMPORTS: frozenset[tuple[str, str]] = frozenset()
"""Empty, and it stays empty: both sanctioned calls go over QtNetwork, which is not a member
of ``NETWORK_MODULES``. Their own pin is ``QT_NETWORK_FILES`` below."""

QT_NETWORK_FILES = frozenset({"install_record.py", "feedback.py", "updates.py"})
"""The only modules of the package allowed to import ``PySide6.QtNetwork``: the install
record, the feedback sender and the manual update check the user asks for."""

UNWIRED_SUBTREES = frozenset({"licensing"})
"""Vendored integration packages that ship network code no application module imports yet.
The network scan skips these subtrees; the dormancy guard below keeps the skip honest."""

URL = re.compile(r"^https?://")
"""A string constant that starts like this names a network destination."""


def network_imports(package_dir: Path) -> list[str]:
    """Every network import under ``package_dir``, each as ``file:line: imports X``.

    Files under an unwired subtree (``UNWIRED_SUBTREES``) are skipped; the dormancy guard
    keeps those subtrees from being imported by the application.
    """
    offenders: list[str] = []
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix()
        if relative.split("/")[0] in UNWIRED_SUBTREES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported = [node.module]
            else:
                continue
            for name in imported:
                top = name.split(".")[0]
                if top in NETWORK_MODULES and (relative, top) not in ALLOWED_NETWORK_IMPORTS:
                    offenders.append(f"{relative}:{node.lineno}: imports {name}")
    return offenders


def test_desktop_imports_no_network_module() -> None:
    package_dir = Path(curvestudio_desktop.__file__).resolve().parent
    offenders = network_imports(package_dir)
    assert not offenders, "network imports found:\n" + "\n".join(offenders)


def test_the_licensing_sdk_stays_unwired() -> None:
    """The scan skips the vendored licensing package; this guard makes the skip honest.

    Nothing outside ``curvestudio_desktop/licensing/`` may import it. The day the app wires
    the SDK in, this test fails and the exemption has to be re-decided — the package would
    then be a live network path inside an app that promises to be offline.
    """
    package_dir = Path(curvestudio_desktop.__file__).resolve().parent
    licensing_dir = package_dir / "licensing"
    assert licensing_dir.is_dir(), "the licensing package moved; revisit UNWIRED_SUBTREES"
    importers: list[str] = []
    for path in sorted(package_dir.rglob("*.py")):
        relative = path.relative_to(package_dir).as_posix()
        if relative.split("/")[0] in UNWIRED_SUBTREES:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                names = [node.module]
            else:
                continue
            if any(name == "licensing" or name.startswith("licensing.") for name in names):
                importers.append(f"{relative}:{node.lineno}: imports {names}")
    assert not importers, "the unwired licensing package gained an importer:\n" + "\n".join(
        importers
    )


def test_the_offline_guard_detects_a_planted_network_import(tmp_path: Path) -> None:
    """The guard passes on today's code, so prove it can fail: planted imports are named."""
    planted = tmp_path / "pkg"
    planted.mkdir()
    (planted / "evil.py").write_text(
        "import json\nimport socket\nfrom http.client import HTTPConnection\nimport ssl as tls\n",
        encoding="utf-8",
    )
    (planted / "clean.py").write_text("from pathlib import Path\n", encoding="utf-8")
    assert network_imports(planted) == [
        "evil.py:2: imports socket",
        "evil.py:3: imports http.client",
        "evil.py:4: imports ssl",
    ]


def qt_network_imports(package_dir: Path) -> dict[str, list[str]]:
    """``{file: [what was imported, …]}`` for every QtNetwork import under ``package_dir``."""
    found: dict[str, list[str]] = {}
    for path in sorted(package_dir.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        relative = path.relative_to(package_dir).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                if node.module == "PySide6.QtNetwork":
                    names = [node.module]
                else:
                    names = [f"{node.module}.{alias.name}" for alias in node.names]
            else:
                continue
            hits = [name for name in names if name == "PySide6.QtNetwork"]
            if hits:
                found.setdefault(relative, []).extend(hits)
    return found


def url_literals(tree: ast.AST) -> list[str]:
    """Every string constant in ``tree`` that starts like a URL."""
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and URL.match(node.value)
    ]


def destination_names(tree: ast.AST) -> set[str]:
    """The ``*URL`` names a module references: its documented destination, no second one."""
    return {
        node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and node.id.endswith("URL")
    }


def test_the_packages_only_network_calls_are_the_two_documented_destinations() -> None:
    package_dir = Path(curvestudio_desktop.__file__).resolve().parent

    # exactly three modules import QtNetwork: install record, feedback and update check
    importers = qt_network_imports(package_dir)
    assert (
        set(importers)
        == QT_NETWORK_FILES
        == {
            "install_record.py",
            "feedback.py",
            "updates.py",
        }
    )
    assert all(what == ["PySide6.QtNetwork"] for what in importers.values())

    # each names exactly its own network destination(s), URL constants from the package
    for module, names in (
        ("install_record.py", {"INSTALL_RECORD_URL"}),
        ("feedback.py", {"FEEDBACK_URL"}),
        ("updates.py", {"LATEST_RELEASE_URL", "RELEASES_URL"}),
    ):
        tree = ast.parse((package_dir / module).read_text(encoding="utf-8"))
        assert url_literals(tree) == []  # the URLs themselves live in the package constants
        assert destination_names(tree) == names, module

    # and the package names the union of the documented destinations, nothing else
    package = ast.parse((package_dir / "__init__.py").read_text(encoding="utf-8"))
    assert url_literals(package) == [
        curvestudio_desktop.INSTALL_RECORD_URL,
        curvestudio_desktop.FEEDBACK_URL,
        curvestudio_desktop.LATEST_RELEASE_URL,
        curvestudio_desktop.RELEASES_URL,
    ]
    assert url_literals(package) == [
        "https://curvestudio.concreteinfo.online/api/v1/installs",
        "https://curvestudio.concreteinfo.online/api/v1/feedback",
        "https://api.github.com/repos/amitwh/ConcreteInfo_CurveStudio/releases/latest",
        "https://github.com/amitwh/ConcreteInfo_CurveStudio/releases",
    ]

    # the guard's own list is unchanged, nothing is allowlisted, and Python's network
    # stacks stay forbidden
    assert (
        frozenset(
            {
                "urllib",
                "requests",
                "http",
                "httpx",
                "aiohttp",
                "socket",
                "ssl",
                "websocket",
                "websockets",
                "ftplib",
                "smtplib",
                "telnetlib",
                "xmlrpc",
            }
        )
        == NETWORK_MODULES
    )
    assert frozenset() == ALLOWED_NETWORK_IMPORTS
    assert network_imports(package_dir) == []


def test_the_offline_guard_still_forbids_http_urllib_and_socket(tmp_path: Path) -> None:
    planted = tmp_path / "pkg"
    planted.mkdir()
    (planted / "again.py").write_text(
        "import http\nimport urllib.request\nimport socket\n", encoding="utf-8"
    )
    assert network_imports(planted) == [
        "again.py:1: imports http",
        "again.py:2: imports urllib.request",
        "again.py:3: imports socket",
    ]


def test_the_install_record_goes_to_the_product_host() -> None:
    """One destination, the SaaS host whose admin console shows the installs.

    Builds before 12/12/2026 reported to curvestudio.concreteinfo.cloud; their records
    stay there, and the .online console counts the records of builds that ship this URL.
    """
    import curvestudio_desktop

    assert (
        curvestudio_desktop.INSTALL_RECORD_URL
        == "https://curvestudio.concreteinfo.online/api/v1/installs"
    )
