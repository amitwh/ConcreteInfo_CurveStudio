"""Opening a project from the command line or the OS file association."""

from pathlib import Path

from curvestudio_desktop.__main__ import main

REPO = Path(__file__).resolve().parents[2]
DESKTOP_ENTRY = REPO / "apps" / "desktop" / "packaging" / "linux" / "curvestudio-desktop.desktop"
WINDOWS_ISS = REPO / "apps" / "desktop" / "packaging" / "windows" / "curvestudio.iss"


def test_cli_positional_project_path_is_passed_to_run_app(monkeypatch, tmp_path, capsys) -> None:
    import curvestudio_desktop.app as app_module

    calls: list[object] = []

    def fake_run_app(argv: list[str] | None = None, *, project: Path | None = None) -> int:
        calls.append(project)
        return 0

    monkeypatch.setattr(app_module, "run_app", fake_run_app)
    project = tmp_path / "bridge.cstudio"
    assert main([str(project)]) == 0
    assert calls == [project]

    assert main([]) == 0
    assert calls == [project, None]


def test_run_app_spawns_the_first_window_with_the_cli_project(qapp, monkeypatch, tmp_path) -> None:
    import curvestudio_desktop.app as app_module
    import curvestudio_desktop.theme as theme_module
    import curvestudio_desktop.windows as windows_module

    spawns: list[Path | None] = []

    class FakeRegistry:
        def __init__(self, factory, parent=None, *, settings=None) -> None:
            self.factory = factory

        def spawn(self, path: Path | None = None) -> None:
            spawns.append(path)

    class FakeSignal:
        def connect(self, _slot) -> None:
            return None

    class FakeApp:
        def __init__(self) -> None:
            self.aboutToQuit = FakeSignal()

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(app_module, "create_application", lambda argv=None: FakeApp())
    monkeypatch.setattr(app_module, "install_crash_guard", lambda *_a, **_k: None)
    monkeypatch.setattr(app_module, "_start_background_loading", lambda: None)
    monkeypatch.setattr(app_module, "QSettings", lambda *_a, **_k: object())
    monkeypatch.setattr(theme_module, "apply_theme", lambda *_a, **_k: "light")
    monkeypatch.setattr(windows_module, "WindowRegistry", FakeRegistry)

    project = tmp_path / "arch.cstudio"
    assert app_module.run_app(project=project) == 0
    assert spawns == [project]


def test_opening_a_missing_project_path_reports_an_error(
    make_window, qtbot, messenger, tmp_path: Path
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    window.open_project_path(tmp_path / "missing.cstudio")
    qtbot.waitUntil(lambda: bool(messenger.errors), timeout=5000)
    assert any(title == "Cannot open project" for title, _message in messenger.errors)


def test_packaging_registers_the_cstudio_file_type() -> None:
    desktop = DESKTOP_ENTRY.read_text(encoding="utf-8")
    assert "Exec=curvestudio-desktop %f" in desktop
    assert "MimeType=application/x-curvestudio-project;" in desktop
    iss = WINDOWS_ISS.read_text(encoding="utf-8")
    assert ".cstudio" in iss
    assert "CurveStudio.Project" in iss or "ConcreteInfoCurveStudio.Project" in iss
    assert '""%1""' in iss
