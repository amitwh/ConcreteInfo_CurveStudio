"""Application wiring: QApplication factory, theme, crash guard, crash log and the selftest.

``run_app`` is the real entry point; ``run_selftest`` is the headless smoke used
by CI and packaging (D4): it builds the whole main window offscreen, loads the
bundled example, runs one fit and one Auto-fit (through the spawn process pool,
which a frozen build only survives with ``freeze_support()``) via the workflow
layer and reports PASS/FAIL on stdout. It never shows a window and exits 0 only
when everything worked.
"""

import io
import os
import platform
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, redirect_stderr, redirect_stdout, suppress
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QSettings, QStandardPaths, qVersion
from PySide6.QtWidgets import QApplication

from curvestudio_desktop import APP_NAME, ORG_NAME, __version__

if TYPE_CHECKING:
    from curvestudio.data import XY
    from curvestudio_desktop.views.main_window import MainWindow
    from curvestudio_desktop.windows import WindowRegistry

Shower = Callable[[str], None]

MINIMUM_SELFTEST_MODELS = 190
"""Fewer models than this in the frozen catalogue means plugin discovery broke, not that
the library shrank: the shipped catalogue holds about two hundred."""

SELFTEST_TIMEOUT_SECONDS = 60.0
"""Bound on the selftest's Auto-fit wait: a tiny run finishes in seconds, so a hang
(a run that never started, or never delivered) fails fast with a clear reason."""

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
"""A fixed offset is India Standard Time exactly: the country has no daylight saving."""

CRASH_LOG_NAME = "crash.log"
CRASH_LOG_ROTATED_NAME = "crash.log.1"
CRASH_LOG_MAX_BYTES = 1_000_000
"""The crash log rotates once it reaches this size: the old file becomes ``crash.log.1``."""

_crash_log_lock = threading.Lock()
"""One writer at a time: a worker thread's crash and a main-thread crash must not interleave."""


def app_data_dir() -> Path:
    """Where the app keeps its own files on this computer: Qt's per-user app-data folder.

    Created on demand. It depends on the application and organisation names, which
    :func:`create_application` sets. Nothing in it is ever sent anywhere.
    """
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    directory = Path(location)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def crash_log_header(now: datetime | None = None) -> str:
    """The one line above each entry: the time in IST, and the versions the app ran under."""
    moment = datetime.now(IST) if now is None else now.astimezone(IST)
    return (
        f"{moment:%Y-%m-%d %H:%M:%S} IST · CurveStudio {__version__}"
        f" · Python {platform.python_version()} · Qt {qVersion()}"
    )


def append_crash_log(details: str, *, directory: Path | None = None) -> Exception | None:
    """Append one crash to ``crash.log``; return what stopped the write, or ``None``.

    An entry is a header line followed by the traceback and a blank line. A file that has
    reached :data:`CRASH_LOG_MAX_BYTES` is rotated first: it becomes ``crash.log.1``,
    replacing any previous one. The log and its rotation are readable by the user only
    (mode 0600 on POSIX). Never raises: a full disk must not stand between a crash and
    its dialog, so the error is handed back to the caller to mention on stderr.
    """
    try:
        target = app_data_dir() if directory is None else directory
        target.mkdir(parents=True, exist_ok=True)
        path = target / CRASH_LOG_NAME
        with _crash_log_lock:
            if path.exists() and path.stat().st_size >= CRASH_LOG_MAX_BYTES:
                rotated = target / CRASH_LOG_ROTATED_NAME
                path.replace(rotated)
                with suppress(OSError):
                    os.chmod(rotated, 0o600)
            descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                with suppress(OSError):
                    os.chmod(path, 0o600)  # tighten a file created by an earlier version
                with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
                    descriptor = -1  # ownership passed to the file object
                    handle.write(f"{crash_log_header()}\n{details.rstrip()}\n\n")
            finally:
                if descriptor != -1:
                    os.close(descriptor)
    except Exception as failure:
        return failure
    return None


@contextmanager
def selftest_settings() -> Iterator[QSettings]:
    """Throwaway INI settings, so the selftest never touches the user's configuration.

    A stored preference (a manual mode, say) must not steer what the smoke test
    exercises: the selftest forces Auto-fit mode and its own run options on top of
    this clean slate, and nothing it writes survives it.
    """
    with tempfile.TemporaryDirectory(prefix="curvestudio-selftest-") as directory:
        yield QSettings(str(Path(directory) / "settings.ini"), QSettings.Format.IniFormat)


def create_application(argv: list[str] | None = None) -> QApplication:
    """The one QApplication, with identity, DPI policy and the Fusion base style."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(argv if argv is not None else sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(ORG_NAME)
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("curvestudio-desktop")
    # Fusion first: icons render against the final style/palette
    app.setStyle("Fusion")
    from curvestudio_desktop.theme import ensure_fonts_loaded
    from curvestudio_desktop.views.icons import app_icon

    ensure_fonts_loaded()
    app.setWindowIcon(app_icon())
    return app


def install_crash_guard(shower: Shower | None = None) -> None:
    """Route unhandled exceptions — from any thread — to a dialog, a local log and stderr.

    Main-thread exceptions (``sys.excepthook``) show the dialog immediately: we are
    already on the GUI thread. Exceptions raised inside ``threading.Thread`` workers
    (``threading.excepthook``) are marshalled to the GUI thread through a queued
    signal first — opening a Qt dialog off the GUI thread is undefined behaviour —
    and are always printed to stderr so logs keep them. While a dialog is up, a
    second crash goes to stderr only (no re-entrant dialogs). Every crash, the nested
    ones included, is also appended to ``crash.log`` in :func:`app_data_dir`, on this
    computer only; the dialog's "Open log folder" button leads there. Whether the
    process exits afterwards depends on where the exception escaped: a top-level one
    still terminates the interpreter through the default hook, while one caught inside
    the Qt event loop leaves the application running.
    """
    from PySide6.QtCore import QObject, QThread, Signal

    app = QApplication.instance()

    class _GuiRelay(QObject):
        """Lives on the GUI thread; worker threads emit into it (queued delivery)."""

        show_requested = Signal(str)

        def deliver(self, details: str) -> None:
            _display(details)

    relay: _GuiRelay | None = None
    if app is not None:
        relay = _GuiRelay()
        # connecting to a slot of `relay` itself makes cross-thread emissions
        # queued: `deliver` always runs on relay's thread (the GUI thread)
        relay.show_requested.connect(relay.deliver)

    showing: list[bool] = [False]

    def _log(details: str) -> None:
        failure = append_crash_log(details)
        if failure is not None:  # said on stderr, never raised: the dialog comes first
            print(f"the crash log could not be written: {failure}", file=sys.stderr, flush=True)

    def _display(details: str) -> None:
        if showing[0]:  # a crash while showing the crash dialog: stderr, not recursion
            print(details, file=sys.stderr, flush=True)
            return
        showing[0] = True
        try:
            from curvestudio_desktop.views.dialogs import show_crash_dialog

            (shower or show_crash_dialog)(details)
        except Exception:
            print(details, file=sys.stderr, flush=True)
        finally:
            showing[0] = False

    def _hook(
        exc_type: type[BaseException],
        exc: BaseException,
        tb: TracebackType | None,
    ) -> None:
        from curvestudio_desktop.views.dialogs import format_exception

        details = format_exception(exc_type, exc, tb)
        _log(details)
        _display(details)
        sys.__excepthook__(exc_type, exc, tb)

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        from curvestudio_desktop.views.dialogs import format_exception

        if args.exc_value is None:  # a manual call with no exception object
            print(f"exception in thread {args.thread}: {args.exc_type!r}", file=sys.stderr)
            return
        details = format_exception(args.exc_type, args.exc_value, args.exc_traceback)
        _log(details)
        if relay is None or app is None or QThread.currentThread() is app.thread():
            _display(details)  # no event loop to relay through (or already GUI)
            return
        print(details, file=sys.stderr, flush=True)
        relay.show_requested.emit(details)

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


def build_main_window(
    settings: QSettings | None = None,
    *,
    registry: WindowRegistry | None = None,
    persist_layout: bool = True,
) -> MainWindow:
    """The main window wired to real (dialog-backed) providers.

    ``settings`` overrides where window/controller preferences live — the selftest
    injects its throwaway INI so it neither reads nor writes the user's config.
    """
    from curvestudio_desktop.controllers.project import ProjectController
    from curvestudio_desktop.theme import apply_theme, font_scale_preference, theme_preference
    from curvestudio_desktop.views.dialogs import (
        DialogConfirmationProvider,
        DialogPathProvider,
        MessageBoxMessenger,
    )
    from curvestudio_desktop.views.main_window import MainWindow

    store = settings if settings is not None else QSettings()
    app = QApplication.instance()
    if app is not None:  # the remembered look applies before any icon is built
        apply_theme(
            cast("QApplication", app),
            preference=theme_preference(store),
            font_scale=font_scale_preference(store),
        )
    controller = ProjectController(
        confirmation=DialogConfirmationProvider(),
        paths=DialogPathProvider(),
        messenger=MessageBoxMessenger(),
        settings=store,
    )
    # the window shares the controller's settings: a split (injected controller
    # settings, default window settings) would read two different stores
    return MainWindow(controller, settings=store, registry=registry, persist_layout=persist_layout)


def run_app(argv: list[str] | None = None, *, project: Path | None = None) -> int:
    """Start the application: theme, crash guard, main window, event loop.

    ``project`` is an optional ``.cstudio`` path from the command line or a desktop
    file association; the first window opens it, and a load failure is reported through
    the window's normal error dialog rather than ending start-up.
    """
    from curvestudio_desktop import startup_timing
    from curvestudio_desktop.theme import apply_theme
    from curvestudio_desktop.windows import WindowRegistry

    app = create_application(argv)
    startup_timing.mark("qapp")
    apply_theme(app)
    install_crash_guard()
    store = QSettings()
    # One window per project: File → New/Open project opens another window instead of
    # replacing the project on screen. Only the first window owns the stored layout.
    registry = WindowRegistry(
        lambda window_registry, persist: build_main_window(
            store, registry=window_registry, persist_layout=persist
        ),
        parent=app,
        settings=store,
    )
    registry.spawn(Path(project) if project is not None else None)
    # The window is up: load the model library behind it (it refreshes the window when
    # it lands) and warm one Auto-fit worker, so an early run pays less of its start-up.
    # Deferred one turn of the event loop: the window's first paint must not compete with
    # the loader for the interpreter.
    from PySide6.QtCore import QTimer

    QTimer.singleShot(0, _start_background_loading)
    app.aboutToQuit.connect(_release_autofit_pool)
    return int(app.exec())


def _release_autofit_pool() -> None:
    """Terminate the Auto-fit workers at quit, so a run in flight cannot hold the window open.

    The interpreter-exit path still calls the graceful shutdown; this is the quit path, where
    a cancelled run's candidates are already abandoned.
    """
    try:
        from curvestudio.discovery import discard_shared_pools
    except Exception:  # the stack was never imported: there are no workers
        return
    discard_shared_pools()


def _start_background_loading() -> None:
    """Start the library load and the pool warm-up once the first frame is on screen."""
    from curvestudio_desktop import model_library

    model_library.begin_loading()
    threading.Thread(target=_warm_pools, name="curvestudio-pool-prewarm", daemon=True).start()


def prewarm_workers(platform: str, cores: int) -> int:
    """How many Auto-fit workers the app starts at launch; zero means none.

    One worker off Windows: it saves most of the first run's pool start-up for about one
    worker's import. None on Windows, where every worker re-executes the frozen binary,
    loses a process to Windows Defender's first scan, and loads the whole fitting stack
    again — three of those at launch are what makes the app feel busy on a laptop. The
    first Auto-fit starts the pool instead, behind its progress panel.
    """
    if platform.startswith("win"):
        return 0
    return 1 if cores >= 2 else 0


def _warm_pools() -> None:
    """The background half of start-up: pre-start the Auto-fit pool's worker(s).

    It waits for the model library first: both import the same stack, and letting them
    race doubles the disk and CPU cost of each (measured — the library load alone went
    from ~1.5 s to ~4 s with eleven workers spawning beside it).
    """
    import os

    from curvestudio_desktop import model_library, startup_timing
    from curvestudio_desktop.controllers.analysis import desktop_workers

    model_library.wait_until_ready()
    # Give the GUI thread a brief settle window to paint the populated model picker
    # before importing curvestudio.discovery (NumPy/SciPy/SymPy) for pool prewarm.
    time.sleep(0.5)
    count = prewarm_workers(sys.platform, os.process_cpu_count() or 1)
    if count:
        try:
            model_library.prewarm_autofit_pool(count=count, workers=desktop_workers())
        except Exception as exc:  # an optimisation must never raise a crash dialog
            print(f"the Auto-fit pool could not be prewarmed: {exc}", file=sys.stderr, flush=True)
    startup_timing.mark("pool_warm")


def _selftest_autofit(xy: XY) -> tuple[bool, str]:
    """One tiny Auto-fit through the spawn process pool.

    Two workers force the multiprocessing pool even for this small run. In a
    frozen (PyInstaller) build every worker re-executes the program, so this
    returning proves ``freeze_support()`` runs before the app. The exponential
    family only yields candidates when the model-library entry points were
    found, so a plain ``importlib.metadata`` scan also gets proven here.

    Returns ``(ok, summary)``; the summary is printed in the SELFTEST OK line.
    """
    from curvestudio.workflow import AutoFitConfig, run_autofit

    result = run_autofit(
        xy,
        AutoFitConfig(
            families=("exponential",),
            n_starts=2,
            time_limit=10.0,
            cv_folds=None,
            workers=2,  # the pool, not an in-process run
            curve_top_n=0,
            staged_starts=False,
        ),
    )
    if result.cancelled:
        return False, "the Auto-fit run was cancelled"
    catalogue = [o for o in result.outcomes if not o.candidate_id.startswith("poly")]
    if not catalogue:
        return False, "Auto-fit saw no registered models (the entry points did not load)"
    if not result.ranked:
        return False, "no Auto-fit candidate converged"
    best = result.ranked[0]
    return True, f"autofit ({len(result.outcomes)} candidates, 2-worker pool, best {best.model_id})"


def _selftest_exports(bundle: object, xy: object) -> tuple[bool, str]:
    """Write every report format through the frozen bundle's own writers.

    The installers promise the reports the help documents — the fit's PDF, XLSX, JSON
    and CSV (its three tables) and one statistics result as the standard PDF report —
    so the smoke test produces each one here and checks the bytes, not merely the
    existence: a font or a template that never landed in the bundle fails the build
    instead of surfacing at a user's desk.

    Returns ``(ok, summary)``; the summary is printed in the SELFTEST OK line.
    """
    import numpy as np

    from curvestudio.data import Column
    from curvestudio.tools.stats.descriptives import DescriptivesRequest
    from curvestudio.tools.stats.registry import run_tool
    from curvestudio_desktop.controllers.exports import export_fit, export_stats

    with tempfile.TemporaryDirectory(prefix="curvestudio-exports-") as directory:
        out = Path(directory)
        export_fit(out / "fit.json", bundle)
        export_fit(out / "fit.xlsx", bundle)
        export_fit(out / "fit.pdf", bundle)
        export_fit(out / "fit.csv", bundle)
        column = Column(
            name=xy.y_name,
            values=np.asarray(xy.y, dtype=np.float64),
            rows=np.arange(xy.y.size),
        )
        tool_result = run_tool("descriptives", DescriptivesRequest(values=column))
        export_stats(out / "stats.pdf", tool_result, dataset_name="selftest")
        wrote = {
            name: (out / name).read_bytes()
            for name in (
                "fit.json",
                "fit.xlsx",
                "fit.pdf",
                "fit.csv",
                "fit_statistics.csv",
                "fit_observations.csv",
                "stats.pdf",
            )
        }
        if any(size == 0 for size in (len(data) for data in wrote.values())):
            return False, "exports (a report wrote no bytes)"
        if not wrote["fit.pdf"].startswith(b"%PDF-") or not wrote["stats.pdf"].startswith(b"%PDF-"):
            return False, "exports (a PDF report is not a PDF)"
        if not wrote["fit.xlsx"].startswith(b"PK"):
            return False, "exports (the workbook is not an XLSX container)"
    return True, "exports (fit pdf, xlsx, csv + stats pdf wrote and verified)"


def run_selftest(argv: list[str] | None = None) -> int:
    """Run the smoke test, optionally logging to ``CURVESTUDIO_SELFTEST_OUT``.

    A windowed Windows build has no console, so the packaging driver asks for the log in
    a file; with a console (Linux/macOS, CI) the same text still reaches stdout.
    """
    out_path = os.environ.get("CURVESTUDIO_SELFTEST_OUT")
    if out_path is None:
        return _run_selftest(argv)
    sink = io.StringIO()
    with redirect_stdout(sink), redirect_stderr(sink):
        code = _run_selftest(argv)
    text = sink.getvalue()
    Path(out_path).write_text(text, encoding="utf-8")
    sys.stdout.write(text)  # a silent no-op when the frozen app has no console
    return code


def _run_selftest(argv: list[str] | None = None) -> int:
    """Headless smoke test: window + bundled example + one fit + one Auto-fit + the reports.

    Exit 0 is pass. Used by CI and the packaging build. Prints each step so a failure
    says where. Runs against throwaway settings with Auto-fit forced on: the user's
    real preferences must never steer (or break) the smoke test.
    """
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")  # selftest is headless by design
    from importlib import resources

    from curvestudio_desktop import model_library

    model_library.load_now()  # the smoke test asserts on a fully populated window
    # The catalogue's plugins are found by scanning package directories (pkgutil). In a
    # frozen build that scan depends on PyInstaller's runtime hooks; if it silently came
    # back nearly empty the app would ship a handful of models and the smoke test would
    # not notice. The shipped catalogue holds ~200, so a floor well below it catches the
    # regression while tolerating a few models being added or retired.
    from curvestudio.workflow import list_models as list_catalogue

    catalogue_size = len(list_catalogue(render_latex=False))
    if catalogue_size < MINIMUM_SELFTEST_MODELS:
        print(
            f"SELFTEST FAIL: the catalogue holds {catalogue_size} models, "
            f"fewer than the {MINIMUM_SELFTEST_MODELS} this build must ship",
            file=sys.stderr,
        )
        return 1
    print(f"SELFTEST catalogue: {catalogue_size} models")

    from curvestudio.discovery import AutoFitConfig
    from curvestudio.workflow import FitSpec, fit_dataset
    from curvestudio.workflow.spec import PolynomialRef
    from curvestudio_desktop.controllers.analysis import MODE_AUTOFIT
    from curvestudio_desktop.views.ranking_table import format_precise

    app = create_application(argv if argv is not None else [sys.argv[0]])
    from curvestudio_desktop.theme import apply_theme

    apply_theme(app)
    with selftest_settings() as settings:
        window = build_main_window(settings)
        if window.analysis.mode != MODE_AUTOFIT:
            # a stored mode must not steer the smoke test: Auto-fit is what it checks
            window.analysis.set_mode(MODE_AUTOFIT)
        # the selftest's Auto-fit uses a tiny configuration: the point is that the whole
        # Auto-fit-first path works headless, not that it exercises the full catalogue
        window.analysis_panel.autofit_view.set_config(
            AutoFitConfig(
                families=("polynomial",), workers=1, n_starts=2, cv_folds=None, time_limit=10.0
            )
        )

        example = resources.files("curvestudio_desktop") / "resources" / "example.csv"
        with resources.as_file(example) as path:
            if not window.import_file(path):
                print("SELFTEST FAIL: importing the bundled example was refused", file=sys.stderr)
                return 1
        # the other two bundled examples: they must parse everywhere the app ships
        # (packaging/build.py pins their presence in the frozen bundle)
        from curvestudio.data import DataError, read_dataset

        for extra in ("example-decay.csv", "example-kinetics.csv"):
            extra_file = resources.files("curvestudio_desktop") / "resources" / extra
            with resources.as_file(extra_file) as path:
                try:
                    read_dataset(path)
                except DataError as exc:
                    print(f"SELFTEST FAIL: {extra} did not parse ({exc})", file=sys.stderr)
                    return 1
        model = window.table_view.model()
        if model is None or model.rowCount() < 10:
            print("SELFTEST FAIL: the data table did not populate", file=sys.stderr)
            return 1
        x_plot, _ = window.plot_view.scatter_data()
        if x_plot is None or len(x_plot) != model.rowCount():
            print("SELFTEST FAIL: the plot did not populate", file=sys.stderr)
            return 1

        xy = window.selection.xy()
        if xy is None:
            print("SELFTEST FAIL: no fit input for the example", file=sys.stderr)
            return 1
        bundle = fit_dataset(xy, FitSpec(model=PolynomialRef(degree=2)))
        if str(bundle.result.status) != "converged":
            print(f"SELFTEST FAIL: fit did not converge ({bundle.result.status})", file=sys.stderr)
            return 1
        pool_ok, pool_summary = _selftest_autofit(xy)
        if not pool_ok:
            print(f"SELFTEST FAIL: {pool_summary}", file=sys.stderr)
            return 1
        exports_ok, exports_summary = _selftest_exports(bundle, xy)
        if not exports_ok:
            print(f"SELFTEST FAIL: {exports_summary}", file=sys.stderr)
            return 1
        summary_r2 = bundle.summary.result_summary.get("r2") if bundle.summary else None
        r2 = format_precise(summary_r2) if isinstance(summary_r2, float) else "n/a"

        # Auto-fit starts by itself on import (the product rule); wait for its result
        # without an exec() loop: pump the event loop until it lands in the project
        dataset_id = window.selection.active_id
        deadline = time.monotonic() + SELFTEST_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            app.processEvents()
            if dataset_id is not None and window.analysis.stored_autofit(dataset_id) is not None:
                break
            time.sleep(0.02)
        result = None if dataset_id is None else window.analysis.stored_autofit(dataset_id)
        if result is None:
            print(
                "SELFTEST FAIL: the auto-started Auto-fit produced no result within "
                f"{SELFTEST_TIMEOUT_SECONDS:.0f} s (mode={window.analysis.mode}, "
                f"run in progress={window.analysis.is_autofit_running()})",
                file=sys.stderr,
            )
            return 1
        top = result.ranked[0] if result.ranked else None
        top_text = (
            f", autofit ({len(result.ranked)} fitted, top: {top.model_id} "
            f"R² {format_precise(top.metrics.r2)})"
            if top is not None and top.metrics.r2 is not None
            else f", autofit ({len(result.ranked)} fitted)"
        )
        print(
            f"SELFTEST OK window, table ({model.rowCount()} rows), plot "
            f"({len(x_plot)} points), fit ({bundle.result.status}, R² {r2}){top_text}, "
            f"{pool_summary}, {exports_summary}"
        )
        return 0
