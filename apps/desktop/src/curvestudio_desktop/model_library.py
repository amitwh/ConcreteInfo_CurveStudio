"""The model library: loaded once, in the background, after the window is up.

The window is built without the fitting stack (NumPy, SciPy, SymPy, pandas, the model
catalogue — the imports that held the first paint back for seconds), so it appears as soon
as Qt can draw it. Everything the stack provides arrives here instead: one load per
process, started when the first window is shown, publishing readiness through callbacks.
Qt owners marshal the callback to the GUI thread themselves (a queued signal); callbacks
registered after the load ran are called inline, on the caller's thread.

A command that needs the library before it is ready either waits (an import the loader is
already running blocks on the same module locks and finishes with them) or asks
:func:`is_ready` and says "still loading" — nothing crashes, nothing silently no-ops. The
load also warms the catalogues the pickers are built from and pre-starts the Auto-fit pool
(:func:`prewarm_autofit_pool`), so early fits pay none of the workers' start-up.
"""

import threading
from collections.abc import Callable

__all__ = [
    "failure",
    "is_ready",
    "load_now",
    "prewarm_autofit_pool",
    "when_ready",
]

LOADING_MESSAGE = "Loading the model library…"
"""What a window shows while the load runs (cleared when it lands)."""

READY = "the model library is ready"
"""The status message that replaces :data:`LOADING_MESSAGE` (also a test probe)."""

_MODULES = (
    "curvestudio.workflow.catalog",
    "curvestudio.discovery",
    "curvestudio.project",
    "curvestudio_desktop.controllers.analysis_jobs",
    "curvestudio_desktop.controllers.analysis_store",
)
"""What the window's deferred paths share: the fitting stack and the model catalogue. The
statistics catalogue loads when the Statistics page is first opened — importing its 22
tool modules at launch buys nothing a person sees; the export writers stay on first use
too, exactly as before (they pull Matplotlib and the reporting layer)."""

_lock = threading.Lock()
_loaded = False
_failure: BaseException | None = None
"""Why the load did not finish, when it did not; ``None`` after a successful one."""
_thread: threading.Thread | None = None
_callbacks: list[Callable[[], None]] = []
_done = threading.Event()
"""Set the moment the load attempt finishes (success or not): :func:`wait_until_ready`
blocks on it, so a failed load can never leave a window saying "loading" forever."""


def _load() -> None:
    """Import the stack and warm the model catalogue; idempotent.

    A failure is recorded (and reported by the window) instead of escaping the loader
    thread: the attempt still completes, so every waiter wakes and the prewarm thread is
    never left blocked behind a dead load. ``load_now`` re-raises the failure for callers
    that must fail loudly (tests and the selftest).
    """
    global _loaded, _failure
    if _loaded or _failure is not None:
        return
    from importlib import import_module

    try:
        catalogue = import_module("curvestudio.workflow.catalog")
        for name in _MODULES:
            import_module(name)
        # builds here, or serves the per-user disk cache; on a hit the model plugins stay
        # unloaded until a fitted model is first asked for. The desktop never shows a
        # model's LaTeX, so its catalogue skips the per-model SymPy compile (the plain
        # cache record).
        catalogue.list_models(render_latex=False)
    except Exception as exc:  # reported to the window; never lost, never fatal
        _failure = exc
    with _lock:
        if _failure is None:
            _loaded = True
        callbacks, _callbacks[:] = list(_callbacks), []
    _done.set()
    for callback in callbacks:
        callback()


def failure() -> BaseException | None:
    """Why the library could not be loaded, or ``None`` (still loading or loaded)."""
    return _failure


def is_ready() -> bool:
    """Whether the library is loaded (a window built now needs no loading state)."""
    return _loaded


def when_ready(callback: Callable[[], None]) -> None:
    """Run ``callback`` once the load attempt has finished — inline when it already has.

    A failed load still runs it: the window then shows why instead of waiting forever.
    Before that it runs on the loader's thread at the moment the attempt ends: Qt owners
    marshal to the GUI thread (a queued signal), as the main window does.
    """
    with _lock:
        if not _done.is_set():
            _callbacks.append(callback)
            return
    callback()


def load_now() -> None:
    """Load synchronously. Tests (the stack is imported around them anyway) and any caller
    that must have the library before it proceeds; raises the load's failure, if any."""
    _load()
    if _failure is not None:
        raise _failure


def wait_until_ready(timeout_s: float | None = None) -> bool:
    """Block until the load attempt finishes, starting one when none was started.

    Returns ``False`` only on a timeout; a caller that never armed
    :func:`begin_loading` still gets a loaded library, just synchronously. A failed load
    wakes the waiter too (ask :func:`failure` why); it is never raised into the caller,
    which is a background thread that must not raise a crash dialog at launch.
    """
    if not _thread_started() and not _done.is_set():
        _load()
    return _done.wait(timeout_s)


def _thread_started() -> bool:
    return _thread is not None and _thread.is_alive()


def prewarm_autofit_pool(count: int = 1, *, workers: int | None = None) -> None:
    """Start the shared Auto-fit pool's first workers now, so early runs pay no start-up.

    The same pool :func:`curvestudio_desktop.controllers.analysis_jobs.run_autofit` uses,
    at the width its configuration resolves to: ``workers`` must be that width (the app
    passes :func:`~curvestudio_desktop.controllers.analysis.desktop_workers`), because
    :func:`get_shared_pool` keys its pools by worker count — warming a differently sized
    pool would warm one no run ever uses. ``count`` workers come up now (one by default: a
    warm worker holds about 200 MB and pays the plugin import, so warming more than one at
    launch is a cost, not a saving, on a machine that may never run a fit); a wider run
    starts the rest as it fans out. Runs on the caller's thread; the app calls it from its
    own background thread, after the library has loaded, off the GUI thread.
    """
    from curvestudio.discovery import get_shared_pool

    get_shared_pool(workers).prewarm(count=max(1, count))


def begin_loading() -> bool:
    """Start the one background load; True when the library is ready already.

    The app calls this when the first window is shown. A second call does nothing (the
    first load owns the thread); ready callbacks registered meanwhile still run.
    """
    global _thread
    with _lock:
        if _loaded or _failure is not None:
            return True
        if _thread is not None and _thread.is_alive():
            return False
        _thread = threading.Thread(target=_load, name="curvestudio-model-library", daemon=True)
        _thread.start()
        return False
