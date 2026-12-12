"""Start-up policy: how many Auto-fit workers the desktop starts, and when.

Two measured costs drove these rules. Every worker re-executes the frozen Windows binary
and loads the whole fitting stack (about 200 MB resident); warming three at launch made the
app feel busy for the first half-minute on a laptop. And the engine's default of one worker
per core but one turns a 16-core laptop into fifteen worker processes and three gigabytes
for one Auto-fit. The policy keeps the window responsive; the first run still starts its
pool behind the progress panel.
"""

from curvestudio_desktop.app import prewarm_workers
from curvestudio_desktop.controllers.analysis import MAX_AUTOFIT_WORKERS, desktop_workers
from curvestudio_desktop.model_library import prewarm_autofit_pool


def test_windows_starts_no_worker_at_launch() -> None:
    # A spawned worker on Windows pays the bootloader, Defender's scan and the plugin
    # import again; the first Auto-fit starts the pool instead.
    assert prewarm_workers("win32", 16) == 0


def test_other_platforms_warm_one_worker_at_launch() -> None:
    assert prewarm_workers("linux", 8) == 1
    assert prewarm_workers("darwin", 4) == 1


def test_a_single_core_machine_warms_nothing() -> None:
    assert prewarm_workers("linux", 1) == 0


def test_the_auto_fit_pool_is_capped_on_wide_machines() -> None:
    assert desktop_workers(16) == MAX_AUTOFIT_WORKERS == 4
    assert desktop_workers(8) == 4


def test_the_auto_fit_pool_follows_a_small_machine() -> None:
    assert desktop_workers(4) == 3
    assert desktop_workers(2) == 1
    assert desktop_workers(1) == 1


def test_the_prewarmed_pool_is_the_one_runs_use(monkeypatch) -> None:
    # get_shared_pool keys its pools by width: warming a different width would warm a pool
    # no Auto-fit ever runs in.
    calls: list[object] = []

    class _Pool:
        def prewarm(self, *, count: int) -> None:
            calls.append(count)

    def fake_get_shared_pool(workers: int | None = None) -> _Pool:
        calls.append(workers)
        return _Pool()

    monkeypatch.setattr("curvestudio.discovery.get_shared_pool", fake_get_shared_pool)
    prewarm_autofit_pool(count=1, workers=4)
    assert calls == [4, 1]
