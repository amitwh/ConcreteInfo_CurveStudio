"""Console entry: ``curvestudio-desktop`` and ``python -m curvestudio_desktop``."""

import argparse
import sys
from multiprocessing import freeze_support
from pathlib import Path

from curvestudio_desktop import __version__


def main(argv: list[str] | None = None) -> int:
    # First call, before anything else runs. The Auto-fit engine drives a spawn
    # process pool, and a frozen (PyInstaller) build re-executes this program
    # for every worker: freeze_support() intercepts that re-execution and runs
    # the worker loop instead of the app — without it the pool would fork-bomb.
    # Unfrozen it is a no-op.
    freeze_support()
    parser = argparse.ArgumentParser(
        prog="curvestudio-desktop", description="ConcreteInfo CurveStudio desktop app"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="headless smoke test: build the window, load the bundled example, "
        "run one fit and one Auto-fit through the process pool",
    )
    parser.add_argument(
        "--startup-timing",
        action="store_true",
        help="print one line per start-up phase (seconds from process start), then run",
    )
    parser.add_argument(
        "project",
        nargs="?",
        type=Path,
        help="optional .cstudio project file to open in the first window",
    )
    args = parser.parse_args(argv)
    if args.startup_timing:
        from curvestudio_desktop import startup_timing

        startup_timing.enable()
        startup_timing.mark("t0")
    from curvestudio_desktop.app import run_app, run_selftest

    if args.startup_timing:
        from curvestudio_desktop import startup_timing

        startup_timing.mark("app_module")
    if args.selftest:
        return run_selftest()
    return run_app(project=args.project)


if __name__ == "__main__":
    sys.exit(main())
