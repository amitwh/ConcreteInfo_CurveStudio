"""``--startup-timing``: one line per start-up phase, seconds from process start.

Enabled by the console entry point before anything else is imported; every phase the app
passes prints ``<name> <seconds>`` on stdout, flushed, and the app then runs normally.
With the flag absent every call is a no-op — behaviour is byte for byte the ordinary run's.
The names may grow; one phase per line is the contract the measurement scripts parse.

A Windows build is a GUI app (``console=False``), so its stdout is ``None`` and the lines
would vanish — the one platform the timings are for. Set ``CURVESTUDIO_STARTUP_TIMING_OUT``
and each line is appended to that file as well, as ``CURVESTUDIO_SELFTEST_OUT`` does for
the smoke test.
"""

import os
import sys
import time

__all__ = ["enable", "mark"]

_OUT_ENV = "CURVESTUDIO_STARTUP_TIMING_OUT"

_enabled = False
_t0 = time.perf_counter()
"""The earliest moment this module was imported — the entry point imports it first, so
this is process start to within the interpreter's own start-up."""


def enable() -> None:
    """Turn the phase lines on (once, before the app is imported)."""
    global _enabled
    _enabled = True


def mark(name: str) -> None:
    """Emit one phase line: ``name`` and seconds since process start."""
    if not _enabled:
        return
    line = f"{name} {time.perf_counter() - _t0:.6f}"
    print(line, file=sys.stdout, flush=True)
    destination = os.environ.get(_OUT_ENV)
    if destination:
        try:
            with open(destination, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
        except OSError:  # the timings are a measurement aid; never break the run for one
            pass
