"""Job workers used by the API tests. Top-level so a spawned process can import them."""

import os
import time
from typing import Any

import api_job_workers_scratch as scratch

from curvestudio_api.audit_worker import run_cross_validation_job
from curvestudio_api.autofit_worker import run_autofit_job
from curvestudio_api.worker import run_fit_job


def sleeping_worker(**_arguments: Any) -> dict[str, Any]:
    time.sleep(600)
    return {"ok": False, "code": "NEVER", "message": "unreachable"}


def crashing_worker(**_arguments: Any) -> dict[str, Any]:
    os._exit(13)


def crash_on_boom_worker(**arguments: Any) -> dict[str, Any]:
    """Dies hard for a dataset whose x column is called ``boom``; otherwise a normal fit
    (after a short wait, so a neighbouring job is still in flight when the crash happens)."""
    if arguments["x_name"] == "boom":
        time.sleep(0.5)
        os._exit(13)
    time.sleep(1.5)
    return run_fit_job(**arguments)


def slow_worker(**arguments: Any) -> dict[str, Any]:
    time.sleep(3)
    return run_fit_job(**arguments)


def victim_or_sleeper_worker(**arguments: Any) -> dict[str, Any]:
    """A 6 s fit for the dataset whose x column is ``victim``; everything else hangs."""
    if arguments["x_name"] == "victim":
        time.sleep(6)
        return run_fit_job(**arguments)
    time.sleep(600)
    return {"ok": False, "code": "NEVER", "message": "unreachable"}


def big_result_worker(**_arguments: Any) -> dict[str, Any]:
    return {"ok": True, "bundle": {"padding": "x" * 50_000}}


# -- import workers: signature (connection, memory_mb, arguments) ----------------------------


def sleeping_import_worker(connection: Any, _memory_mb: int, _arguments: dict[str, Any]) -> None:
    from curvestudio_api.worker import STARTED

    connection.send_bytes(STARTED)
    time.sleep(600)


def crashing_import_worker(connection: Any, _memory_mb: int, _arguments: dict[str, Any]) -> None:
    from curvestudio_api.worker import STARTED

    connection.send_bytes(STARTED)
    os._exit(9)


def memory_hog_import_worker(connection: Any, memory_mb: int, _arguments: dict[str, Any]) -> None:
    """Asks for far more memory than the cap allows, as a decompression bomb would."""
    import json

    from curvestudio_api.import_worker import limit_address_space
    from curvestudio_api.worker import STARTED

    connection.send_bytes(STARTED)
    assert limit_address_space(memory_mb), "this platform cannot cap the address space"
    try:
        hog = bytearray(8 * 1024**3)
        meta: dict[str, Any] = {"status": "ok", "size": len(hog)}
    except MemoryError:
        meta = {"status": "too_much_memory"}
    connection.send_bytes(json.dumps(meta).encode())
    connection.send_bytes(b"")


def bulky_import_worker(connection: Any, _memory_mb: int, arguments: dict[str, Any]) -> None:
    """Answers ``ok`` with a fit payload and a table payload as long as the arguments ask,
    in the wire format of a real import: the cap on the two together is the runner's to keep."""
    import json

    from curvestudio_api.import_worker import pack_payloads
    from curvestudio_api.worker import STARTED

    connection.send_bytes(STARTED)
    connection.send_bytes(json.dumps({"status": "ok"}).encode())
    fit, table = b"x" * arguments["fit_bytes"], b"g" * arguments["table_bytes"]
    connection.send_bytes(pack_payloads(fit, table))


def prefixless_import_worker(connection: Any, _memory_mb: int, _arguments: dict[str, Any]) -> None:
    """Answers ``ok`` with a last message of the shape used before the table was stored: a
    payload with no length in front of it."""
    import json

    from curvestudio_api.worker import STARTED

    connection.send_bytes(STARTED)
    connection.send_bytes(json.dumps({"status": "ok"}).encode())
    connection.send_bytes(b"x,y\n1.0,2.0\n")


# -- Auto-fit workers ------------------------------------------------------------------------------


def sleeping_autofit_worker(**_arguments: Any) -> dict[str, Any]:
    """An Auto-fit run that never ends (it accepts the ``report=`` the real one gets)."""
    time.sleep(600)
    return {"ok": False, "code": "NEVER", "message": "unreachable"}


def slow_autofit_worker(**arguments: Any) -> dict[str, Any]:
    """A real Auto-fit run after a short wait, so a second submit lands while it is active."""
    time.sleep(1.5)
    return run_autofit_job(**arguments)


def child_spawning_worker(*, pid_file: str, **_arguments: Any) -> dict[str, Any]:
    """Starts a long-lived grandchild process, records its pid, then sleeps."""
    import subprocess
    import sys

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(pid_file, "w") as handle:
        handle.write(str(child.pid))
    time.sleep(600)
    return {"ok": False, "code": "NEVER", "message": "unreachable"}


# -- The audit worker ------------------------------------------------------------------------------


def slow_audit_worker(*, seconds: float = 1.5, **arguments: Any) -> dict[str, Any]:
    """The real cross-validation after a wait, so a neighbouring request finds the job in flight."""
    time.sleep(seconds)
    return run_cross_validation_job(**arguments)


def big_audit_result_worker(**_arguments: Any) -> dict[str, Any]:
    """A cross-validation result larger than a fit's bundle: too large under a limit a fit
    passes."""
    return {"ok": True, "cv": {"padding": "x" * 500_000}}


# -- the warm pool: keyed workers, pollution, probes and hard kills -------------------------------


_TEST_DIR = "CURVESTUDIO_WARM_POOL_TEST_DIR"


def hang_or_fit_worker(**arguments: Any) -> dict[str, Any]:
    """Hangs forever on the dataset whose x column is ``sleepy``; every other dataset gets a
    real fit, so one app can time a job out and then prove the next one runs clean."""
    if arguments["x_name"] == "sleepy":
        time.sleep(600)
        return {"ok": False, "code": "NEVER", "message": "unreachable"}
    return run_fit_job(**arguments)


def bomb_or_fit_worker(**arguments: Any) -> dict[str, Any]:
    """On the dataset whose x column is ``boom``: touch a large allocation, then die the way
    the OOM killer does — SIGKILL, no result. Every other dataset gets a real fit."""
    if arguments["x_name"] == "boom":
        import os
        import signal

        ballast = bytearray(256 * 1024 * 1024)
        for page in range(0, len(ballast), 4096):
            ballast[page] = 1
        os.kill(os.getpid(), signal.SIGKILL)
        return {"ok": False, "code": "NEVER", "message": "unreachable"}
    return run_fit_job(**arguments)


def dirty_or_probe_worker(**arguments: Any) -> dict[str, Any]:
    """One worker, three behaviours by the dataset's x column, so a single app can pollute,
    cancel, and probe its warm worker:

    * ``dirty`` — leave every kind of mess a job could (an environment variable, a
      working-directory change, a module global, a stray file, a spawned grandchild), then
      hang like a stuck fit. None of the process state may survive the cancel into the
      next job (the file on disk does, exactly as it would from any process).
    * ``probe`` — report the process state a job inherits: the leak variable, the working
      directory, the scratch module's global, and whether the stray file is on disk. A
      fresh process sees the same state the next job of the warm worker must.
    * anything else — a real fit.
    """
    import os
    import pathlib
    import subprocess
    import sys

    which = arguments["x_name"]
    if which == "dirty":
        where = pathlib.Path(os.environ[_TEST_DIR])
        os.environ["CURVESTUDIO_JOB_LEAK"] = "left by a cancelled job"
        os.chdir(where)
        (where / "left-by-a-cancelled-job.txt").write_text("stray")
        scratch.MARK = "left by a cancelled job"
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
        (where / "grandchild.pid").write_text(str(child.pid))
        time.sleep(600)
        return {"ok": False, "code": "NEVER", "message": "unreachable"}
    if which == "probe":
        where = pathlib.Path(os.environ[_TEST_DIR])
        return {
            "ok": True,
            "bundle": {
                # a shape the store path accepts; the payload is the probe itself
                "result": {"status": "converged"},
                "leak": os.environ.get("CURVESTUDIO_JOB_LEAK"),
                "cwd": os.getcwd(),
                "scratch": scratch.MARK,
                "stray": (where / "left-by-a-cancelled-job.txt").exists(),
            },
        }
    return run_fit_job(**arguments)
