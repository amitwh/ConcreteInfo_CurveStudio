"""The model library's loader: a failure must wake every waiter and say why.

A frozen build can fail to import or to build the catalogue (a missing module, a blocked
DLL). The window must then show that reason instead of "Loading the model library…"
forever, and the pool-prewarm thread waiting behind the load must not hang. The loader
completes its attempt in a ``finally``; these tests pin that contract.
"""

import threading

import pytest

from curvestudio_desktop import model_library


def _reset(monkeypatch: pytest.MonkeyPatch) -> threading.Event:
    done = threading.Event()
    monkeypatch.setattr(model_library, "_loaded", False)
    monkeypatch.setattr(model_library, "_failure", None)
    monkeypatch.setattr(model_library, "_thread", None)
    monkeypatch.setattr(model_library, "_done", done)
    monkeypatch.setattr(model_library, "_callbacks", [])
    return done


def test_a_failed_load_wakes_waiters_and_records_the_reason(monkeypatch) -> None:
    done = _reset(monkeypatch)

    def refuse(*, render_latex: bool = True) -> list[object]:
        raise RuntimeError("the catalogue did not build")

    monkeypatch.setattr("curvestudio.workflow.catalog.list_models", refuse)
    ran: list[bool] = []
    model_library.when_ready(lambda: ran.append(True))

    assert model_library.wait_until_ready(timeout_s=5.0) is True  # the attempt finished
    assert done.is_set()
    assert model_library.is_ready() is False
    failure = model_library.failure()
    assert isinstance(failure, RuntimeError)
    assert "did not build" in str(failure)
    assert ran == [True]  # the window's callback runs, so it can show the reason


def test_a_callback_registered_after_a_failed_attempt_runs_at_once(monkeypatch) -> None:
    _reset(monkeypatch)

    def refuse(*, render_latex: bool = True) -> list[object]:
        raise RuntimeError("no catalogue")

    monkeypatch.setattr("curvestudio.workflow.catalog.list_models", refuse)
    model_library._load()  # type: ignore[attr-defined]
    ran: list[bool] = []
    model_library.when_ready(lambda: ran.append(True))
    assert ran == [True]


def test_load_now_raises_the_failure(monkeypatch) -> None:
    _reset(monkeypatch)

    def refuse(*, render_latex: bool = True) -> list[object]:
        raise RuntimeError("no catalogue")

    monkeypatch.setattr("curvestudio.workflow.catalog.list_models", refuse)
    with pytest.raises(RuntimeError, match="no catalogue"):
        model_library.load_now()
