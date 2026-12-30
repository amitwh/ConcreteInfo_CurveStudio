"""A statistics result is kept in the project file and comes back without a run.

The desktop stores a tool's :class:`~curvestudio.tools.stats.ToolResult` and the choices
that produced it as one ``stat`` analysis. Save then open returns it, validates it into the
result model again, labels the row by the tool's title and renders the stored result — no
tool runs on the reopen.
"""

import pytest
from desktop_data import GOOD_CSV

from curvestudio.project import Analysis
from curvestudio.tools.stats import Counts, ToolResult
from curvestudio_desktop.controllers import MODE_MANUAL, MODE_STATS, analysis_store
from curvestudio_desktop.views.stats_result_view import StatsResultView

INTERPRETATION = "The mean of y is 4."


def _result() -> ToolResult:
    return ToolResult(
        tool="descriptives",
        title="Descriptive statistics of y",
        level=0.95,
        interpretation=INTERPRETATION,
        methods_fragment="The mean and standard deviation were taken.",
        counts=Counts(n_offered=5, n_used=5, n_excluded=0),
    )


def _with_stat(make_window, write_file):
    """A window holding one imported dataset and one stored statistics result."""
    window = make_window()
    assert window.import_file(write_file("stats.csv", GOOD_CSV))
    dataset_id = window.controller.project.datasets[0].id
    analysis = analysis_store.stat_analysis(dataset_id, "descriptives", {"values": "y"}, _result())
    assert analysis.kind == "stat"
    assert analysis.id.startswith("stat-")
    window.controller.add_or_replace_analysis(analysis)
    return window, dataset_id


def test_statistics_result_is_in_the_project_after_save_and_load(
    make_window, write_file, tmp_path, qtbot
) -> None:
    window, dataset_id = _with_stat(make_window, write_file)
    target = tmp_path / "statistics.cstudio"
    window.controller.paths.save_paths.append(target)
    assert window.controller.save() is True
    assert window.controller.open_project(target) is True

    loaded = next(
        analysis for analysis in window.controller.project.analyses if analysis.kind == "stat"
    )
    assert loaded.id == analysis_store.safe_analysis_id("stat-", dataset_id, "descriptives")
    assert isinstance(loaded.result, dict)
    assert analysis_store.stat_from_analysis(loaded) == _result()
    assert loaded.config == {"tool": "descriptives", "values": "y"}

    # the stored result renders as it was, without running the tool again
    view = StatsResultView()
    qtbot.addWidget(view)
    view.show_result(analysis_store.stat_from_analysis(loaded))
    assert INTERPRETATION in view.texts()


def test_a_stored_result_that_is_not_a_result_model_is_refused() -> None:
    """The project layer keeps plain JSON; the desktop revalidates it into the model."""
    analysis = Analysis(
        id="stat-ds1-descriptives",
        dataset_id="ds1",
        kind="stat",
        config={"tool": "descriptives"},
        result={
            "tool": "descriptives",
            "title": "Descriptive statistics",
            "level": "not a number",
            "interpretation": "The mean is unknown.",
            "methods_fragment": "",
            "counts": {"n_offered": 1, "n_used": 1, "n_excluded": 0},
        },
    )
    with pytest.raises(ValueError, match="does not hold a statistics result"):
        analysis_store.stat_from_analysis(analysis)


def test_opening_a_stored_result_shows_it_in_the_statistics_page(make_window, write_file) -> None:
    """A click in the tree switches to Statistics mode and shows the stored result; the
    tool does not run again."""
    window, dataset_id = _with_stat(make_window, write_file)
    analysis_id = analysis_store.safe_analysis_id("stat-", dataset_id, "descriptives")
    window.analysis.set_mode(MODE_MANUAL)

    assert window.analysis.restore_analysis(analysis_id) is True

    assert window.analysis.mode == MODE_STATS
    assert window.analysis_panel.stats_view.result_view.result() is not None
    assert INTERPRETATION in window.analysis_panel.stats_view.result_view.texts()


def test_tree_labels_a_statistics_result_by_the_tool_title(make_window, write_file) -> None:
    window, _ = _with_stat(make_window, write_file)

    rows = [
        child.text(0)
        for item in window.project_dock.tree.dataset_items()
        for index in range(item.childCount())
        if (child := item.child(index)) is not None
    ]
    assert "Statistics — Descriptive statistics" in rows


def test_a_run_from_the_statistics_page_is_kept_in_the_project(
    make_window, write_file, monkeypatch, qtbot
) -> None:
    """The page's own run is stored: re-opening the project shows it without a re-run."""
    from curvestudio_desktop.controllers import stats_jobs

    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("stats.csv", GOOD_CSV))
    dataset_id = window.controller.project.datasets[0].id
    window.analysis.set_mode(MODE_STATS)
    view = window.analysis_panel.stats_view
    monkeypatch.setattr(stats_jobs, "run_selected", lambda *_args: _result())
    monkeypatch.setattr(view, "choices", lambda: {"values": "y"})
    assert view.select_tool("descriptives")
    view.run_button.click()
    qtbot.waitUntil(
        lambda: any(analysis.kind == "stat" for analysis in window.controller.project.analyses),
        timeout=5000,
    )
    stored = next(
        analysis for analysis in window.controller.project.analyses if analysis.kind == "stat"
    )
    assert stored.id == analysis_store.safe_analysis_id("stat-", dataset_id, "descriptives")
    assert stored.config == {"tool": "descriptives", "values": "y"}
    assert analysis_store.stat_from_analysis(stored) == _result()


@pytest.mark.parametrize(
    "config",
    [{"values": "y"}, {"tool": None}, {"tool": 42}, {"tool": ""}],
    ids=["missing", "null", "number", "empty"],
)
def test_a_malformed_stat_config_loads_and_refreshes_with_a_fallback_label(
    make_window, qtbot, write_file, tmp_path, config
) -> None:
    """A hand-edited archive keeps loading: the tree labels the row, never crashes."""
    import pandas as pd

    from curvestudio.data import Dataset
    from curvestudio.project import Project, ProjectDataset, load_project, save_project

    frame = pd.DataFrame({"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
    dataset = Dataset("stats", frame)
    result = _result().model_dump(mode="json")
    malformed = Analysis.model_construct(
        id="stat-ds-descriptives",
        dataset_id="ds",
        kind="stat",
        config=config,
        result=result,
        note="",
        created_at=None,
    )
    project = Project(
        name="Malformed",
        created_at="2026-11-17T10:00:00+05:30",
        datasets=(ProjectDataset(id="ds", name="stats", dataset=dataset),),
        analyses=(malformed,),
    )
    target = tmp_path / "malformed.cstudio"
    save_project(project, target)
    loaded = load_project(target)
    assert loaded.analyses[0].config == config

    window = make_window()
    qtbot.addWidget(window)
    window.project_tree.refresh(loaded, "ds")
    item = window.project_tree.dataset_items()[0]
    assert item.childCount() == 1
    assert item.child(0).text(0) == "Statistics"
