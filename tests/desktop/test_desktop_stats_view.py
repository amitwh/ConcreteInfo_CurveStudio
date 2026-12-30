"""The Statistics page, offscreen: the tool form and the run it submits.

The page is built from the real catalogue, never a fixture list: the picker groups the
tools under their families, choosing a tool builds one control per request field, and the
choices are read back into exactly what :func:`build_request` takes. A run is submitted to
a synchronous ``JobRunner`` with ``run_selected`` monkeypatched, so the test sees the
arguments the page sends and the result (or refusal) it shows, without a thread.
"""

import pandas as pd
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QLabel,
    QListWidget,
    QSpinBox,
)

from curvestudio.data import Dataset
from curvestudio.project import Project, ProjectDataset
from curvestudio.tools import ToolError
from curvestudio.tools.stats import FAMILIES, Counts, ScatterPlot, ToolResult, catalogue
from curvestudio_desktop.controllers import stats_jobs
from curvestudio_desktop.controllers.selection import SelectionController
from curvestudio_desktop.jobs import JobRunner
from curvestudio_desktop.views.stats_view import StatsView

STATS_CSV = "x,y,group\n1,2.0,a\n2,4.1,a\n3,6.2,b\n4,7.9,b\n5,10.3,b\n"
"""Two numeric columns and one text column: the group combo holds what the column combo does not."""

CREATED = "2026-11-17T10:00:00+05:30"


@pytest.fixture()
def selection(controller, write_file) -> SelectionController:
    selection = SelectionController()
    assert controller.import_dataset_file(write_file("stats.csv", STATS_CSV))
    selection.set_project(controller.project)
    return selection


@pytest.fixture()
def missing_selection() -> SelectionController:
    """A dataset with one blank cell in each number column (import refuses MISSING_VALUE)."""
    frame = pd.DataFrame(
        {
            "x": [1.0, float("nan"), 3.0, 4.0, 5.0],
            "y": [2.0, 4.1, float("nan"), 7.9, 10.3],
            "group": ["a", "a", "b", "b", "b"],
        }
    )
    dataset = Dataset("missing", frame)
    project = Project(
        name="Direct",
        created_at=CREATED,
        datasets=(ProjectDataset(id="missing", name="missing", dataset=dataset),),
    )
    selection = SelectionController()
    selection.set_project(project)
    return selection


@pytest.fixture()
def view(qtbot, selection) -> StatsView:
    widget = StatsView(selection, jobs=JobRunner(sync=True))
    widget.fill_tools()  # the dock fills the picker on the page's first visit
    qtbot.addWidget(widget)
    return widget


def make_result(
    plots: tuple[object, ...] = (), title: str = "Descriptive statistics"
) -> ToolResult:
    return ToolResult(
        tool="descriptives",
        title=title,
        level=0.95,
        interpretation="The mean is 4.9.",
        methods_fragment="Descriptive statistics were computed.",
        counts=Counts(n_offered=5, n_used=5, n_excluded=0),
        plots=plots,  # type: ignore[arg-type]
    )


def item_texts(combo: QComboBox) -> list[str]:
    return [combo.itemText(index) for index in range(combo.count())]


def item_names(combo: QComboBox) -> list[object]:
    """The column name each choice carries, which is what the run sends."""
    return [combo.itemData(index) for index in range(combo.count())]


class PausedRunner:
    """A runner that records the job and never runs it: its callbacks are invoked by hand."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, tuple[object, ...]]] = []
        self.on_result: object | None = None
        self.on_error: object | None = None
        self.on_settled: object | None = None

    def submit(self, fn: object, *args: object, **kwargs: object) -> object:
        self.calls.append((fn, args))
        self.on_result = kwargs.get("on_result")
        self.on_error = kwargs.get("on_error")
        self.on_settled = kwargs.get("on_settled")
        return object()


def test_the_tool_picker_lists_the_catalogue_grouped_by_family(view) -> None:
    picker = view.tool_picker
    texts = item_texts(picker)
    data = [picker.itemData(index) for index in range(picker.count())]
    titles = {info.name: info.title for info in catalogue()}
    # every tool is listed under its own title, carrying its name as the item's data
    for name, title in titles.items():
        assert texts[data.index(name)] == title
    # every family has one disabled heading, and it sits above its tools
    family_titles = dict(FAMILIES)
    for info in catalogue():
        heading = texts.index(family_titles[info.family])
        assert data[heading] is None
        assert not picker.model().item(heading).isEnabled()
        assert heading < data.index(info.name), info.name
    # the first tool is picked, so the form starts populated
    assert view.selected_tool() in titles


def test_choosing_a_tool_builds_one_control_per_field(view) -> None:
    assert view.select_tool("anova")
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    assert item_names(values) == ["x", "y"]  # the number columns alone
    groups = view.field_widget("groups")
    assert isinstance(groups, QComboBox)
    assert item_names(groups) == ["x", "y", "group"]  # a group may be text
    level = view.field_widget("level")
    assert isinstance(level, QDoubleSpinBox)
    assert level.value() == pytest.approx(0.95)  # the schema's default
    post_hoc = view.field_widget("post_hoc")
    assert isinstance(post_hoc, QComboBox)
    assert post_hoc.currentText() == "tukey"
    control = view.field_widget("control")
    assert isinstance(control, QComboBox) and control.isEditable()
    assert control.currentText() == ""  # the nullable option starts unset


def test_option_controls_follow_their_schema(view) -> None:
    assert view.select_tool("power")
    design = view.field_widget("design")
    assert isinstance(design, QComboBox) and design.currentText() == "one_sample"
    alpha = view.field_widget("alpha")
    assert isinstance(alpha, QDoubleSpinBox) and alpha.value() == pytest.approx(0.05)
    n_groups = view.field_widget("n_groups")
    assert isinstance(n_groups, QSpinBox) and n_groups.value() == 2
    # a nullable number is a spin box at its minimum, which reads "not given"
    power = view.field_widget("power")
    assert isinstance(power, QDoubleSpinBox)
    assert power.value() == power.minimum()
    assert power.specialValueText() == "not given"


def test_a_boolean_option_is_a_check_box(view) -> None:
    assert view.select_tool("ttest")
    equal = view.field_widget("equal_variances")
    assert isinstance(equal, QCheckBox) and not equal.isChecked()
    null = view.field_widget("null")
    assert isinstance(null, QDoubleSpinBox) and null.value() == pytest.approx(0.0)


def test_a_text_column_is_absent_from_a_column_combo_and_present_in_a_group_combo(view) -> None:
    assert view.select_tool("descriptives")
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    assert "group" not in item_names(values)
    groups = view.field_widget("groups")
    assert isinstance(groups, QComboBox)
    assert groups.itemData(0) is None  # the blank first item of an optional group
    assert "group" in item_names(groups)


def test_run_is_disabled_with_a_reason_for_a_missing_required_choice(view) -> None:
    assert view.select_tool("regression")
    assert not view.run_button.isEnabled()
    assert "predictors" in view.status_label.text().lower()
    predictors = view.field_widget("predictors")
    assert isinstance(predictors, QListWidget)
    predictors.item(0).setCheckState(Qt.CheckState.Checked)
    assert view.run_button.isEnabled()


def test_run_is_disabled_without_a_dataset_except_for_a_tool_that_needs_none(qtbot) -> None:
    selection = SelectionController()  # no project at all: nothing to run a column tool on
    view = StatsView(selection, jobs=JobRunner(sync=True))
    view.fill_tools()
    qtbot.addWidget(view)
    assert view.select_tool("descriptives")
    assert not view.run_button.isEnabled()
    assert "dataset" in view.status_label.text().lower()
    assert view.select_tool("power")  # needs no data: the form can run it
    assert view.run_button.isEnabled()


def test_run_is_disabled_while_a_job_runs(qtbot, selection) -> None:
    runner = PausedRunner()
    view = StatsView(selection, jobs=runner)  # type: ignore[arg-type]
    view.fill_tools()
    qtbot.addWidget(view)
    assert view.select_tool("descriptives")
    view.run_button.click()
    assert not view.run_button.isEnabled()
    assert len(runner.calls) == 1 and runner.calls[0][0] is stats_jobs.run_selected
    assert callable(runner.on_settled)
    runner.on_settled()
    assert view.run_button.isEnabled()


class _CancellableHandle:
    """A job handle whose cancel() records the request."""

    def __init__(self) -> None:
        self.cancelled = False

    def cancel(self) -> None:
        self.cancelled = True


class CancellableRunner(PausedRunner):
    """A paused runner whose submitted job returns a cancellable handle."""

    def __init__(self) -> None:
        super().__init__()
        self.handle = _CancellableHandle()

    def submit(self, fn: object, *args: object, **kwargs: object) -> object:
        super().submit(fn, *args, **kwargs)
        return self.handle


def test_cancel_button_cancels_the_job_and_resets_the_form(qtbot, selection) -> None:
    runner = CancellableRunner()
    view = StatsView(selection, jobs=runner)  # type: ignore[arg-type]
    view.fill_tools()
    qtbot.addWidget(view)
    assert view.cancel_button.isHidden() is True
    assert view.select_tool("descriptives")
    view.run_button.click()
    assert view.cancel_button.isHidden() is False
    assert not view.run_button.isEnabled()
    assert view.cancel_button.toolTip()

    view.cancel_button.click()
    assert runner.handle.cancelled is True
    assert view.cancel_button.isHidden() is True
    assert view.run_button.isEnabled()
    assert view.status_label.text() == "Cancelled."
    assert view.result_view.result() is None

    # a stale outcome/settle from the cancelled job is ignored, and a new run may start
    runner.on_result(make_result())
    runner.on_settled()
    assert view.result_view.result() is None
    assert view.run_button.isEnabled()
    view.run_button.click()
    assert len(runner.calls) == 2
    assert not view.run_button.isEnabled()


def test_a_submitted_run_calls_run_selected_with_the_choices_exactly(
    view, selection, monkeypatch
) -> None:
    calls: list[tuple[object, str, dict[str, object]]] = []
    result = make_result()

    def fake(dataset: object, tool: str, choices: dict[str, object]) -> ToolResult:
        calls.append((dataset, tool, dict(choices)))
        return result

    monkeypatch.setattr(stats_jobs, "run_selected", fake)
    assert view.select_tool("descriptives")
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    values.setCurrentIndex(values.findData("y"))
    view.run_button.click()

    assert len(calls) == 1
    dataset, tool, choices = calls[0]
    assert dataset is selection.active_dataset()
    assert tool == "descriptives"
    # an unset optional group is left out; the level keeps its default
    assert choices == {"values": "y", "level": 0.95}
    assert view.result_view.result() is result


def test_a_tool_error_shows_its_code_and_message_and_keeps_the_previous_result(
    view, monkeypatch
) -> None:
    first = make_result(title="First result")
    monkeypatch.setattr(stats_jobs, "run_selected", lambda *_args: first)
    assert view.select_tool("descriptives")
    view.run_button.click()
    assert view.result_view.result() is first

    def refuse(*_args: object) -> ToolResult:
        raise ToolError("INVALID_OPTION", "the column holds no numbers")

    monkeypatch.setattr(stats_jobs, "run_selected", refuse)
    view.run_button.click()
    assert view.status_label.text() == "INVALID_OPTION: the column holds no numbers"
    assert view.result_view.result() is first  # nothing is cleared on a failure


def test_a_result_for_a_dataset_that_moved_away_is_not_shown(
    qtbot, selection, controller, write_file
) -> None:
    runner = PausedRunner()
    view = StatsView(selection, jobs=runner)  # type: ignore[arg-type]
    view.fill_tools()
    qtbot.addWidget(view)
    assert view.select_tool("descriptives")
    view.run_button.click()
    # the user activates another dataset before the tool lands
    assert controller.import_dataset_file(write_file("other.csv", STATS_CSV))
    selection.set_project(controller.project)
    selection.set_active(controller.project.datasets[-1].id)
    assert callable(runner.on_result)
    runner.on_result(make_result())
    assert view.result_view.result() is None  # the old dataset's result is not passed off


def test_a_result_emits_result_ready_and_fills_the_view(view, monkeypatch) -> None:
    result = make_result()
    monkeypatch.setattr(stats_jobs, "run_selected", lambda *_args: result)
    ready: list[ToolResult] = []
    view.result_ready.connect(ready.append)
    assert view.select_tool("descriptives")
    view.run_button.click()
    assert ready == [result]
    assert view.result_view.result() is result
    assert result.title in view.result_view.texts()


def test_the_plot_chooser_emits_the_selected_plot(view, monkeypatch) -> None:
    plots = (
        ScatterPlot(title="First", x_label="a", y_label="b", x=(1.0, 2.0), y=(2.0, 3.0)),
        ScatterPlot(title="Second", x_label="a", y_label="b", x=(1.0, 2.0), y=(3.0, 2.0)),
    )
    monkeypatch.setattr(stats_jobs, "run_selected", lambda *_args: make_result(plots))
    chosen: list[tuple[object, int]] = []
    view.plot_selected.connect(lambda emitted, index: chosen.append((emitted, index)))
    assert view.select_tool("descriptives")
    view.run_button.click()
    # the first plot is shown as soon as the result lands
    assert chosen and chosen[-1] == (plots, 0)
    assert item_texts(view.plot_picker) == ["First", "Second"]
    assert not view.plot_picker.isHidden()
    view.plot_picker.setCurrentIndex(1)
    assert chosen[-1] == (plots, 1)
    assert chosen[-1][0][chosen[-1][1]] is plots[1]


def test_a_result_without_plots_hides_the_chooser(view, monkeypatch) -> None:
    monkeypatch.setattr(stats_jobs, "run_selected", lambda *_args: make_result())
    assert view.select_tool("descriptives")
    view.run_button.click()
    assert view.plot_picker.isHidden()


def test_the_form_says_what_the_tool_answers(view) -> None:
    assert view.select_tool("descriptives")
    text = view.tool_summary.text()
    assert "Summarise · Descriptive statistics" in text
    assert "Summarises one numeric column" in text
    groups = [label.text() for label in view.findChildren(QLabel, "statsFieldGroup")]
    assert groups[:2] == ["Data", "Options"]


def test_a_column_field_shows_its_question_and_keeps_the_short_label(view) -> None:
    assert view.select_tool("descriptives")
    values = view.field_widget("values")
    assert values is not None
    label = view._fields.labelForField(values)
    assert isinstance(label, QLabel)
    assert label.text() == "Which column holds the values to analyse?"
    assert values.accessibleName() == "Values"  # the short label stays discoverable
    # an option keeps its own short label; it has no question to show
    level = view.field_widget("level")
    label = view._fields.labelForField(level)
    assert isinstance(label, QLabel)
    assert label.text() == "Level"
    assert level is not None and level.accessibleName() == "Level"


def test_column_choices_say_what_the_column_holds(view) -> None:
    assert view.select_tool("descriptives")
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    assert item_texts(values) == ["x — numeric", "y — numeric"]


def test_a_column_choice_says_when_it_has_blank_cells(missing_selection, qtbot) -> None:
    view = StatsView(missing_selection, jobs=JobRunner(sync=True))
    view.fill_tools()
    qtbot.addWidget(view)
    assert view.select_tool("descriptives")
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    assert item_texts(values) == ["x — numeric, 1 missing", "y — numeric, 1 missing"]


def test_group_choices_say_how_many_groups_they_make(view) -> None:
    assert view.select_tool("descriptives")
    groups = view.field_widget("groups")
    assert isinstance(groups, QComboBox)
    assert item_texts(groups) == [
        "",
        "x — numeric (5 groups)",
        "y — numeric (5 groups)",
        "group — text (2 groups)",
    ]


def test_several_column_choices_describe_each_column_and_still_send_its_name(view) -> None:
    assert view.select_tool("regression")
    predictors = view.field_widget("predictors")
    assert isinstance(predictors, QListWidget)
    texts = [predictors.item(row).text() for row in range(predictors.count())]
    assert texts == ["x — numeric", "y — numeric"]
    predictors.item(1).setCheckState(Qt.CheckState.Checked)
    assert view.choices()["predictors"] == ["y"]


def test_the_preview_names_the_chosen_columns_and_clears_on_a_tool_change(view) -> None:
    assert view.select_tool("descriptives")
    assert view.tool_preview.text() == ""  # a tool change starts the line empty
    values = view.field_widget("values")
    assert isinstance(values, QComboBox)
    values.setCurrentIndex(values.findData("y"))
    assert view.tool_preview.text() == "Using y."
    groups = view.field_widget("groups")
    assert isinstance(groups, QComboBox)
    groups.setCurrentIndex(groups.findData("group"))
    assert view.tool_preview.text() == "Using y and group."
    assert view.select_tool("anova")
    assert view.tool_preview.text() == ""


def test_the_preview_names_several_chosen_columns_once_each(view) -> None:
    assert view.select_tool("regression")
    predictors = view.field_widget("predictors")
    assert isinstance(predictors, QListWidget)
    predictors.item(0).setCheckState(Qt.CheckState.Checked)
    predictors.item(1).setCheckState(Qt.CheckState.Checked)
    # the outcome defaults to x, so x appears from both fields and is named once
    assert view.tool_preview.text() == "Using x and y."


# -- the PDF export ----------------------------------------------------------------------------


def test_export_pdf_is_enabled_only_once_a_result_is_shown(view) -> None:
    assert not view.export_button.isEnabled()
    view.show_result(make_result())
    assert view.export_button.isEnabled()


def test_export_pdf_writes_the_standard_report_for_the_shown_result(
    view, selection, tmp_path, monkeypatch
) -> None:
    from PySide6.QtWidgets import QFileDialog

    target = tmp_path / "report.pdf"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *args, **kwargs: (str(target), "PDF report (*.pdf)")
    )
    view.show_result(make_result(), choices={"values": "y"})
    view.export_button.click()

    assert target.is_file()
    assert target.read_bytes().startswith(b"%PDF")
    assert view.status_label.text().startswith("Exported report.pdf")


def test_export_pdf_does_nothing_when_the_dialog_is_cancelled(view, monkeypatch) -> None:
    from PySide6.QtWidgets import QFileDialog

    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("", ""))
    view.show_result(make_result())
    view.export_button.click()
    assert view.export_button.isEnabled(), "a cancelled dialog leaves the button ready"
