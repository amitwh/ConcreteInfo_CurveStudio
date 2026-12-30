"""Dataset transforms and cleaning: controller recording, dialog validation, window refresh.

The core owns the operations (``curvestudio.data.operations``); the dialog only gathers
inputs and validates them through ``Dataset.with_op``; the project controller records a
step so undo/redo, the dirty flag and the saved ``.cstudio`` all include it. These tests
pin the values, the refusal path (a non-positive log leaves the data untouched and shows
the core's error with rows), the dialog, and the window's table/plot/selection refresh.
"""

import numpy as np
import pandas as pd
import pytest
from desktop_data import GOOD_CSV, NONPOSITIVE_CSV
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QDialogButtonBox, QMenu

from curvestudio.data import (
    Dataset,
    ExcludeRows,
    RenameColumn,
    TransformColumn,
)
from curvestudio.project import load_project
from curvestudio.workflow import fit_dataset
from curvestudio_desktop.controllers.project import describe_operation
from curvestudio_desktop.views.transform_dialog import TransformDialog, parse_rows

GOOD_X = np.array([1.0, 2.0, 3.0, 4.0, 5.0])


def apply_button(dialog: TransformDialog):
    button = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert button is not None
    return button


def direct_dataset(x: list[float], y: list[float]) -> Dataset:
    return Dataset("points", pd.DataFrame({"x": x, "y": y}))


# -- ProjectController: recorded, undoable, saved -------------------------------------------------


def test_apply_transform_records_the_step_and_marks_the_project_dirty(
    controller, write_file
) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id
    operation = TransformColumn(source="x", target="x_sqrt", func="sqrt")

    assert controller.apply_dataset_operation(entry_id, operation) is True

    dataset = controller.project.datasets[0].dataset
    assert dataset.ops == (operation,)
    table = dataset.table()
    assert "x_sqrt" in table.columns
    np.testing.assert_allclose(table["x_sqrt"], np.sqrt(GOOD_X))
    np.testing.assert_allclose(table["x"], GOOD_X)  # the source column stays as imported
    assert controller.is_dirty is True
    assert controller.can_undo is True


def test_affine_transform_uses_scale_and_offset(controller, write_file) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id
    operation = TransformColumn("y", "y_affine", "affine", scale=2.5, offset=-1.0)

    assert controller.apply_dataset_operation(entry_id, operation)

    table = controller.project.datasets[0].dataset.table()
    np.testing.assert_allclose(table["y_affine"], 2.5 * np.array([2.0, 4.1, 6.2, 7.9, 10.3]) - 1.0)


def test_exclude_rows_and_rename_are_recorded(controller, write_file) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id

    assert controller.apply_dataset_operation(entry_id, ExcludeRows((1, 3)))
    dataset = controller.project.datasets[0].dataset
    assert dataset.ops == (ExcludeRows((1, 3)),)
    assert list(dataset.excluded_rows()) == [1, 3]

    assert controller.apply_dataset_operation(entry_id, RenameColumn("x", "time"))
    dataset = controller.project.datasets[0].dataset
    assert dataset.ops == (ExcludeRows((1, 3)), RenameColumn("x", "time"))
    assert "time" in dataset.table().columns and "x" not in dataset.table().columns


def test_undo_and_redo_walk_the_transform(controller, write_file) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id
    operation = TransformColumn("x", "x_sqrt", "sqrt")
    assert controller.apply_dataset_operation(entry_id, operation)

    assert controller.undo() is True
    dataset = controller.project.datasets[0].dataset
    assert dataset.ops == ()
    assert "x_sqrt" not in dataset.table().columns
    assert controller.can_redo is True

    assert controller.redo() is True
    dataset = controller.project.datasets[0].dataset
    assert dataset.ops == (operation,)
    np.testing.assert_allclose(dataset.table()["x_sqrt"], np.sqrt(GOOD_X))


def test_a_refused_transform_reports_the_core_error_and_changes_nothing(
    controller, write_file, messenger
) -> None:
    assert controller.import_dataset_file(write_file("nonpositive.csv", NONPOSITIVE_CSV))
    entry_id = controller.project.datasets[0].id
    before = controller.project.datasets[0].dataset

    assert (
        controller.apply_dataset_operation(entry_id, TransformColumn("y", "log_y", "log")) is False
    )

    assert controller.project.datasets[0].dataset is before  # untouched
    assert before.ops == ()
    assert "log_y" not in before.table().columns
    assert controller.is_dirty is True  # still only the import's dirtiness
    assert len(messenger.errors) == 1
    title, message = messenger.errors[0]
    assert title == "Cannot transform dataset"
    assert "undefined" in message and "column 'y'" in message
    assert "rows 2, 3" in message  # the non-positive y cells, 1-based as in the table
    # the refusal pushed no undo step: one undo removes the import itself
    assert controller.undo() is True
    assert controller.project.datasets == ()


def test_a_duplicate_target_column_is_refused_and_leaves_history_alone(
    controller, write_file, messenger
) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id

    assert (
        controller.apply_dataset_operation(entry_id, TransformColumn("x", "y", "square")) is False
    )
    assert len(messenger.errors) == 1
    assert "already exists" in messenger.errors[0][1]
    assert controller.project.datasets[0].dataset.ops == ()


def test_the_saved_cstudio_carries_the_recorded_step(controller, write_file, tmp_path) -> None:
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    entry_id = controller.project.datasets[0].id
    operation = TransformColumn("x", "x_sqrt", "sqrt")
    assert controller.apply_dataset_operation(entry_id, operation)

    target = tmp_path / "transformed.cstudio"
    controller.paths.save_paths.append(target)
    assert controller.save_as() is True
    assert controller.is_dirty is False

    loaded = load_project(target)
    stored = loaded.datasets[0].dataset
    assert stored.ops == (operation,)
    np.testing.assert_allclose(stored.table()["x_sqrt"], np.sqrt(GOOD_X))


def test_describe_operation_reads_as_a_sentence() -> None:
    assert (
        describe_operation(TransformColumn("x", "x_sqrt", "sqrt")) == "Applied sqrt to x → x_sqrt"
    )
    assert describe_operation(ExcludeRows((1,))) == "Excluded 1 row"
    assert describe_operation(ExcludeRows((1, 2))) == "Excluded 2 rows"
    assert describe_operation(RenameColumn("x", "time")) == "Renamed column x to time"
    assert "affine" in describe_operation(
        TransformColumn("y", "y2", "affine", scale=2.0, offset=1.0)
    )


# -- the dialog ----------------------------------------------------------------------------------


def test_dialog_defaults_to_log_on_x_and_submits_sqrt(qtbot) -> None:
    dialog = TransformDialog(direct_dataset([1.0, 4.0, 9.0], [2.0, 4.0, 6.0]), x_column="x")
    qtbot.addWidget(dialog)

    assert [dialog.operation_box.itemData(i) for i in range(dialog.operation_box.count())] == [
        "transform",
        "exclude",
        "rename",
    ]
    assert dialog.operation_box.currentData() == "transform"
    assert dialog.source_box.currentText() == "x"
    assert [dialog.function_box.itemData(i) for i in range(dialog.function_box.count())] == [
        "log",
        "log10",
        "sqrt",
        "reciprocal",
        "square",
        "affine",
    ]
    assert dialog.function_box.currentData() == "log"
    assert dialog.target_edit.text() == "x_log"
    assert "greater than 0" in dialog.precondition_label.text()
    assert dialog.scale_spin.isEnabled() is False and dialog.offset_spin.isEnabled() is False

    dialog.function_box.setCurrentIndex(dialog.function_box.findData("sqrt"))
    assert dialog.target_edit.text() == "x_sqrt"
    assert "0 or more" in dialog.precondition_label.text()

    apply_button(dialog).click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.operation() == TransformColumn("x", "x_sqrt", "sqrt")
    assert dialog.error_text() == ""


def test_dialog_affine_reads_scale_and_offset(qtbot) -> None:
    dialog = TransformDialog(direct_dataset([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]), x_column="x")
    qtbot.addWidget(dialog)

    dialog.function_box.setCurrentIndex(dialog.function_box.findData("affine"))
    assert dialog.scale_spin.isEnabled() is True and dialog.offset_spin.isEnabled() is True
    assert dialog.target_edit.text() == "x_affine"
    dialog.scale_spin.setValue(2.0)
    dialog.offset_spin.setValue(3.0)

    apply_button(dialog).click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.operation() == TransformColumn("x", "x_affine", "affine", scale=2.0, offset=3.0)


def test_dialog_refuses_log_of_a_negative_value_and_stays_open(qtbot) -> None:
    dataset = direct_dataset([1.0, -2.0, 4.0], [2.0, 4.0, 6.0])
    dialog = TransformDialog(dataset, x_column="x")
    qtbot.addWidget(dialog)

    apply_button(dialog).click()

    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "undefined" in dialog.error_text()
    assert "row 2" in dialog.error_text()  # 1-based position of the -2.0 cell
    assert dataset.ops == ()  # the dataset the dialog validated against is untouched
    assert dialog.operation() is None

    # the user can correct the input and apply: the dialog stayed open and usable
    dialog.source_box.setCurrentText("y")
    assert dialog.target_edit.text() == "y_log"
    assert dialog.error_text() == ""
    apply_button(dialog).click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.operation() == TransformColumn("y", "y_log", "log")


def test_dialog_exclude_rows_accepts_indices_and_ranges(qtbot) -> None:
    dataset = direct_dataset(list(range(1, 11)), list(range(2, 12)))
    dialog = TransformDialog(dataset, x_column="x")
    qtbot.addWidget(dialog)

    dialog.operation_box.setCurrentIndex(dialog.operation_box.findData("exclude"))
    assert dialog.stack.currentIndex() == 1
    dialog.rows_edit.setText("2, 4-5")

    apply_button(dialog).click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.operation() == ExcludeRows((1, 3, 4))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "at least one row"),
        ("0", "numbered from 1"),
        ("11", "outside the table"),
        ("abc", "not a row number"),
        ("5-2", "not a valid row range"),
        ("3-", "not a row number"),
    ],
)
def test_dialog_exclude_rows_explains_bad_input(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_rows(text, 10)


def test_parse_rows_dedupes_and_sorts() -> None:
    assert parse_rows("5, 2, 4-5", 10) == (1, 3, 4)
    assert parse_rows("  3\t1 ", 3) == (0, 2)


def test_dialog_exclude_invalid_input_shows_inline_error(qtbot) -> None:
    dialog = TransformDialog(direct_dataset([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]))
    qtbot.addWidget(dialog)
    dialog.operation_box.setCurrentIndex(dialog.operation_box.findData("exclude"))
    dialog.rows_edit.setText("9")

    apply_button(dialog).click()

    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "outside the table" in dialog.error_text()


def test_dialog_rename_submits_and_refuses_a_taken_name(qtbot) -> None:
    dataset = direct_dataset([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])
    dialog = TransformDialog(dataset, x_column="x")
    qtbot.addWidget(dialog)

    dialog.operation_box.setCurrentIndex(dialog.operation_box.findData("rename"))
    assert dialog.stack.currentIndex() == 2
    assert dialog.rename_source_box.currentText() == "x"
    assert dialog.rename_edit.text() == "x"
    dialog.rename_edit.setText("time")
    apply_button(dialog).click()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.operation() == RenameColumn("x", "time")

    duplicate = TransformDialog(dataset, x_column="x")
    qtbot.addWidget(duplicate)
    duplicate.operation_box.setCurrentIndex(duplicate.operation_box.findData("rename"))
    duplicate.rename_edit.setText("y")
    apply_button(duplicate).click()
    assert duplicate.result() != QDialog.DialogCode.Accepted
    assert "already exists" in duplicate.error_text()


def test_dialog_suggests_a_free_target_name_and_keeps_a_user_typed_one(qtbot) -> None:
    dataset = Dataset(
        "points", pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0], "x_log": [0.0, 1.0]})
    )
    dialog = TransformDialog(dataset, x_column="x")
    qtbot.addWidget(dialog)

    assert dialog.target_edit.text() == "x_log_2"  # x_log already exists

    dialog.target_edit.setText("custom_name")
    dialog.function_box.setCurrentIndex(dialog.function_box.findData("sqrt"))
    assert dialog.target_edit.text() == "custom_name"  # a typed name is never overwritten


def test_dialog_operation_selector_switches_pages_and_clears_the_error(qtbot) -> None:
    dialog = TransformDialog(direct_dataset([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]))
    qtbot.addWidget(dialog)
    dialog.rows_edit.setText("")
    dialog.operation_box.setCurrentIndex(dialog.operation_box.findData("exclude"))
    apply_button(dialog).click()
    assert dialog.error_text()
    dialog.operation_box.setCurrentIndex(dialog.operation_box.findData("transform"))
    assert dialog.stack.currentIndex() == 0
    assert dialog.error_text() == ""


# -- the window: table, plot, selection, menus and fitting ---------------------------------------


def test_data_menu_and_context_menu_offer_transform_when_a_dataset_is_active(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.action_transform.isEnabled() is False

    data_menu = next(
        menu for menu in window.menuBar().findChildren(QMenu) if menu.title() == "&Data"
    )
    assert window.action_transform in data_menu.actions()
    assert window.action_transform.text() == "Transform dataset…"

    assert window.import_file(write_file("points.csv", GOOD_CSV))
    assert window.action_transform.isEnabled() is True
    entry_id = window.controller.project.datasets[0].id

    labels = [action.text() for action in window.dataset_context_menu(entry_id).actions()]
    assert labels == ["Transform…", "Rename…", "Remove"]

    window.action_undo.trigger()  # undo the import: no active dataset left
    assert window.action_transform.isEnabled() is False


def test_the_context_menu_transforms_the_clicked_dataset(
    make_window, qtbot, write_file, monkeypatch
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("a.csv", GOOD_CSV))
    first_id = window.controller.project.datasets[0].id
    assert window.import_file(write_file("b.csv", GOOD_CSV))  # b becomes active
    assert window.selection.active_id != first_id

    requested: list[str] = []
    monkeypatch.setattr(window, "open_transform_dialog", requested.append)
    menu = window.dataset_context_menu(first_id)
    next(action for action in menu.actions() if action.text() == "Transform…").trigger()
    assert requested == [first_id]


def test_the_transform_action_opens_the_dialog_and_applies_its_operation(
    make_window, qtbot, write_file, monkeypatch
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("points.csv", GOOD_CSV))
    entry_id = window.selection.active_id
    created: list[object] = []

    class FakeDialog:
        def __init__(self, dataset: Dataset, **_kwargs: object) -> None:
            self.dataset = dataset
            created.append(self)

        def exec(self) -> int:
            return 1

        def operation(self) -> TransformColumn:
            return TransformColumn("x", "x_sq", "square")

    monkeypatch.setattr(
        window,
        "make_transform_dialog",
        lambda dataset_id=None: FakeDialog(
            window.selection.dataset(entry_id if dataset_id is None else dataset_id)
        ),
    )
    window.action_transform.trigger()

    assert len(created) == 1
    dataset = window.controller.project.datasets[0].dataset
    assert dataset.ops == (TransformColumn("x", "x_sq", "square"),)
    xy = window.selection.xy()
    assert xy is not None and xy.x_name == "x_sq"
    np.testing.assert_allclose(xy.x, GOOD_X * GOOD_X)


def test_make_transform_dialog_uses_the_active_dataset_and_columns(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.make_transform_dialog() is None  # no active dataset
    assert window.import_file(write_file("points.csv", GOOD_CSV))
    dialog = window.make_transform_dialog()
    assert dialog is not None
    qtbot.addWidget(dialog)
    assert dialog.source_box.currentText() == "x"
    assert dialog.operation() is None


def test_transform_refreshes_selection_table_plot_and_undo_redo(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("points.csv", GOOD_CSV))
    entry_id = window.selection.active_id
    operation = TransformColumn("x", "x_sqrt", "sqrt")

    assert window.apply_dataset_transform(entry_id, operation) is True

    # the selection follows the source column into the new target column
    xy = window.selection.xy()
    assert xy is not None and xy.x_name == "x_sqrt" and xy.y_name == "y"
    np.testing.assert_allclose(xy.x, np.sqrt(GOOD_X))
    x_plot, _y_plot = window.plot_view.scatter_data()
    assert x_plot is not None
    np.testing.assert_allclose(x_plot, np.sqrt(GOOD_X))
    assert window.plot_view.axis_labels() == ("x_sqrt", "y")
    model = window.table_dock.view.model()
    assert model is not None
    assert model.headerData(0, Qt.Orientation.Horizontal) == "x_sqrt"
    assert model.data(model.index(3, 0)) == "2"  # sqrt(4) in the row with x = 4
    assert window.controller.is_dirty is True

    # undo restores the original data and the view falls back to the original columns
    window.action_undo.trigger()
    xy = window.selection.xy()
    assert xy is not None and xy.x_name == "x"
    np.testing.assert_allclose(xy.x, GOOD_X)
    model = window.table_dock.view.model()
    assert model is not None and model.headerData(0, Qt.Orientation.Horizontal) == "x"
    assert window.plot_view.axis_labels() == ("x", "y")
    assert window.controller.project.datasets[0].dataset.ops == ()

    # redo brings the transform and the chosen target column back
    window.action_redo.trigger()
    xy = window.selection.xy()
    assert xy is not None and xy.x_name == "x_sqrt"
    np.testing.assert_allclose(xy.x, np.sqrt(GOOD_X))
    model = window.table_dock.view.model()
    assert model is not None and model.headerData(0, Qt.Orientation.Horizontal) == "x_sqrt"


def test_rename_retargets_the_selection_and_exclude_rows_refreshes_the_table(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("points.csv", GOOD_CSV))
    entry_id = window.selection.active_id

    assert window.apply_dataset_transform(entry_id, RenameColumn("x", "time")) is True
    assert window.selection.xy() is not None
    assert window.selection.xy().x_name == "time"
    state = window.selection.state_for_project()
    assert state["datasets"][entry_id]["columns"] == ["time", "y", None]
    model = window.table_dock.view.model()
    assert model is not None and model.headerData(0, Qt.Orientation.Horizontal) == "time"

    assert window.apply_dataset_transform(entry_id, ExcludeRows((1, 2))) is True
    model = window.table_dock.view.model()
    assert model is not None
    # the excluded rows stay in the table but are masked in the included flag
    assert model.data(model.index(1, 3)) == "—"
    assert model.data(model.index(0, 3)) == "✓"
    xy = window.selection.xy()
    assert xy is not None and len(xy.x) == 3  # five rows minus two excluded


def test_a_refused_transform_through_the_window_leaves_state_and_shows_the_error(
    make_window, qtbot, write_file, messenger
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.import_file(write_file("nonpositive.csv", NONPOSITIVE_CSV))
    entry_id = window.selection.active_id
    xy_before = window.selection.xy()
    assert xy_before is not None
    x_before, y_before = window.plot_view.scatter_data()

    assert window.apply_dataset_transform(entry_id, TransformColumn("y", "log_y", "log")) is False

    assert window.controller.project.datasets[0].dataset.ops == ()
    assert len(messenger.errors) == 1
    assert "undefined" in messenger.errors[0][1]
    xy_after = window.selection.xy()
    assert xy_after is not None and xy_after.y_name == "y"
    np.testing.assert_allclose(xy_after.y, xy_before.y)
    x_after, y_after = window.plot_view.scatter_data()
    assert x_after is not None and x_before is not None
    np.testing.assert_allclose(x_after, x_before)
    assert y_after is not None and y_before is not None
    np.testing.assert_allclose(y_after, y_before)


def test_a_manual_fit_uses_the_transformed_dataset(make_window, qtbot, write_file) -> None:
    window = make_window()
    qtbot.addWidget(window)
    window.analysis.set_mode("manual")
    assert window.import_file(write_file("points.csv", GOOD_CSV))
    entry_id = window.selection.active_id
    assert window.apply_dataset_transform(entry_id, TransformColumn("x", "x_sqrt", "sqrt"))

    view = window.analysis_panel.manual_view
    view.select_model("polynomial")
    view.degree_spin.setValue(2)
    shown: list = []
    window.analysis.fit_finished.connect(lambda bundle, spec, meta: shown.append(bundle))
    view.run_fit()
    qtbot.waitUntil(lambda: bool(shown), timeout=30000)

    spec = window.analysis.current_spec
    assert spec is not None
    xy = window.selection.xy()
    assert xy is not None and xy.x_name == "x_sqrt"
    expected = fit_dataset(xy, spec)
    assert shown[-1].result.stats is not None and expected.result.stats is not None
    assert shown[-1].result.stats.sse == pytest.approx(expected.result.stats.sse)
