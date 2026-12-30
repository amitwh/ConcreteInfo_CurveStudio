"""Undo/redo across the window: actions, shortcuts and full-state refresh."""

from desktop_data import GOOD_CSV
from test_desktop_autofit_run import NOISY_QUADRATIC, TINY, wait_stored


def test_undo_and_redo_actions_have_shortcuts_and_enablement(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    assert window.action_undo.shortcut().toString() == "Ctrl+Z"
    assert window.action_redo.shortcut().toString() == "Ctrl+Shift+Z"
    assert "Ctrl+Y" in [shortcut.toString() for shortcut in window.action_redo.shortcuts()]
    assert not window.action_undo.isEnabled()
    assert not window.action_redo.isEnabled()

    assert window.import_file(write_file("points.csv", GOOD_CSV))
    assert window.action_undo.isEnabled()
    assert not window.action_redo.isEnabled()
    window.action_undo.trigger()
    assert not window.action_undo.isEnabled()
    assert window.action_redo.isEnabled()
    window.action_redo.trigger()
    assert window.action_undo.isEnabled()
    assert not window.action_redo.isEnabled()


def test_undo_refreshes_tree_ranking_plot_and_summary_and_redo_restores(
    make_window, qtbot, write_file
) -> None:
    window = make_window()
    qtbot.addWidget(window)
    window.analysis.set_mode("autofit")
    window.analysis_panel.autofit_view.set_config(TINY)
    assert window.import_file(write_file("quad.csv", NOISY_QUADRATIC))
    dataset_id = window.selection.active_id
    result = wait_stored(qtbot, window, dataset_id)
    assert result is not None
    view = window.analysis_panel.autofit_view
    assert view.table.rows()
    ranked = [row.model_id for row in view.table.rows()]
    top = result.ranked[0]
    if top.model_id in result.curves:
        assert window.plot_view.fit_curve_data() is not None
    assert window.project_tree.dataset_items()[0].childCount() == 1

    # Undoing in Auto-fit mode restores the cleared state; it never starts a fresh run.
    assert window.action_undo.trigger() is None  # the action triggers the controller
    assert window.controller.project.analyses == ()
    assert not view.table.rows()
    assert not window.analysis.is_autofit_running()
    assert window.plot_view.fit_curve_data() is None
    assert window.project_tree.dataset_items()[0].childCount() == 0
    assert window.analysis_panel.summary.hint_visible()
    assert window.analysis.current_bundle is None
    assert window.action_redo.isEnabled()

    assert window.action_redo.trigger() is None
    assert [row.model_id for row in view.table.rows()] == ranked
    assert window.project_tree.dataset_items()[0].childCount() == 1
