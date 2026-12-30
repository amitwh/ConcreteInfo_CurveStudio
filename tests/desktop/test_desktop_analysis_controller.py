"""AnalysisController regressions: superseded Auto-fit errors and per-dataset xy."""

from desktop_data import GOOD_CSV

from curvestudio_desktop.controllers.analysis import AnalysisController
from curvestudio_desktop.controllers.selection import SelectionController


class PausedRunner:
    """Records submitted jobs and their callbacks; the test invokes them by hand."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, tuple[object, ...], dict[str, object]]] = []

    def submit(self, fn: object, *args: object, **kwargs: object) -> object:
        self.calls.append((fn, args, kwargs))
        return object()


def _analysis(controller, write_file):
    assert controller.import_dataset_file(write_file("points.csv", GOOD_CSV))
    selection = SelectionController()
    selection.set_project(controller.project)
    dataset_id = selection.active_id
    assert dataset_id is not None
    runner = PausedRunner()
    return AnalysisController(controller, selection, jobs=runner), runner, selection, dataset_id


def test_a_superseded_autofit_failure_does_not_clear_the_current_run(
    controller, write_file
) -> None:
    analysis, runner, _selection, dataset_id = _analysis(controller, write_file)
    failed: list[str] = []
    analysis.autofit_failed.connect(failed.append)

    analysis.run_autofit(dataset_id)
    first_error = runner.calls[0][2]["on_error"]
    first_cancel = analysis._cancel
    assert analysis.is_autofit_running()

    analysis.run_autofit(dataset_id)
    second_error = runner.calls[1][2]["on_error"]
    second_cancel = analysis._cancel
    assert second_cancel is not first_cancel

    assert callable(first_error)
    first_error(RuntimeError("late failure"))
    assert analysis.is_autofit_running()  # the newer run is still in flight
    assert analysis.running_dataset == dataset_id
    assert analysis._cancel is second_cancel
    assert failed == []

    assert callable(second_error)
    second_error(ValueError("current failure"))
    assert not analysis.is_autofit_running()
    assert analysis.running_dataset is None
    assert len(failed) == 1 and "current failure" in failed[0]


def test_xy_for_a_non_active_dataset_uses_that_datasets_data_and_columns(
    controller, write_file
) -> None:
    first_csv = "a,b\n1,10\n2,20\n3,30\n"
    second_csv = "u,v\n100,1000\n200,2000\n300,3000\n"
    assert controller.import_dataset_file(write_file("first.csv", first_csv))
    assert controller.import_dataset_file(write_file("second.csv", second_csv))
    first_id, second_id = (entry.id for entry in controller.project.datasets)

    selection = SelectionController()
    selection.set_project(controller.project)
    selection.set_active(second_id)
    analysis = AnalysisController(controller, selection, jobs=PausedRunner())

    xy = analysis._xy_for(first_id)
    assert xy is not None
    assert (xy.x_name, xy.y_name) == ("a", "b")
    assert list(xy.x) == [1.0, 2.0, 3.0]
    assert list(xy.y) == [10.0, 20.0, 30.0]
    assert analysis._xy_for("missing") is None
