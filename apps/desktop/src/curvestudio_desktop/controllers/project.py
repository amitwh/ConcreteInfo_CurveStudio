"""ProjectController: the one owner of project state between the core and the widgets.

Holds the current :class:`~curvestudio.project.Project`, the dirty flag, a bounded
undo stack and the recent-files list (persisted via ``QSettings`` — configuration
storage, never telemetry). Uses QtCore only (signals, settings): no widget class
is imported here, so every operation is testable without a display. All engine
work goes through :mod:`curvestudio.workflow` and :mod:`curvestudio.project`;
every user-caused failure becomes a :class:`~curvestudio_desktop.controllers.providers.Messenger`
call, never a traceback.
"""

import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import QObject, QSettings, Signal

from curvestudio_desktop.controllers.providers import (
    ConfirmationProvider,
    Messenger,
    PathProvider,
    UnsavedAnswer,
)

if TYPE_CHECKING:
    from curvestudio.data import DataError, Operation
    from curvestudio.project import (
        Analysis,
        Project,
        ProjectDataset,
    )
    from curvestudio.workflow import ImportOutcome

IST = timezone(timedelta(hours=5, minutes=30), name="IST")
"""Every timestamp the app records carries the +05:30 offset (repo convention)."""

_UNDO_LIMIT = 100
_RECENT_KEY = "recent_projects"
_RECENT_SEPARATOR = "\n"  # path separators (``/``, ``\``) can never appear inside a path
_RECENT_LIMIT = 10
_SLUG_STRIP = re.compile(r"[^A-Za-z0-9_.-]+")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def ist_now() -> str:
    """The current moment as an ISO 8601 string with the +05:30 (IST) offset."""
    return datetime.now(IST).isoformat(timespec="seconds")


def new_empty_project(now: Callable[[], str] = ist_now) -> Project:
    """A clean untitled project, stamped with ``now()``."""
    from curvestudio.project import Project

    return Project(name="Untitled project", created_at=now())


def unique_id(name: str, taken: set[str]) -> str:
    """A safe archive id derived from a dataset ``name``, unique among ``taken``."""
    slug = _SLUG_STRIP.sub("-", name.strip()).strip("-._")
    if not slug or not _ID_PATTERN.match(slug):
        slug = "dataset"
    candidate, suffix = slug, 2
    while candidate in taken:
        candidate = f"{slug}_{suffix}"
        suffix += 1
    return candidate


def describe_operation(operation: Operation) -> str:
    """One-line past-tense wording for a recorded dataset operation (status bar, tests)."""
    from curvestudio.data import ExcludeRows, RenameColumn, TransformColumn

    if isinstance(operation, ExcludeRows):
        count = len(operation.rows)
        return f"Excluded {count} row{'s' if count != 1 else ''}"
    if isinstance(operation, RenameColumn):
        return f"Renamed column {operation.old} to {operation.new}"
    if isinstance(operation, TransformColumn):
        if operation.func == "affine":
            return (
                f"Applied affine ({operation.scale:g}·{operation.source}"
                f" + {operation.offset:g}) to {operation.target}"
            )
        return f"Applied {operation.func} to {operation.source} → {operation.target}"
    return "Transformed dataset"


def data_error_message(error: DataError) -> str:
    """A data-layer refusal in words, with 1-based row numbers when it names rows."""
    from curvestudio.messages import explain_error

    message = explain_error(error)
    rows: tuple[int, ...] = tuple(getattr(error, "rows", ()))
    if rows:
        shown = ", ".join(str(row + 1) for row in rows[:8])
        more = "" if len(rows) <= 8 else ", …"
        label = "row" if len(rows) == 1 else "rows"
        message = f"{message} ({label} {shown}{more})"
    return message


class ProjectController(QObject):
    """Owns the current project and every operation that changes it.

    Mutations (import, remove, rename, analysis store) rebuild the frozen ``Project``
    and push the previous state onto a bounded undo stack; undo/redo walk that history
    and the dirty flag is recomputed against the saved-state marker. Open/new reset the
    history, and save moves the marker: undo is for edits, not for file operations.
    """

    project_replaced = Signal()
    """A different project is current (new, open, undo of a structural change)."""

    datasets_changed = Signal()
    """Datasets were added or removed (the tree rebuilds; the active dataset may move)."""

    dataset_renamed = Signal(str)
    """A dataset was renamed: its id. A label update, not a structural change."""

    dataset_updated = Signal(str, object)
    """A dataset's data changed through a recorded operation: its id and the operation.

    Emitted after the project and dirty flag are updated, so listeners can refresh the
    table, plot and analysis views (and re-point the selection at a new target column).
    """

    dataset_imported = Signal(str, object)
    """A dataset was imported: its id and the :class:`ImportOutcome` that produced it.

    Emitted before :attr:`datasets_changed` so listeners can store per-dataset state
    (column choices, issues) before the tree rebuild highlights the new dataset.
    """

    analyses_changed = Signal()
    """An analysis was added or replaced (Auto-fit run, fit). The tree rebuilds its rows."""

    dirty_changed = Signal(bool)
    recent_files_changed = Signal()
    undo_available_changed = Signal(bool)
    redo_available_changed = Signal(bool)
    status_message = Signal(str)

    def __init__(
        self,
        *,
        confirmation: ConfirmationProvider,
        paths: PathProvider,
        messenger: Messenger,
        settings: QSettings | None = None,
        now: Callable[[], str] = ist_now,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._confirmation = confirmation
        self._paths = paths
        self._messenger = messenger
        self._settings = settings if settings is not None else QSettings()
        self._now = now
        # The empty project costs the whole fitting-stack import (the ``Project`` model's
        # fields pull it in), so it is materialised on first touch instead of here: a
        # window being built never waits for it (see ``curvestudio_desktop.model_library``).
        self._project: Project | None = None
        self._path: Path | None = None
        self._dirty = False
        self._undo_stack: list[tuple[Project, int]] = []
        self._redo_stack: list[tuple[Project, int]] = []
        self._state_id = 0
        self._saved_state_id = 0
        self._next_state_id = 1
        self._replaying_history = False
        self._state_provider: Callable[[], dict[str, Any]] | None = None

    def set_state_provider(self, provider: Callable[[], dict[str, Any]] | None) -> None:
        """Register the desktop UI state merged into ``plot_settings`` on every save.

        The provider returns the ``{"datasets": ...}`` blob stored under
        ``plot_settings["desktop"]`` (see :class:`SelectionController`); ``None``
        disables persistence. Called once per save, on the saving thread.
        """
        self._state_provider = provider

    # -- state ------------------------------------------------------------------------------

    @property
    def has_project(self) -> bool:
        """Whether a project object has been loaded or created yet (avoids eager import)."""
        return self._project is not None

    @property
    def project(self) -> Project:
        return self._ensure_project()

    def _ensure_project(self) -> Project:
        """The current project, creating the empty one on first touch.

        Between construction and the first touch the project is ``None`` — only a window
        mid-build sees that; by the time anything asks (a refresh, a save, a mutation)
        the model library has loaded and the import the creation pays is warm.
        """
        if self._project is None:
            self._project = new_empty_project(self._now)
        assert self._project is not None
        return self._project

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    @property
    def replaying_history(self) -> bool:
        """Whether the current ``project_replaced`` emission is an undo/redo replay."""
        return self._replaying_history

    @property
    def confirmation(self) -> ConfirmationProvider:
        return self._confirmation

    @property
    def paths(self) -> PathProvider:
        return self._paths

    @property
    def messenger(self) -> Messenger:
        return self._messenger

    # -- project lifecycle ------------------------------------------------------------------

    def new_project(self) -> bool:
        """Start a clean project. Returns ``False`` when the user cancelled."""
        if not self._confirm_discard("starting a new project"):
            return False
        self._project = new_empty_project(self._now)
        self._path = None
        self._reset_history()
        self._set_dirty(False)
        self.project_replaced.emit()
        self.status_message.emit("New project created")
        return True

    def open_project(self, path: Path | None = None) -> bool:
        """Open a ``.cstudio`` file. Returns ``False`` on cancel or failure.

        The file is loaded *before* anything is discarded, so a broken archive can
        never destroy unsaved work. The synchronous path; the UI wraps
        :meth:`load_only` / :meth:`adopt_opened` around a background thread.
        """
        if path is None:
            path = self._paths.choose_open_path()
            if path is None:
                return False
        from curvestudio.project import ProjectError

        try:
            project = self.load_only(path)
        except ProjectError as exc:
            self._messenger.show_error("Cannot open project", str(exc))
            return False
        return self.adopt_opened(project, path)

    def load_only(self, path: Path) -> Project:
        """Read and validate a ``.cstudio`` file without touching any state.

        The heavy half of opening (zip + JSON + dataset parsing) — pure, so it can
        run off the GUI thread. Raises :class:`~curvestudio.project.ProjectError`.
        """
        from curvestudio.project import load_project

        return load_project(path)

    def adopt_opened(self, project: Project, path: Path) -> bool:
        """Make an already-loaded project current. Returns ``False`` on cancel.

        The GUI half of opening: confirm discarding unsaved work (the loaded
        project is ready, so a refusal costs nothing), then swap state and emit.
        """
        if not self._confirm_discard(f"opening {path.name}"):
            return False
        self._project = project
        self._path = path
        self._reset_history()
        self._set_dirty(False)
        self._touch_recent(path)
        self.project_replaced.emit()
        self.status_message.emit(f"Opened {path.name}")
        return True

    def save(self) -> bool:
        """Save to the current path (asking for one when there is none yet)."""
        if self._path is None:
            return self.save_as()
        return self._save_to(self._path)

    def save_as(self) -> bool:
        """Choose a target and save there. Returns ``False`` when cancelled or failed."""
        self._ensure_project()
        assert self._project is not None
        suggested = self._path.name if self._path else f"{self._project.name}.cstudio"
        target = self._paths.choose_save_path(suggested)
        if target is None:
            return False
        if target.suffix.lower() != ".cstudio":
            target = target.with_suffix(".cstudio")
        if not self._save_to(target):
            return False
        self._path = target
        return True

    def _save_to(self, target: Path) -> bool:
        from curvestudio.project import ProjectError

        try:
            project = self.write_only(target)
        except ProjectError as exc:
            self._messenger.show_error("Cannot save project", str(exc))
            return False
        self.commit_save(project, target)
        return True

    def write_only(self, target: Path) -> Project:
        """Serialize and write the project (with UI state) to ``target``.

        The heavy half of saving — pure, so it can run off the GUI thread. Raises
        :class:`~curvestudio.project.ProjectError`; the project stays dirty until
        :meth:`commit_save` runs.
        """
        from curvestudio.project import save_project

        project = self._project_with_ui_state()
        save_project(project, target)  # atomic write inside the core
        return project

    def commit_save(self, project: Project, target: Path) -> None:
        """The GUI half of saving: adopt the written state and path, clear dirty."""
        self._project = project  # the merged state is the new in-memory truth
        self._path = target
        self._saved_state_id = self._state_id
        self._sync_dirty()
        self._touch_recent(target)
        self.status_message.emit(f"Saved {target.name}")

    def _project_with_ui_state(self) -> Project:
        """The current project with the desktop blob refreshed in ``plot_settings``."""
        if self._state_provider is None:
            return self._ensure_project()
        self._ensure_project()
        assert self._project is not None
        merged = dict(self._project.plot_settings)
        merged["desktop"] = self._state_provider()
        return self._rebuilt(plot_settings=merged)

    def maybe_quit(self) -> bool:
        """The close-event gate: True when the window may close."""
        return self._confirm_discard("quitting")

    # -- datasets ---------------------------------------------------------------------------

    def import_dataset_file(
        self,
        path: Path,
        *,
        x_column: str | None = None,
        y_column: str | None = None,
        weight_column: str | None = None,
    ) -> bool:
        """Import a data file and add its dataset to the project."""
        from curvestudio.workflow import WorkflowError, import_dataset

        try:
            outcome = import_dataset(
                path, path.name, x_column=x_column, y_column=y_column, weight_column=weight_column
            )
        except WorkflowError as exc:
            self._messenger.show_error("Cannot import data", str(exc))
            return False
        return self.add_imported(outcome) is not None

    def import_dataset_bytes(
        self,
        raw: bytes,
        filename: str,
        *,
        x_column: str | None = None,
        y_column: str | None = None,
        weight_column: str | None = None,
    ) -> bool:
        """Import pasted text (named ``filename``) and add its dataset to the project."""
        from curvestudio.workflow import WorkflowError, import_dataset

        try:
            outcome = import_dataset(
                raw, filename, x_column=x_column, y_column=y_column, weight_column=weight_column
            )
        except WorkflowError as exc:
            self._messenger.show_error("Cannot import data", str(exc))
            return False
        return self.add_imported(outcome) is not None

    def add_imported(self, outcome: ImportOutcome) -> str | None:
        """Add an import outcome's dataset; returns its id, or ``None`` when refused.

        Refused (and reported via the messenger) when the data still has error-level
        issues or no usable x/y columns — the import dialog normally prevents that,
        but the controller must stay safe on its own.
        """
        self._ensure_project()
        from curvestudio.project import ProjectDataset

        errors = [issue for issue in outcome.issues if issue.severity == "error"]
        if errors or outcome.xy is None:
            lines = [f"{issue.code}: {issue.message}" for issue in errors]
            if not lines:
                lines = ["the data has no usable x and y columns"]
            self._messenger.show_error("Cannot import data", "\n".join(lines))
            return None
        assert self._project is not None
        dataset_id = unique_id(outcome.dataset.name, {entry.id for entry in self._project.datasets})
        self._push_undo()
        self._project = self._rebuilt(
            datasets=(
                *self._project.datasets,
                ProjectDataset(id=dataset_id, name=outcome.dataset.name, dataset=outcome.dataset),
            )
        )
        self._sync_dirty()
        self.dataset_imported.emit(dataset_id, outcome)
        self.datasets_changed.emit()
        self.status_message.emit(
            f"Imported {len(outcome.xy.x):,} points into {outcome.dataset.name}"
        )
        return dataset_id

    def remove_dataset(self, dataset_id: str) -> bool:
        entry = self._find(dataset_id)
        if entry is None:
            return False
        assert self._project is not None  # _find materialised it
        self._push_undo()
        kept_analyses = tuple(
            analysis for analysis in self._project.analyses if analysis.dataset_id != dataset_id
        )
        self._project = self._rebuilt(
            datasets=tuple(e for e in self._project.datasets if e.id != dataset_id),
            analyses=kept_analyses,
        )
        self._sync_dirty()
        self.datasets_changed.emit()
        self.status_message.emit(f"Removed dataset {entry.name}")
        return True

    def rename_dataset(self, dataset_id: str, new_name: str) -> bool:
        entry = self._find(dataset_id)
        if entry is None:
            return False
        name = new_name.strip()
        if not name:
            self._messenger.show_error(
                "Cannot rename dataset", "The name cannot be empty or only spaces"
            )
            return False
        assert self._project is not None  # _find materialised it
        self._push_undo()
        datasets = tuple(
            entry.model_copy(update={"name": name}) if e.id == dataset_id else e
            for e in self._project.datasets
        )
        self._project = self._rebuilt(datasets=datasets)
        self._sync_dirty()
        self.dataset_renamed.emit(dataset_id)
        self.status_message.emit(f"Renamed dataset to {name}")
        return True

    def apply_dataset_operation(self, dataset_id: str, operation: Operation) -> bool:
        """Apply one core data operation to a dataset as a recorded, undoable edit.

        The dataset is rebuilt with the operation appended to its reversible log, so the
        saved ``.cstudio`` carries the step and undo/redo walk it like any other edit.
        An operation the data layer refuses — a domain error (log of a non-positive
        value), a duplicate target column, an unknown source — is reported through the
        messenger and leaves the project, its dirty flag and the undo stack untouched.
        """
        entry = self._find(dataset_id)
        if entry is None:
            return False
        from curvestudio.data import DataError

        try:
            updated = entry.dataset.with_op(operation)
        except DataError as exc:
            self._messenger.show_error("Cannot transform dataset", data_error_message(exc))
            return False
        assert self._project is not None  # _find materialised it
        self._push_undo()
        datasets = tuple(
            entry.model_copy(update={"dataset": updated}) if e.id == dataset_id else e
            for e in self._project.datasets
        )
        self._project = self._rebuilt(datasets=datasets)
        self._sync_dirty()
        self.dataset_updated.emit(dataset_id, operation)
        self.status_message.emit(f"{describe_operation(operation)} in {entry.name}")
        return True

    # -- analyses ---------------------------------------------------------------------------

    def add_or_replace_analysis(self, analysis: Analysis) -> None:
        """Add ``analysis`` to the project, replacing any earlier entry with the same id.

        An Auto-fit run for a dataset replaces that dataset's stored run (the latest is
        what "Run again" and the tree show); an opened row replaces the entry it opened.
        Records undo and marks the project dirty, like every other edit.
        """
        self._ensure_project()
        assert self._project is not None
        kept = tuple(entry for entry in self._project.analyses if entry.id != analysis.id)
        self._push_undo()
        self._project = self._rebuilt(analyses=(*kept, analysis))
        self._sync_dirty()
        self.analyses_changed.emit()

    # -- undo -------------------------------------------------------------------------------

    def undo(self) -> bool:
        """Restore the state before the last edit. Returns ``False`` at the stack bottom."""
        if not self._undo_stack:
            return False
        self._ensure_project()
        assert self._project is not None
        project, state_id = self._undo_stack.pop()
        self._redo_stack.append((self._project, self._state_id))
        self._project = project
        self._state_id = state_id
        self._emit_history_available()
        self._sync_dirty()
        self._emit_history_replay()
        self.status_message.emit("Undid the last change")
        return True

    def redo(self) -> bool:
        """Re-apply the last undone edit. Returns ``False`` when there is none."""
        if not self._redo_stack:
            return False
        self._ensure_project()
        assert self._project is not None
        project, state_id = self._redo_stack.pop()
        self._undo_stack.append((self._project, self._state_id))
        if len(self._undo_stack) > _UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._project = project
        self._state_id = state_id
        self._emit_history_available()
        self._sync_dirty()
        self._emit_history_replay()
        self.status_message.emit("Redid the last undone change")
        return True

    # -- recent files -----------------------------------------------------------------------

    def stored_recent_files(self) -> list[Path]:
        """The stored recent project paths, newest first, without touching the disk.

        Reading the settings is cheap; checking that each file still exists is not — a
        project on a disconnected network share or a sleeping drive can block for seconds.
        The window lists these at once and asks :meth:`recent_files` on a worker thread to
        prune the list.
        """
        stored = self._settings.value(_RECENT_KEY, "")
        if not isinstance(stored, str):
            stored = str(stored)
        paths = [Path(part) for part in stored.split(_RECENT_SEPARATOR) if part]
        return paths[:_RECENT_LIMIT]

    def recent_files(self) -> list[Path]:
        """Up to ten most-recent project paths that still exist on disk.

        Touches every path, so only a worker thread may call it while a window is up.
        """
        return [path for path in self.stored_recent_files() if path.is_file()]

    def _touch_recent(self, path: Path) -> None:
        stored = self._settings.value(_RECENT_KEY, "")
        if not isinstance(stored, str):
            stored = str(stored)
        existing = [part for part in stored.split(_RECENT_SEPARATOR) if part]
        entries = [str(path), *(part for part in existing if part != str(path))]
        self._settings.setValue(_RECENT_KEY, _RECENT_SEPARATOR.join(entries[:_RECENT_LIMIT]))
        self._settings.sync()
        self.recent_files_changed.emit()

    # -- internals --------------------------------------------------------------------------

    def _find(self, dataset_id: str) -> ProjectDataset | None:
        self._ensure_project()
        assert self._project is not None
        for entry in self._project.datasets:
            if entry.id == dataset_id:
                return entry
        return None

    def _rebuilt(
        self,
        *,
        datasets: tuple[ProjectDataset, ...] | None = None,
        analyses: tuple[Analysis, ...] | None = None,
        plot_settings: dict[str, Any] | None = None,
    ) -> Project:
        """A fresh validated Project (model_copy would skip the cross-field validators)."""
        self._ensure_project()
        assert self._project is not None
        from curvestudio.project import Project

        return Project(
            name=self._project.name,
            created_at=self._project.created_at,
            datasets=self._project.datasets if datasets is None else datasets,
            analyses=self._project.analyses if analyses is None else analyses,
            plot_settings=self._project.plot_settings if plot_settings is None else plot_settings,
        )

    def _push_undo(self) -> None:
        self._ensure_project()
        assert self._project is not None
        self._undo_stack.append((self._project, self._state_id))
        if len(self._undo_stack) > _UNDO_LIMIT:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._state_id = self._next_state_id
        self._next_state_id += 1
        self._emit_history_available()

    def _reset_history(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._state_id = 0
        self._saved_state_id = 0
        self._next_state_id = 1
        self._emit_history_available()

    def _emit_history_replay(self) -> None:
        """Announce a restored state; listeners refresh without starting new analyses."""
        self._replaying_history = True
        try:
            self.project_replaced.emit()
            self.datasets_changed.emit()
        finally:
            self._replaying_history = False

    def _emit_history_available(self) -> None:
        self.undo_available_changed.emit(bool(self._undo_stack))
        self.redo_available_changed.emit(bool(self._redo_stack))

    def _sync_dirty(self) -> None:
        self._set_dirty(self._state_id != self._saved_state_id)

    def _set_dirty(self, value: bool) -> None:
        if self._dirty != value:
            self._dirty = value
            self.dirty_changed.emit(value)

    def _confirm_discard(self, action: str) -> bool:
        if not self._dirty:
            return True
        answer = self._confirmation.confirm_unsaved_changes(action)
        if answer is UnsavedAnswer.CANCEL:
            return False
        if answer is UnsavedAnswer.SAVE:
            return self.save()
        return True
