"""StatsView: the Statistics page — pick a tool, give it its columns, run it, read it.

The page is a vertical splitter: the form above and the tool's result below. The form is
built from the catalogue, never from a hard-coded list: the picker groups every tool under
its family's title, and choosing one builds a control per request field by the field's kind
— a combo of the dataset's number columns, a combo of all its columns for a group (blank
when the group is optional), a check list for several columns (at most twenty), or an
option's spin box, check box or combo by the option's schema, its default already set. A
column field's label is its plain question ("Which column holds the values to analyse?"),
and each choice says what the column holds and what a group would split it into; the
fields' descriptions are the controls' tool tips. Under the summary, a preview line names
the columns the form currently holds, so a person can read the request back at a glance.

The page computes nothing. Run submits :func:`stats_jobs.run_selected` to the runner the
dock gives it (the analysis controller's) with exactly the names and options the form holds,
so the tool runs off the GUI thread and every number is ``run_tool``'s. A refusal is shown
in the tool's own code and words, and the previous result stays on screen. A result fills
:class:`StatsResultView` and its plots become a chooser: one plot at a time, the chosen one
announced through :attr:`plot_selected`, so the window can draw it on the main chart.

With no dataset selected, a tool that needs data cannot run: the form says so and Run stays
disabled; a tool that needs no data still runs. Choosing another dataset clears the shown
result — it described the old one — and rebuilds the form's column choices.
"""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from curvestudio_desktop.controllers.selection import SelectionController

if TYPE_CHECKING:
    from curvestudio.data import Dataset
    from curvestudio.tools.stats import Plot, ToolInfo, ToolResult
    from curvestudio.tools.stats.registry import RequestField
from curvestudio_desktop.jobs import JobHandle, JobRunner
from curvestudio_desktop.views.searchable_combo import SearchableComboBox
from curvestudio_desktop.views.stats_result_view import StatsResultView


def _exports() -> Any:
    """The export bodies, imported on first use (the reporting stack is not launch cost)."""
    from curvestudio_desktop.controllers import exports

    return exports


def _stats_jobs() -> Any:
    """The statistics job bodies, imported on first use (they pull the tools stack)."""
    from curvestudio_desktop.controllers import stats_jobs

    return stats_jobs


UNSET_TEXT = "not given"
"""A nullable option's spin box reads this at its minimum: the option is left out."""
RUN_TEXT = "Run"
RUNNING_TEXT = "Running…"
MISSING_TOOL = "Pick a tool to run."
LIBRARY_LOADING = "The tool list is still loading; try again in a moment."
NEEDS_DATASET = "Select a dataset to run this tool."
CHECKED_COLUMNS_MAX = 20
"""The most columns the several-column check list offers."""
_UNSET_INT = -(2**31)
_UNSET_NUMBER = -1e12
_CHECK_LIST_HEIGHT = 160


@dataclass(frozen=True)
class _Control:
    """One field's control and how its value is read back."""

    field: RequestField
    widget: QWidget
    read: Callable[[], Any]


@dataclass(frozen=True)
class _ColumnProfile:
    """What a column holds, as its choices describe it: its kind and its blank cells."""

    kind: str
    """``numeric`` or ``text``, by dtype kind (the selection's own rule)."""
    missing: int
    """How many cells are blank."""


def column_profiles(dataset: Dataset | None) -> dict[str, _ColumnProfile]:
    """Each column's kind and blank-cell count, read once when the form is rebuilt."""
    if dataset is None:
        return {}
    frame = dataset.table()
    profiles: dict[str, _ColumnProfile] = {}
    for name in frame.columns:
        series = frame[name]
        kind = "numeric" if str(series.dtype.kind) in "ifu" else "text"
        profiles[str(name)] = _ColumnProfile(kind=kind, missing=int(series.isna().sum()))
    return profiles


def group_level_counts(dataset: Dataset | None) -> dict[str, int]:
    """How many distinct labels each column would give, by the dataset's own group rule."""
    if dataset is None:
        return {}
    from curvestudio.data import group_labels

    frame = dataset.table()
    active = dataset.active_mask()
    return {
        str(name): len(set(group_labels(frame[name].to_numpy(dtype=object)[active])[0].tolist()))
        for name in frame.columns
    }


def _described_name(name: str, profile: _ColumnProfile) -> str:
    """A column choice reads ``name — numeric``, with its blank cells when it has any."""
    text = f"{name} — {profile.kind}"
    if profile.missing:
        text += f", {profile.missing} missing"
    return text


def _described_group(name: str, profile: _ColumnProfile, levels: int) -> str:
    """A group choice also says how many groups the column splits the rows into."""
    text = f"{name} — {profile.kind}"
    if levels:
        text += f" ({levels} group{'' if levels == 1 else 's'})"
    if profile.missing:
        text += f", {profile.missing} missing"
    return text


def _joined_names(names: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``: the columns as one person would read them."""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{', '.join(names[:-1])} and {names[-1]}"


def _option_schema(field: RequestField) -> tuple[Mapping[str, Any], bool]:
    """The option's own schema, and whether a union with ``null`` lets it be left unset."""
    schema: Mapping[str, Any] = field.option_schema or {}
    members = schema.get("anyOf")
    if isinstance(members, list):
        remaining = [member for member in members if member != {"type": "null"}]
        if len(remaining) == 1 and isinstance(remaining[0], dict):
            return remaining[0], len(remaining) != len(members)
    return schema, False


def _text_control(core: Mapping[str, Any], default: Any) -> tuple[QWidget, Callable[[], Any]]:
    """A free string or a list option: an editable combo, blank meaning 'not given'."""
    combo = QComboBox()
    combo.setEditable(True)
    combo.addItem("", None)
    if default not in (None, "", (), []):
        combo.setEditText(str(default))
    if core.get("type") != "array":
        return combo, lambda: combo.currentText().strip() or None

    items = core.get("items")
    if isinstance(items, dict) and items.get("type") == "string":

        def read_names() -> list[str] | None:
            parts = [part.strip() for part in combo.currentText().split(",")]
            return [part for part in parts if part] or None

        return combo, read_names

    def read_list() -> Any:
        text = combo.currentText().strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError:
            return text  # the request builder refuses it, in its own words

    return combo, read_list


def _option_control(field: RequestField) -> tuple[QWidget, Callable[[], Any]]:
    """The control an option's schema calls for, with its default already set."""
    core, nullable = _option_schema(field)
    schema: Mapping[str, Any] = field.option_schema or {}
    default = schema.get("default", core.get("default"))
    kind = core.get("type")
    if kind == "boolean":
        box = QCheckBox()
        box.setChecked(bool(default))
        return box, box.isChecked
    if kind == "integer":
        spin = QSpinBox()
        spin.setRange(_UNSET_INT, 2**31 - 1)
        if nullable:
            spin.setSpecialValueText(UNSET_TEXT)
            spin.setValue(_UNSET_INT if default is None else int(default))
            return spin, lambda: None if spin.value() == _UNSET_INT else spin.value()
        spin.setValue(int(default if default is not None else 0))
        return spin, spin.value
    if kind == "number":
        number_spin = QDoubleSpinBox()
        number_spin.setDecimals(6)
        number_spin.setRange(_UNSET_NUMBER, 1e12)
        if nullable:
            number_spin.setSpecialValueText(UNSET_TEXT)
            number_spin.setValue(_UNSET_NUMBER if default is None else float(default))
            return number_spin, (
                lambda: None if number_spin.value() == _UNSET_NUMBER else number_spin.value()
            )
        number_spin.setValue(float(default if default is not None else 0.0))
        return number_spin, number_spin.value
    values = core.get("enum")
    if kind == "string" and values:
        combo = QComboBox()
        combo.addItems([str(value) for value in values])
        index = combo.findText(str(default)) if default is not None else -1
        combo.setCurrentIndex(index if index >= 0 else 0)
        return combo, combo.currentText
    return _text_control(core, default)


def _control_for(
    field: RequestField,
    profiles: Mapping[str, _ColumnProfile],
    group_levels: Mapping[str, int],
) -> tuple[QWidget, Callable[[], Any]]:
    """The control a field's kind calls for, described from the dataset's columns."""
    numeric = [name for name, profile in profiles.items() if profile.kind == "numeric"]
    if field.kind == "column":
        combo = QComboBox()
        for name in numeric:
            combo.addItem(_described_name(name, profiles[name]), name)
        return combo, combo.currentData
    if field.kind == "group":
        combo = QComboBox()
        if not field.required:
            combo.addItem("", None)
        for name, profile in profiles.items():
            combo.addItem(_described_group(name, profile, group_levels.get(name, 0)), name)
        return combo, combo.currentData
    if field.kind == "columns":
        listing = QListWidget()
        listing.setMaximumHeight(_CHECK_LIST_HEIGHT)
        for name in numeric[:CHECKED_COLUMNS_MAX]:
            item = QListWidgetItem(_described_name(name, profiles[name]))
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Unchecked)
            listing.addItem(item)

        def read_columns() -> list[str] | None:
            chosen = [
                str(listing.item(row).data(Qt.ItemDataRole.UserRole))
                for row in range(listing.count())
                if listing.item(row).checkState() == Qt.CheckState.Checked
            ]
            return chosen or None

        return listing, read_columns
    return _option_control(field)


class StatsView(QWidget):
    """The Statistics page: a tool's form above, its result below, and its plots a chooser."""

    result_ready = Signal(object)
    """A tool returned (or a stored result was shown): its
    :class:`~curvestudio.tools.stats.ToolResult`."""

    run_finished = Signal(str, str, object, object)
    """A tool the page ran just returned: ``(dataset_id, tool, choices, result)``.

    Emitted only for a fresh run — not when a stored result is shown again — so the window
    can keep it in the project exactly once."""

    plot_selected = Signal(object, int)
    """A plot of the shown result was chosen: ``(plots, index)``."""

    def __init__(
        self,
        selection: SelectionController,
        *,
        jobs: JobRunner | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("statsView")
        self._selection = selection
        self._jobs = jobs if jobs is not None else JobRunner(self)
        self._infos: dict[str, ToolInfo] = {}
        self._controls: dict[str, _Control] = {}
        self._plots: tuple[Plot, ...] = ()
        self._running = False
        self._run_dataset: str | None = None
        self._run_tool: str | None = None
        self._run_choices: dict[str, Any] = {}
        self._run_handle: JobHandle | None = None
        self._run_serial = 0
        self._message: str | None = None
        self._shown_result: ToolResult | None = None
        self._shown_dataset: str | None = None
        self._shown_choices: dict[str, Any] = {}
        self._exporting = False

        self.tool_picker = SearchableComboBox()
        self.tool_picker.setObjectName("statsToolPicker")
        self.tool_summary = QLabel("")
        self.tool_summary.setObjectName("statsToolSummary")
        self.tool_summary.setWordWrap(True)
        self.tool_preview = QLabel("")
        self.tool_preview.setObjectName("statsToolPreview")
        self.tool_preview.setAccessibleName("What this will do")
        self.run_button = QPushButton(RUN_TEXT)
        self.run_button.setObjectName("statsRunButton")
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setObjectName("statsCancelButton")
        self.cancel_button.setToolTip("Stop the running statistics tool")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self._cancel_run)
        self.status_label = QLabel("")
        self.status_label.setObjectName("statsStatusLabel")
        self.status_label.setWordWrap(True)
        self._fields = QFormLayout()
        self._fields.setContentsMargins(0, 0, 0, 0)
        fields_host = QWidget()
        fields_host.setLayout(self._fields)
        form = QWidget()
        form_layout = QVBoxLayout(form)
        form_layout.setContentsMargins(6, 6, 6, 6)
        form_layout.setSpacing(6)
        form_layout.addWidget(QLabel("Tool"))
        form_layout.addWidget(self.tool_picker)
        form_layout.addWidget(self.tool_summary)
        form_layout.addWidget(self.tool_preview)
        form_layout.addWidget(fields_host)
        run_row = QHBoxLayout()
        run_row.addWidget(self.run_button)
        run_row.addWidget(self.cancel_button)
        form_layout.addLayout(run_row)
        form_layout.addWidget(self.status_label)
        form_layout.addStretch(1)
        form_scroll = QScrollArea()
        form_scroll.setObjectName("statsFormArea")
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QFrame.Shape.NoFrame)
        form_scroll.setWidget(form)

        self.plot_picker = QComboBox()
        self.plot_picker.setObjectName("statsPlotPicker")
        self.plot_picker.hide()
        self.export_button = QPushButton("Export PDF")
        self.export_button.setObjectName("statsExportButton")
        self.export_button.setToolTip("Save this result as the standard PDF report.")
        self.export_button.setEnabled(False)
        self.result_view = StatsResultView()
        result_panel = QWidget()
        result_layout = QVBoxLayout(result_panel)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.setSpacing(4)
        result_layout.addWidget(self.plot_picker)
        export_row = QHBoxLayout()
        export_row.addStretch(1)
        export_row.addWidget(self.export_button)
        result_layout.addLayout(export_row)
        result_layout.addWidget(self.result_view, stretch=1)

        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setObjectName("statsSplitter")
        self.splitter.addWidget(form_scroll)
        self.splitter.addWidget(result_panel)
        self.splitter.setStretchFactor(0, 2)
        self.splitter.setStretchFactor(1, 5)
        self.splitter.setSizes([260, 460])
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.splitter)

        # The catalogue fills on the page's first visit (fill_tools), not here: importing
        # the statistics tool modules while the window is built is exactly the launch cost
        # this page defers.
        self.tool_picker.currentIndexChanged.connect(self._on_tool_changed)
        self.run_button.clicked.connect(self._run)
        self.plot_picker.currentIndexChanged.connect(self._on_plot_chosen)
        self.export_button.clicked.connect(self._export_pdf)
        selection.active_changed.connect(self._on_dataset_changed)
        self._rebuild_form()

    # -- the catalogue -----------------------------------------------------------------------

    def _fill_tools(self) -> None:
        """Fill the picker: a disabled heading per family, then its tools by title."""
        from curvestudio.tools.stats import FAMILIES, catalogue

        self._infos = {info.name: info for info in catalogue()}
        picker = self.tool_picker
        picker.blockSignals(True)
        picker.clear()
        infos = list(self._infos.values())
        for family, title in FAMILIES:
            tools = [info for info in infos if info.family == family]
            if not tools:
                continue
            heading = picker.count()
            picker.addItem(title, None)
            model = picker.model()
            if isinstance(model, QStandardItemModel):
                item = model.item(heading)
                if item is not None:
                    item.setEnabled(False)
            for info in tools:
                picker.addItem(info.title, info.name)
        first = next(
            (index for index in range(picker.count()) if isinstance(picker.itemData(index), str)),
            -1,
        )
        if first >= 0:
            picker.setCurrentIndex(first)
        picker.blockSignals(False)
        picker.set_search_entries([f"{info.title} ({info.name})" for info in infos])
        # The picker's own signal was blocked while the first tool was selected, so build
        # that tool's form here: the page never shows a tool with no controls.
        self._on_tool_changed()

    def tool_count(self) -> int:
        """How many tools the picker holds (0 while the library loads)."""
        return len(self._infos)

    def fill_tools(self) -> None:
        """Build the picker from the catalogue, once — when Statistics is first opened.

        Deferred to that moment on purpose: importing the 22 statistics tool modules at
        launch costs start-up time for a page a person may never open. A repeat call is a
        no-op, so the dock can ask on every visit.
        """
        if self._infos:
            return
        self._fill_tools()

    def selected_tool(self) -> str | None:
        """The chosen tool's registered name (``None`` on a family heading)."""
        data = self.tool_picker.currentData()
        return data if isinstance(data, str) else None

    def select_tool(self, name: str) -> bool:
        """Pick the tool registered as ``name``; ``False`` when there is none."""
        index = self.tool_picker.findData(name)
        if index < 0:
            return False
        self.tool_picker.setCurrentIndex(index)
        return True

    def field_widget(self, name: str) -> QWidget | None:
        """The control built for the field ``name`` (``None`` when the tool has no such field)."""
        control = self._controls.get(name)
        return control.widget if control is not None else None

    # -- the form ------------------------------------------------------------------------------

    def _info(self) -> ToolInfo | None:
        return self._infos.get(self.selected_tool() or "")

    def _rebuild_form(self) -> None:
        """Build one control per field of the chosen tool, from the active dataset."""
        self._controls.clear()
        while self._fields.rowCount():
            self._fields.removeRow(0)  # also deletes the row's label and control
        info = self._info()
        dataset = self._selection.active_dataset()
        profiles = column_profiles(dataset)
        has_group = info is not None and any(field.kind == "group" for field in info.fields)
        levels = group_level_counts(dataset) if has_group else {}
        if info is not None:
            data_fields = [field for field in info.fields if field.kind != "option"]
            option_fields = [field for field in info.fields if field.kind == "option"]
            if data_fields:
                self._add_group_heading("Data")
            for field in data_fields:
                self._add_field_row(field, profiles, levels)
            if option_fields:
                self._add_group_heading("Options")
            for field in option_fields:
                self._add_field_row(field, profiles, levels)
        self._update_tool_summary()
        self.tool_preview.setText("")  # the tool changed: no choice has been made yet
        self._update_run_state()

    def _add_group_heading(self, title: str) -> None:
        """One bold row that separates the data controls from the options."""
        heading = QLabel(title)
        heading.setObjectName("statsFieldGroup")
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        heading.setContentsMargins(0, 6, 0, 0)
        self._fields.addRow(heading)

    def _add_field_row(
        self,
        field: RequestField,
        profiles: Mapping[str, _ColumnProfile],
        group_levels: Mapping[str, int],
    ) -> None:
        widget, read = _control_for(field, profiles, group_levels)
        widget.setToolTip(field.description or "")
        # The short label stays on the control for tests and assistive tools; the visible
        # label is the plain question that tells a person what to choose.
        widget.setAccessibleName(field.label)
        self._connect_choice(widget)
        text = field.label if field.kind == "option" else field.question or field.label
        label = QLabel(text)
        label.setObjectName("statsFieldLabel")
        label.setWordWrap(True)
        label.setBuddy(widget)
        self._fields.addRow(label, widget)
        self._controls[field.name] = _Control(field, widget, read)

    def _update_tool_summary(self) -> None:
        """Say what the chosen tool answers, under its family, above its form."""
        info = self._info()
        if info is None:
            self.tool_summary.setText("Choose a tool to see what it answers and what it needs.")
            return
        from curvestudio.tools.stats import FAMILIES

        family = dict(FAMILIES).get(info.family, info.family)
        self.tool_summary.setText(f"{family} · {info.title}\n{info.summary}")

    def _update_preview(self) -> None:
        """Name the columns the form currently holds, as one sentence, or say nothing."""
        names: list[str] = []
        for control in self._controls.values():
            if control.field.kind == "option":
                continue
            value = control.read()
            if value is None or value == []:
                continue
            if isinstance(value, list):
                names.extend(str(name) for name in value)
            else:
                names.append(str(value))
        unique = list(dict.fromkeys(names))
        self.tool_preview.setText(f"Using {_joined_names(unique)}." if unique else "")

    def _connect_choice(self, widget: QWidget) -> None:
        if isinstance(widget, QComboBox):
            widget.currentIndexChanged.connect(self._on_choice_changed)
            if widget.isEditable():
                widget.editTextChanged.connect(self._on_choice_changed)
        elif isinstance(widget, QSpinBox | QDoubleSpinBox):
            widget.valueChanged.connect(self._on_choice_changed)
        elif isinstance(widget, QCheckBox):
            widget.toggled.connect(self._on_choice_changed)
        elif isinstance(widget, QListWidget):
            widget.itemChanged.connect(self._on_choice_changed)

    def choices(self) -> dict[str, Any]:
        """What the form currently holds, by field name: names, lists of names, options.

        An unset optional field is left out; the request builder then applies the model's
        own default, as the command line does.
        """
        chosen: dict[str, Any] = {}
        for name, control in self._controls.items():
            value = control.read()
            if value is None or value == []:
                continue
            chosen[name] = value
        return chosen

    def _missing_reason(self) -> str | None:
        """Why Run cannot start now, in one line, or ``None`` when the form is complete."""
        info = self._info()
        if info is None:
            if not self._infos:
                from curvestudio_desktop import model_library

                if not model_library.is_ready():
                    return LIBRARY_LOADING
            return MISSING_TOOL
        if info.needs_data and self._selection.active_dataset() is None:
            return NEEDS_DATASET
        for control in self._controls.values():
            value = control.read()
            if control.field.required and (value is None or value == []):
                return f"Choose the {control.field.label.lower()} to run this tool."
        return None

    def _update_run_state(self) -> None:
        if self._running:
            self.run_button.setEnabled(False)
            self.run_button.setText(RUNNING_TEXT)
            self.cancel_button.setVisible(True)
            self.cancel_button.setEnabled(True)
            self.status_label.setText("")
            return
        self.cancel_button.hide()
        reason = self._missing_reason()
        self.run_button.setEnabled(reason is None)
        self.run_button.setText(RUN_TEXT)
        self.status_label.setText(reason or self._message or "")

    def _on_tool_changed(self, _index: int = 0) -> None:
        self._message = None
        self._rebuild_form()

    def _on_choice_changed(self, *_args: object) -> None:
        self._message = None
        self._update_preview()
        self._update_run_state()

    def _on_dataset_changed(self) -> None:
        """The active dataset moved: its old result is stale, and the columns are new."""
        self._message = None
        self.result_view.clear()
        self._shown_result = None
        self._shown_dataset = None
        self._shown_choices = {}
        self.export_button.setEnabled(False)
        self._set_plots(())
        self._rebuild_form()

    # -- running -------------------------------------------------------------------------------

    def _run(self) -> None:
        tool = self.selected_tool()
        if tool is None or self._running:
            return
        dataset = self._selection.active_dataset()
        choices = self.choices()
        self._message = None
        self._running = True
        self._run_dataset = self._selection.active_id
        self._run_tool = tool
        self._run_choices = dict(choices)
        self._run_handle = None
        self._run_serial += 1
        serial = self._run_serial
        self._update_run_state()

        def on_result(result: ToolResult, s: int = serial) -> None:
            if s != self._run_serial:
                return
            self._on_result(result)

        def on_error(error: BaseException, s: int = serial) -> None:
            if s != self._run_serial:
                return
            self._on_error(error)

        def on_settled(s: int = serial) -> None:
            if s != self._run_serial:
                return
            self._on_settled()

        handle = self._jobs.submit(
            _stats_jobs().run_selected,
            dataset,
            tool,
            choices,
            on_result=on_result,
            on_error=on_error,
            on_settled=on_settled,
        )
        if self._running and self._run_serial == serial:
            # synchronous runners settle inside submit(); only a still-running job keeps a handle
            self._run_handle = handle

    def _cancel_run(self) -> None:
        """Stop the running statistics job: cancel its handle and reset the form at once."""
        if not self._running:
            return
        handle = self._run_handle
        self._run_handle = None
        self._run_serial += 1  # a late result or settle from the old job is dropped
        self._running = False
        cancel = getattr(handle, "cancel", None)
        if callable(cancel):
            cancel()
        self._message = "Cancelled."
        self._update_run_state()

    def _on_result(self, result: ToolResult) -> None:
        if not self._still_current():
            return  # the dataset moved while the tool ran: the result describes the old one
        self.show_result(result, choices=self._run_choices)
        self.run_finished.emit(
            self._run_dataset or "", self._run_tool or "", self._run_choices, result
        )

    def show_result(self, result: ToolResult, *, choices: dict[str, Any] | None = None) -> None:
        """Show a result that is already in hand: a run's, or one restored from a project.

        The caller has established that the result belongs to the dataset on screen; no tool
        runs and nothing is checked against the selection a second time. ``choices`` are the
        request the run was given, printed in the export's Inputs section; a restored result
        without them exports without that section rather than with a stale one.
        """
        dataset = self._selection.active_dataset()
        self._shown_result = result
        self._shown_dataset = getattr(dataset, "name", None)
        self._shown_choices = dict(choices or {})
        self.export_button.setEnabled(True)
        self.result_view.show_result(result)
        self._message = None
        self.result_ready.emit(result)
        self._set_plots(result.plots)

    def _on_error(self, error: BaseException) -> None:
        if not self._still_current():
            return
        # the tool's own words, and the previous result stays on screen untouched
        self._message = str(error)
        self._update_run_state()

    def _still_current(self) -> bool:
        """Whether the active dataset is still the one the running job was given."""
        return self._selection.active_id == self._run_dataset

    def _on_settled(self) -> None:
        self._running = False
        self._update_run_state()

    def _export_pdf(self) -> None:
        """Save the shown result as the standard PDF report, off the GUI thread."""
        result = self._shown_result
        if result is None or self._exporting:
            return
        suggested = f"curvestudio-stats-{result.tool}.pdf"
        chosen, _ = QFileDialog.getSaveFileName(
            self, "Export statistics report", suggested, "PDF report (*.pdf)"
        )
        if not chosen:
            return
        target = Path(chosen)
        if target.suffix.lower() != ".pdf":
            target = target.with_suffix(".pdf")
        self._exporting = True
        self.export_button.setEnabled(False)
        self.status_label.setText(f"Exporting {target.name}…")
        self._jobs.submit(
            partial(
                _exports().export_stats,
                target,
                result,
                dataset_name=self._shown_dataset,
                request=self._shown_choices,
            ),
            on_result=lambda _done: self.status_label.setText(f"Exported {target.name}"),
            on_error=self._on_export_error,
            on_settled=self._on_export_settled,
        )

    def _on_export_error(self, error: BaseException) -> None:
        self.status_label.setText(f"The report could not be written: {error}")

    def _on_export_settled(self) -> None:
        self._exporting = False
        self.export_button.setEnabled(self._shown_result is not None)

    # -- the plots ------------------------------------------------------------------------------

    def _set_plots(self, plots: tuple[Plot, ...]) -> None:
        """Fill the chooser with the result's plots and show the first one, if any."""
        self._plots = plots
        picker = self.plot_picker
        picker.blockSignals(True)
        picker.clear()
        for plot in plots:
            picker.addItem(plot.title)
        picker.setCurrentIndex(0 if plots else -1)
        picker.blockSignals(False)
        picker.setVisible(bool(plots))
        if plots:
            self.plot_selected.emit(plots, 0)

    def _on_plot_chosen(self, index: int) -> None:
        if 0 <= index < len(self._plots):
            self.plot_selected.emit(self._plots, index)


__all__ = ["CHECKED_COLUMNS_MAX", "MISSING_TOOL", "NEEDS_DATASET", "RUN_TEXT", "StatsView"]
