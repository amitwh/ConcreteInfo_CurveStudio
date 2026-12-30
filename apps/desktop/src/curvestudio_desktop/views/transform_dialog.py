"""Data → Transform dataset…: one recorded, reversible core data operation at a time.

The dialog exposes exactly the operations :mod:`curvestudio.data.operations` supports —
``TransformColumn`` (log, log10, sqrt, reciprocal, square, affine), ``ExcludeRows`` and
``RenameColumn``. Inputs are validated by asking the current :class:`~curvestudio.data.Dataset`
to apply a throwaway copy (``dataset.with_op``): a refusal from the core — log of a
non-positive value, a target name that already exists, an empty or malformed field — is
shown inline with the core's wording and row numbers, the dialog stays open, and the
dataset is untouched. Only after the core accepts does the dialog close, and the window
records the operation through :class:`~curvestudio_desktop.controllers.project.ProjectController`
so undo/redo, the dirty flag and the saved project all carry the step.
"""

from typing import TYPE_CHECKING

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QLabel,
    QLineEdit,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from curvestudio.data import DataError, ExcludeRows, RenameColumn, TransformColumn
from curvestudio_desktop.controllers.project import data_error_message

if TYPE_CHECKING:
    from collections.abc import Sequence

    from curvestudio.data import Dataset, Operation

TRANSFORM_FUNCTIONS: tuple[tuple[str, str, str], ...] = (
    ("log", "Natural log (ln)", "Needs values greater than 0."),
    ("log10", "Base-10 log", "Needs values greater than 0."),
    ("sqrt", "Square root", "Needs values of 0 or more."),
    ("reciprocal", "Reciprocal (1/x)", "Needs non-zero values."),
    ("square", "Square (x^2)", "All numeric values are accepted."),
    ("affine", "Affine (a*x + b)", "All numeric values are accepted."),
)
"""``(core func, label, precondition hint)`` for each transform, in display order."""

OPERATIONS: tuple[tuple[str, str], ...] = (
    ("transform", "Transform column"),
    ("exclude", "Exclude rows"),
    ("rename", "Rename column"),
)
"""``(operation key, label)`` for the operation selector, in page order."""


def _ordered_columns(
    columns: Sequence[str],
    x_column: str | None,
    y_column: str | None,
    weight_column: str | None,
) -> list[str]:
    """The dataset's columns with x, y and weight first (in role order), the rest after."""
    preferred = [
        name for name in (x_column, y_column, weight_column) if name is not None and name in columns
    ]
    return list(dict.fromkeys([*preferred, *columns]))


def parse_rows(text: str, row_count: int) -> tuple[int, ...]:
    """Parse ``"2, 5-7"`` into sorted 0-based rows; rows are 1-based as in the table.

    Each token is a row number or an inclusive range ``a-b``. Anything malformed, below
    1 or beyond ``row_count`` raises ``ValueError`` with a sentence for the dialog.
    """
    tokens = [token for token in text.replace(",", " ").split() if token]
    if not tokens:
        raise ValueError("Enter at least one row number to exclude.")
    picked: set[int] = set()
    for token in tokens:
        if "-" in token:
            start_text, _, end_text = token.partition("-")
            if not start_text.isdigit() or not end_text.isdigit():
                raise ValueError(f"{token!r} is not a row number or a range like 5-7.")
            start, end = int(start_text), int(end_text)
            if start < 1 or end < start:
                raise ValueError(f"{token!r} is not a valid row range: rows start at 1.")
            if end > row_count:
                raise ValueError(f"Row {end} is outside the table (it has {row_count} rows).")
            picked.update(range(start, end + 1))
        else:
            if not token.isdigit():
                raise ValueError(f"{token!r} is not a row number or a range like 5-7.")
            row = int(token)
            if row < 1:
                raise ValueError("Rows are numbered from 1, as in the data table.")
            if row > row_count:
                raise ValueError(f"Row {row} is outside the table (it has {row_count} rows).")
            picked.add(row)
    return tuple(sorted(row - 1 for row in picked))


class TransformDialog(QDialog):
    """Choose one dataset operation and validate it against the core before accepting."""

    def __init__(
        self,
        dataset: Dataset,
        *,
        x_column: str | None = None,
        y_column: str | None = None,
        weight_column: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._dataset = dataset
        self._operation: Operation | None = None
        frame = dataset.table()
        self._columns = [str(name) for name in frame.columns]
        self._row_count = len(frame)
        self._ordered = _ordered_columns(self._columns, x_column, y_column, weight_column)
        self._default_source = (
            x_column if x_column in self._columns else (self._ordered[0] if self._ordered else "")
        )
        self._auto_target = ""
        self._auto_rename = ""

        self.setObjectName("transformDialog")
        self.setWindowTitle("Transform dataset")
        self.setModal(True)
        self.setMinimumWidth(480)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 18, 18, 14)
        layout.setSpacing(8)

        intro = QLabel(f"Choose one recorded, undoable change for {dataset.name!r}.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        selector = QFormLayout()
        self.operation_box = QComboBox()
        self.operation_box.setObjectName("transformOperation")
        for key, label in OPERATIONS:
            self.operation_box.addItem(label, key)
        selector.addRow("Operation:", self.operation_box)
        layout.addLayout(selector)

        self.error_label = QLabel()
        self.error_label.setObjectName("bannerError")
        self.error_label.setWordWrap(True)
        self.error_label.hide()

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_transform_page())
        self.stack.addWidget(self._build_exclude_page())
        self.stack.addWidget(self._build_rename_page())
        layout.addWidget(self.stack)
        layout.addWidget(self.error_label)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        ok = self.buttons.button(QDialogButtonBox.StandardButton.Ok)
        if ok is not None:
            ok.setText("Apply")
        self.buttons.accepted.connect(self._submit)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.operation_box.currentIndexChanged.connect(self._on_operation_changed)
        self._on_operation_changed()

    # -- pages ---------------------------------------------------------------------------------

    def _column_box(self, object_name: str) -> QComboBox:
        box = QComboBox()
        box.setObjectName(object_name)
        box.addItems(self._ordered)
        if self._default_source:
            box.setCurrentText(self._default_source)
        return box

    def _build_transform_page(self) -> QWidget:
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        self.source_box = self._column_box("transformSource")
        self.function_box = QComboBox()
        self.function_box.setObjectName("transformFunction")
        for key, label, _hint in TRANSFORM_FUNCTIONS:
            self.function_box.addItem(label, key)
        self.scale_spin = QDoubleSpinBox()
        self.scale_spin.setObjectName("transformScale")
        self.scale_spin.setDecimals(6)
        self.scale_spin.setRange(-1e12, 1e12)
        self.scale_spin.setSingleStep(0.1)
        self.scale_spin.setValue(1.0)
        self.offset_spin = QDoubleSpinBox()
        self.offset_spin.setObjectName("transformOffset")
        self.offset_spin.setDecimals(6)
        self.offset_spin.setRange(-1e12, 1e12)
        self.offset_spin.setSingleStep(0.1)
        self.offset_spin.setValue(0.0)
        self.target_edit = QLineEdit()
        self.target_edit.setObjectName("transformTarget")
        self.precondition_label = QLabel()
        self.precondition_label.setObjectName("transformPrecondition")
        self.precondition_label.setWordWrap(True)

        grid.addWidget(QLabel("Source column:"), 0, 0)
        grid.addWidget(self.source_box, 0, 1)
        grid.addWidget(QLabel("Transform:"), 1, 0)
        grid.addWidget(self.function_box, 1, 1)
        grid.addWidget(QLabel("Scale a:"), 2, 0)
        grid.addWidget(self.scale_spin, 2, 1)
        grid.addWidget(QLabel("Offset b:"), 3, 0)
        grid.addWidget(self.offset_spin, 3, 1)
        grid.addWidget(QLabel("New column name:"), 4, 0)
        grid.addWidget(self.target_edit, 4, 1)
        grid.addWidget(self.precondition_label, 5, 0, 1, 2)
        grid.setColumnStretch(1, 1)

        self.source_box.currentTextChanged.connect(self._on_transform_changed)
        self.function_box.currentIndexChanged.connect(self._on_transform_changed)
        self.target_edit.textChanged.connect(self._clear_error)
        self._on_transform_changed()
        return page

    def _build_exclude_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        self.rows_edit = QLineEdit()
        self.rows_edit.setObjectName("excludeRowsEdit")
        self.rows_edit.setPlaceholderText("e.g. 2, 5-7")
        hint = QLabel(
            "Rows to leave out of fitting, numbered from 1 as in the data table. "
            "Ranges are inclusive; excluding a row twice is harmless."
        )
        hint.setWordWrap(True)
        form.addRow("Rows:", self.rows_edit)
        form.addRow(hint)
        self.rows_edit.textChanged.connect(self._clear_error)
        return page

    def _build_rename_page(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        form.setContentsMargins(0, 0, 0, 0)
        self.rename_source_box = self._column_box("renameSource")
        self.rename_edit = QLineEdit()
        self.rename_edit.setObjectName("renameNewName")
        form.addRow("Column:", self.rename_source_box)
        form.addRow("New name:", self.rename_edit)
        self.rename_source_box.currentTextChanged.connect(self._on_rename_source_changed)
        self.rename_edit.textChanged.connect(self._clear_error)
        self._on_rename_source_changed()
        return page

    # -- interactions --------------------------------------------------------------------------

    def _on_operation_changed(self, _index: int = 0) -> None:
        self.stack.setCurrentIndex(max(0, self.operation_box.currentIndex()))
        self._clear_error()

    def _on_transform_changed(self, *_args: object) -> None:
        func = self.function_box.currentData()
        is_affine = func == "affine"
        self.scale_spin.setEnabled(is_affine)
        self.offset_spin.setEnabled(is_affine)
        hint = next((hint for key, _label, hint in TRANSFORM_FUNCTIONS if key == func), "")
        self.precondition_label.setText(hint)
        # Follow the source/function while the target is still the suggested name (or empty);
        # a name the user typed is left alone.
        current = self.target_edit.text()
        if not current.strip() or current == self._auto_target:
            self._auto_target = self._suggested_target()
            self.target_edit.setText(self._auto_target)
        self._clear_error()

    def _suggested_target(self) -> str:
        source = self.source_box.currentText()
        func = self.function_box.currentData()
        base = f"{source}_{func}"
        name, suffix = base, 2
        while name in self._columns:
            name = f"{base}_{suffix}"
            suffix += 1
        return name

    def _on_rename_source_changed(self, *_args: object) -> None:
        current = self.rename_edit.text()
        old = self.rename_source_box.currentText()
        if not current.strip() or current == self._auto_rename:
            self._auto_rename = old
            self.rename_edit.setText(old)
        self._clear_error()

    def _clear_error(self) -> None:
        self.error_label.clear()
        self.error_label.hide()

    def _show_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.show()

    def error_text(self) -> str:
        """The inline error currently shown (empty when none)."""
        return "" if self.error_label.isHidden() else self.error_label.text()

    # -- validation and commit ----------------------------------------------------------------

    def _build_operation(self) -> Operation:
        key = self.operation_box.currentData()
        if key == "transform":
            source = self.source_box.currentText()
            target = self.target_edit.text().strip()
            if not target:
                raise ValueError("Enter a name for the new column.")
            func = self.function_box.currentData()
            return TransformColumn(
                source=source,
                target=target,
                func=func,
                scale=float(self.scale_spin.value()),
                offset=float(self.offset_spin.value()),
            )
        if key == "exclude":
            return ExcludeRows(parse_rows(self.rows_edit.text(), self._row_count))
        if key == "rename":
            new = self.rename_edit.text().strip()
            if not new:
                raise ValueError("Enter the new column name.")
            return RenameColumn(old=self.rename_source_box.currentText(), new=new)
        raise ValueError("Choose an operation.")

    def _submit(self) -> None:
        try:
            operation = self._build_operation()
            self._dataset.with_op(operation)  # the core validates; the dataset is unchanged
        except ValueError as exc:
            self._show_error(str(exc))
            return
        except DataError as exc:
            self._show_error(data_error_message(exc))
            return
        self._operation = operation
        self.accept()

    def operation(self) -> Operation | None:
        """The validated operation after the dialog was accepted; ``None`` before that."""
        return self._operation


__all__ = [
    "OPERATIONS",
    "TRANSFORM_FUNCTIONS",
    "TransformDialog",
    "parse_rows",
]
