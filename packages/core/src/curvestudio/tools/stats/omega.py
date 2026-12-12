"""McDonald's omega: the share of a total score's variance that is common to the items.

The tool reads two to fifty numeric items, keeps the rows complete in every one of them, and
fits one principal-axis factor to their correlation matrix. The communalities start at the
squared multiple correlations (each item predicted from all the others), the diagonal of the
correlation matrix is replaced by them, and the loop runs until the communalities stop moving
(below 1e-6, at most 100 iterations); the loadings are the leading eigenvector of the reduced
matrix scaled by the square root of its eigenvalue. The one factor is then signed so that its
largest absolute loading is positive, so the same data give the same table on every surface.

With the loadings ``lambda`` and the uniquenesses ``theta = 1 - lambda^2``, McDonald's omega
total is the square of the summed loadings over that square plus the summed uniquenesses:
``(sum lambda)^2 / ((sum lambda)^2 + sum theta)``. It is the proportion of the total score's
variance that is common to the items. An item that loads negatively, or whose communality
reaches one (a Heywood case), is warned about and the numbers are still shown as computed.

Omega is not a proof that the items measure one construct: it assumes a one-factor model, and
a high value is consistent with that model without establishing it. Fewer than two items,
fewer than three complete rows, an item that holds one value repeated, a correlation matrix
that is singular, and an item count outside the tool's range are refused with a named error.
Every row left out is counted and listed, never dropped without a word.
"""

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from curvestudio.data import Column
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import ExcludedRow
from curvestudio.tools._wording import listing, num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    ToolResult,
    check_level,
    list_excluded,
    pairs,
)
from curvestudio.tools.stats._display import Cell, ColumnKind, FloatArray, Table
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

MIN_ITEMS = 2
"""The fewest items omega is defined for."""

MAX_ITEMS = 50
"""The most items the tool takes."""

MIN_ROWS = 3
"""The fewest complete rows a correlation matrix is read from."""

_ITEM_COLUMNS: tuple[tuple[str, str, ColumnKind], ...] = (
    ("item", "Item", "text"),
    ("loading", "Loading", "number"),
    ("communality", "Communality", "number"),
    ("uniqueness", "Uniqueness", "number"),
)


class OmegaRequest(BaseModel):
    """The items, and the confidence level the result carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: tuple[Column, ...] = Field(
        description=(
            "The two to fifty numeric items measured on the same rows. McDonald's omega "
            "measures the share of the total score's variance that is common to the items."
        ),
    )
    level: float = Field(
        default=0.95,
        description="The confidence level the result carries, between 0 and 1.",
    )


def _names(request: OmegaRequest) -> tuple[str, ...]:
    """The items' own names, once the item count is inside the tool's range.

    Raises:
        ToolError: ``INVALID_OPTION`` for an item count outside two to fifty.
    """
    size = len(request.items)
    if not MIN_ITEMS <= size <= MAX_ITEMS:
        raise ToolError(
            "INVALID_OPTION",
            f"McDonald's omega takes between {MIN_ITEMS} and {MAX_ITEMS} items, not {size}",
        )
    return tuple(item.name for item in request.items)


def _cases(request: OmegaRequest) -> tuple[FloatArray, tuple[ExcludedRow, ...], int]:
    """The values complete across every item, the rows left out, and the rows offered."""
    pairing = pairs(*request.items)
    matrix = np.column_stack([column.values for column in pairing.columns])
    offered = int(matrix.shape[0]) + len(pairing.excluded)
    return np.asarray(matrix, dtype=np.float64), pairing.excluded, offered


def _require_varying(matrix: FloatArray, names: tuple[str, ...]) -> None:
    """Refuse an item that holds one value repeated, so its variance is zero.

    Raises:
        ToolError: ``CONSTANT_COLUMN`` naming the first such item.
    """
    constant = [
        names[index]
        for index in range(matrix.shape[1])
        if float(np.min(matrix[:, index])) == float(np.max(matrix[:, index]))
    ]
    if constant:
        pronoun = "its" if len(constant) == 1 else "their"
        raise ToolError(
            "CONSTANT_COLUMN",
            f"the {listing(constant, 'item')} hold{'s' if len(constant) == 1 else ''} one value "
            f"repeated in the rows used, so {pronoun} variance is zero and McDonald's omega is "
            "undefined",
        )


def _loadings(matrix: FloatArray) -> tuple[FloatArray, bool]:
    """The one-factor loadings of ``matrix``, signed for reading, and whether the fit settled.

    The principal-axis helpers are imported here rather than at the top of the module: the
    factor tool imports this package's principal-component helpers, whose registration loads
    every tool module, so a top-level import of the factor module would close that circle.
    """
    from curvestudio.tools.stats.factor import (
        _correlation,
        _ordered_and_signed,
        _principal_axis,
    )

    solution, converged = _principal_axis(_correlation(matrix), 1)
    return _ordered_and_signed(solution.loadings)[:, 0], converged


def _omega(loadings: FloatArray) -> float:
    """Omega: the squared sum of the loadings over that square plus the summed uniquenesses."""
    common = float(np.sum(loadings)) ** 2
    unique = float(np.sum(1.0 - loadings**2))
    total = common + unique
    if total <= 0.0 or not math.isfinite(total):
        raise ToolError(
            "CONSTANT_COLUMN",
            "the total score's variance is zero in the rows used, so McDonald's omega is undefined",
        )
    return common / total


def _loadings_table(loadings: FloatArray, names: tuple[str, ...]) -> Table:
    """One row per item: its loading, its communality and its uniqueness."""
    rows: list[tuple[Cell, ...]] = [
        (
            names[index],
            float(loadings[index]),
            float(loadings[index] ** 2),
            float(1.0 - loadings[index] ** 2),
        )
        for index in range(loadings.size)
    ]
    return table(
        "Factor loadings",
        _ITEM_COLUMNS,
        rows,
        note=(
            "A loading is an item's coefficient on the one common factor, and its square is "
            "the communality: the share of the item's variance the factor takes. The "
            "uniqueness is one minus the communality."
        ),
    )


def _warnings(loadings: FloatArray, names: tuple[str, ...], *, converged: bool) -> tuple[str, ...]:
    """Negative loadings, Heywood cases, and a fit that hit its iteration cap."""
    found: list[str] = []
    negative = [names[index] for index in range(loadings.size) if loadings[index] < 0.0]
    if negative:
        verb = "loads" if len(negative) == 1 else "load"
        pronoun = "its" if len(negative) == 1 else "their"
        found.append(
            f"The {listing(negative, 'item')} {verb} negatively on the one factor, so the "
            f"solution mixes directions; check {pronoun} keying."
        )
    heywood = [
        f"The communality of {names[index]!r} is {num(float(loadings[index] ** 2))}, at or "
        "above 1 (a Heywood case); the numbers are shown as computed."
        for index in range(loadings.size)
        if loadings[index] ** 2 >= 1.0
    ]
    found.extend(heywood)
    if not converged:
        found.append(
            "The principal-axis iteration reached its iteration limit before the "
            "communalities settled, so the loadings are shown as computed and may not be the "
            "final ones."
        )
    return tuple(found)


def _interpretation(omega: float, rows: int, items: int) -> str:
    """Three sentences: omega, what it measures, and the one-factor caveat."""
    first = (
        f"McDonald's omega is {num(omega)}, over {rows} rows and {items} items: it is the "
        "proportion of the total score's variance that is common to the items."
    )
    second = (
        "The coefficient comes from a one-factor solution of the item correlations, so it "
        "reads the items as one common direction."
    )
    third = "A high omega does not establish that the items measure one construct."
    return " ".join((first, second, third))


def _methods() -> str:
    """One fragment a methods paragraph can carry as it stands."""
    from curvestudio.tools.stats.factor import PAF_TOLERANCE

    return (
        "McDonald's omega was computed from a one-factor principal-axis solution of the item "
        "correlation matrix, with the squared multiple correlations as starting communalities "
        f"and iteration until they changed by less than {PAF_TOLERANCE:g}. With loadings "
        "lambda and uniquenesses theta = 1 - lambda^2, omega total is the square of the summed "
        "loadings over that square plus the summed uniquenesses."
    )


def run_omega(request: BaseModel) -> ToolResult:
    """Run the omega tool on its own request."""
    if not isinstance(request, OmegaRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"omega takes an OmegaRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: OmegaRequest) -> ToolResult:
    """The analysis itself, once the request is known to be this tool's own."""
    check_level(request.level)
    names = _names(request)
    matrix, excluded, offered = _cases(request)
    rows = int(matrix.shape[0])
    if rows < MIN_ROWS:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"McDonald's omega needs at least {MIN_ROWS} rows complete across every item, "
            f"and {rows} {'is' if rows == 1 else 'are'} left",
        )
    _require_varying(matrix, names)

    loadings, converged = _loadings(matrix)
    value = _omega(loadings)
    omega = Estimate(label="McDonald's omega", value=value)
    listed, unlisted = list_excluded(excluded)
    return ToolResult(
        tool="omega",
        title="McDonald's omega",
        level=request.level,
        estimates=(omega,),
        warnings=_warnings(loadings, names, converged=converged),
        interpretation=_interpretation(value, rows, len(names)),
        methods_fragment=_methods(),
        counts=Counts(n_offered=offered, n_used=rows, n_excluded=len(excluded)),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(_loadings_table(loadings, names),),
    )


TOOLS.register(
    ToolSpec(
        name="omega",
        family="measurement",
        title="McDonald's omega",
        summary=(
            "Measures the reliability of a set of items as the share of their total-score "
            "variance common to the items."
        ),
        request=OmegaRequest,
        run=run_omega,
    )
)
