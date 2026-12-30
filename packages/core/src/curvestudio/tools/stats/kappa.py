"""Cohen's kappa: how far two raters' agreement on the same rows exceeds chance.

Two raters classify the same rows. The tool pairs rater A's label with rater B's by row
position and tabulates the two classifications. The levels are the labels that appear in
either rater's paired rows, in order of first appearance, so the agreement table is square.
Observed agreement ``p_o`` is the diagonal share of the table and expected agreement ``p_e``
is the sum over levels of the two marginal shares multiplied; kappa is
``(p_o - p_e) / (1 - p_e)``.

The standard error is the large-sample asymptotic standard error of Cohen's kappa from the
multinomial delta method (Fleiss J.L., Cohen J. and Everitt B.S., "Large sample standard
errors of kappa and weighted kappa", Psychological Bulletin 72:323-327, 1969), not the simple
``sqrt(p_o (1 - p_o) / (n (1 - p_e)^2))`` approximation. The variance is the sum over cells of
the cell's share times ``(delta_ij - (p_.i + p_j.)(1 - kappa))^2``, less
``(kappa - p_e (1 - kappa))^2``, divided by the row count times ``(1 - p_e)^2``. The interval
is the Wald interval at the requested level, clipped to kappa's range [-1, 1]; when its
standard error is zero (perfect agreement) no interval is given. The z test of kappa = 0
takes its standard error under the null of chance agreement.

A value says how far agreement exceeds chance, never that a measurement is correct. The
conventional bands of Landis J.R. and Koch G.G., "The measurement of observer agreement for
categorical data", Biometrics 33:159-174 (1977), are stated as a convention, not a law: below
0 less than chance, 0 to 0.20 slight, 0.21 to 0.40 fair, 0.41 to 0.60 moderate, 0.61 to 0.80
substantial, and 0.81 to 1 almost perfect. A high kappa on a small sample, or one whose
expected agreement is close to 1, is unstable and warned about.

Rows without a label from both raters are left out and listed. The tool refuses a request with
no rows carrying both labels, fewer than two labels the raters share, a rater that gives one
label to every row, a table in which both raters give the same single label to every row
(``p_e = 1``, so kappa is undefined), and a confidence level outside (0, 1).
"""

import math
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import GroupColumn
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import ExcludedRow, Verdict
from curvestudio.tools._wording import num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    assumption,
    check_level,
    list_excluded,
    p_text,
)
from curvestudio.tools.stats._display import Cell, ColumnKind, Table
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

WARN_ROWS = 10
"""Fewer paired rows than this makes kappa and its interval unstable enough to warn about."""

NEAR_ONE = 0.9
"""An expected agreement at or above this makes kappa divide by a small number."""

_TINY = 1e-12
"""The distance from 1 below which ``1 - p_e`` counts as zero."""

ZERO_SE = 1e-12
"""A standard error at or below this counts as zero (perfect agreement) for the interval."""


class KappaRequest(BaseModel):
    """The two raters' labels paired by row position, and the confidence level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rater_a: GroupColumn = Field(
        description=(
            "The first rater's labels, paired by row position with the second rater's; "
            "a row without a label from both raters is left out and listed."
        ),
    )
    rater_b: GroupColumn = Field(
        description=(
            "The second rater's labels, paired by row position with the first rater's; "
            "a row without a label from both raters is left out and listed."
        ),
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of the kappa interval, between 0 and 1.",
    )


class _Paired(NamedTuple):
    """The labels the two raters share by position, and the positions they do not."""

    first: NDArray[np.object_]
    second: NDArray[np.object_]
    excluded: tuple[ExcludedRow, ...]


def _spread(
    positions: NDArray[np.intp], group: GroupColumn
) -> tuple[NDArray[np.bool_], NDArray[np.object_]]:
    """``group``'s labels laid out over ``positions``: which ones it covers, and each label."""
    covered = np.zeros(positions.size, dtype=bool)
    labels: NDArray[np.object_] = np.full(positions.size, "", dtype=object)
    _common, here, there = np.intersect1d(positions, group.rows, return_indices=True)
    covered[here] = True
    labels[here] = group.labels[there]
    return covered, labels


def _paired_labels(first: GroupColumn, second: GroupColumn) -> _Paired:
    """The labels both raters give at a position, and the positions without both."""
    positions = np.unique(np.concatenate([first.rows, second.rows]))
    first_has, first_labels = _spread(positions, first)
    second_has, second_labels = _spread(positions, second)
    kept = first_has & second_has
    excluded = tuple(
        ExcludedRow(
            index=int(positions[at]),
            reason=(
                f"no group label in {first.name}"
                if not first_has[at]
                else f"no group label in {second.name}"
            ),
        )
        for at in np.flatnonzero(~kept)
    )
    return _Paired(
        first=first_labels[kept],
        second=second_labels[kept],
        excluded=excluded,
    )


def _ordered_union(first: NDArray[np.object_], second: NDArray[np.object_]) -> tuple[str, ...]:
    """The labels either rater gives, each once, in order of first appearance."""
    seen: dict[str, None] = {}
    for first_label, second_label in zip(first, second, strict=True):
        seen.setdefault(str(first_label), None)
        seen.setdefault(str(second_label), None)
    return tuple(seen)


def _grid(
    found: tuple[str, ...],
    first: NDArray[np.object_],
    second: NDArray[np.object_],
) -> NDArray[np.int64]:
    """The count of every pair of labels, rows and columns in the order of ``found``."""
    index = {label: at for at, label in enumerate(found)}
    grid: NDArray[np.int64] = np.zeros((len(found), len(found)), dtype=np.int64)
    for first_label, second_label in zip(first, second, strict=True):
        grid[index[str(first_label)], index[str(second_label)]] += 1
    return grid


def _distinct(labels: NDArray[np.object_]) -> set[str]:
    """The distinct labels a rater gives over the paired rows."""
    return {str(label) for label in labels}


def _count_table(title: str, found: tuple[str, ...], grid: NDArray[np.int64]) -> Table:
    """The agreement counts, with a Total row and a Total column."""
    columns: list[tuple[str, str, ColumnKind]] = [("rater_a", "Rater A", "text")]
    columns.extend((f"c{at}", label, "int") for at, label in enumerate(found))
    columns.append(("total", "Total", "int"))
    rows: list[tuple[Cell, ...]] = [
        (label, *(int(value) for value in grid[at]), int(grid[at].sum()))
        for at, label in enumerate(found)
    ]
    rows.append(("Total", *(int(value) for value in grid.sum(axis=0)), int(grid.sum())))
    return table(title, columns, rows)


def _row_percent_table(title: str, found: tuple[str, ...], grid: NDArray[np.int64]) -> Table:
    """Each row as percentages of its own total, and the Total row as shares of all rows.

    A level rater A never gave has no row to take percentages of, so its cells are empty.
    """
    grand = int(grid.sum())
    row_totals = grid.sum(axis=1)
    columns: list[tuple[str, str, ColumnKind]] = [("rater_a", "Rater A", "text")]
    columns.extend((f"c{at}", label, "number") for at, label in enumerate(found))
    columns.append(("total", "Total", "number"))
    rows: list[tuple[Cell, ...]] = []
    for at, label in enumerate(found):
        cells: list[float | None]
        total: float | None
        if row_totals[at] == 0:
            cells = [None for _ in found]
            total = None
        else:
            cells = [100.0 * grid[at, other] / row_totals[at] for other in range(len(found))]
            total = 100.0
        rows.append((label, *cells, total))
    rows.append(("Total", *(100.0 * value / grand for value in grid.sum(axis=0)), 100.0))
    return table(
        title,
        columns,
        rows,
        note=(
            "Each row sums to 100 %; a row is the label rater A gave. The Total row gives each "
            "label's share of all rows, so a column that rater B never gave reads 0."
        ),
    )


def _fce_variance(grid: NDArray[np.int64], kappa: float, expected: float) -> float:
    """The Fleiss-Cohen-Everitt asymptotic variance of kappa from the multinomial delta method."""
    total = float(grid.sum())
    shares = grid / total
    rows = shares.sum(axis=1)
    columns = shares.sum(axis=0)
    identity = np.eye(grid.shape[0])
    term = identity - (columns[:, None] + rows[None, :]) * (1.0 - kappa)
    packed = float((shares * term * term).sum()) - float((shares * term).sum()) ** 2
    return packed / (total * (1.0 - expected) ** 2)


def _null_variance(grid: NDArray[np.int64]) -> float:
    """The variance of kappa under the null that the two raters agree only by chance."""
    total = float(grid.sum())
    shares = grid / total
    rows = shares.sum(axis=1)
    columns = shares.sum(axis=0)
    expected = float((rows * columns).sum())
    diagonal = float((rows * columns * (rows + columns)).sum())
    return (expected + expected * expected - diagonal) / ((1.0 - expected) ** 2 * total)


def _band(kappa: float) -> str:
    """The conventional Landis and Koch phrase for a kappa value."""
    if kappa < 0.0:
        return "less than chance"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


def _share(value: float) -> str:
    """A proportion as a percentage of the rows, for a sentence."""
    return f"{num(value * 100)} %"


def _percent(level: float) -> str:
    return f"{num(level * 100)} %"


def _warnings(rows: int, observed: float, expected: float) -> tuple[str, ...]:
    """Few rows, an expected agreement close to 1, and perfect observed agreement."""
    found: list[str] = []
    if rows < WARN_ROWS:
        found.append(
            f"Only {rows} rows carry a label from both raters, fewer than {WARN_ROWS}; kappa "
            "and its interval may be unstable."
        )
    if expected >= NEAR_ONE:
        found.append(
            f"The expected agreement is {num(expected)}, close to 1, so kappa divides by a "
            "small number and its interval is unstable."
        )
    if observed >= 1.0:
        found.append(
            "The raters agree on every row; perfect agreement in this sample gives kappa = 1, "
            "which a small sample can reach by chance. Its standard error is zero, so no "
            "confidence interval is computed."
        )
    return tuple(found)


def _interpretation(
    kappa: Estimate,
    observed: float,
    expected: float,
    level: float,
    excluded: int,
) -> str:
    """Two or three sentences: kappa, the conventional band, and the rows left out."""
    band = _band(kappa.value)
    if kappa.lower is None or kappa.upper is None:
        first = (
            f"The raters agreed on {_share(observed)} of the rows, where chance alone would "
            f"give {_share(expected)}, so Cohen's kappa is {num(kappa.value)}; no "
            f"{_percent(level)} interval is computed because the standard error is zero at "
            "perfect agreement."
        )
    else:
        first = (
            f"The raters agreed on {_share(observed)} of the rows, where chance alone would give "
            f"{_share(expected)}, so Cohen's kappa is {num(kappa.value)}, with a "
            f"{_percent(level)} interval from {num(kappa.lower)} to {num(kappa.upper)}."
        )
    second = (
        f"By the conventional bands of Landis and Koch (1977) that is {band} agreement; those "
        "bands are a convention, not a law."
    )
    sentences = [first, second]
    if excluded:
        noun = "row was" if excluded == 1 else "rows were"
        sentences.append(f"{excluded} {noun} left out and listed.")
    return " ".join(sentences[:3])


def _methods(level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "Each row pairs rater A's label with rater B's at the same position, over the labels "
        "the two raters use, in order of first appearance. Observed agreement is the diagonal "
        "share of the agreement table, and expected agreement is the sum over labels of the "
        "two marginal shares multiplied. Cohen's kappa is one minus the ratio of expected to "
        "observed disagreement, (p_o - p_e) / (1 - p_e). Its standard error is the "
        "Fleiss-Cohen-Everitt asymptotic standard error from the multinomial delta method: the "
        "variance is the sum over cells of the cell's share times the square of delta_ij minus "
        "(p_.i + p_j.)(1 - kappa), less (kappa - p_e (1 - kappa))^2, divided by the row count "
        f"times (1 - p_e)^2. The {_percent(level)} interval is Wald's, kappa plus or minus the "
        "normal quantile times that standard error, clipped to [-1, 1]; when that standard "
        "error is zero (perfect agreement) no interval is given. The z test of kappa = 0 "
        "takes z as kappa over the standard error computed under chance agreement, and reads "
        "a two-sided p from the normal distribution."
    )


def run_kappa(request: BaseModel) -> ToolResult:
    """Run Cohen's kappa on its own request."""
    if not isinstance(request, KappaRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"kappa takes a KappaRequest, not a request of {type(request).__name__}",
        )
    return _kappa(request)


def _kappa(request: KappaRequest) -> ToolResult:
    check_level(request.level)
    paired = _paired_labels(request.rater_a, request.rater_b)
    if paired.first.size == 0:
        raise ToolError(
            "NO_DATA",
            f"the columns {request.rater_a.name!r} and {request.rater_b.name!r} share no row "
            "with a label in both",
        )
    found = _ordered_union(paired.first, paired.second)
    grid = _grid(found, paired.first, paired.second)
    rows = int(grid.sum())

    shares = grid / float(rows)
    row_shares = shares.sum(axis=1)
    column_shares = shares.sum(axis=0)
    observed = float(np.trace(grid)) / rows
    expected = float((row_shares * column_shares).sum())

    if 1.0 - expected <= _TINY:
        raise ToolError(
            "CONSTANT_COLUMN",
            "every row gives both raters the same single label, so the agreement table is "
            "degenerate and the expected agreement is 1; Cohen's kappa is undefined",
        )

    first_labels = _distinct(paired.first)
    second_labels = _distinct(paired.second)
    constant = [
        group.name
        for group, labels in (
            (request.rater_a, first_labels),
            (request.rater_b, second_labels),
        )
        if len(labels) < 2
    ]
    if constant:
        raters = " and ".join(repr(name) for name in constant)
        raise ToolError(
            "CONSTANT_COLUMN",
            f"the rater {raters} gives one label to every row, so there is no variation to "
            "compare with chance",
        )

    shared = first_labels & second_labels
    if len(shared) < 2:
        raise ToolError(
            "SINGLE_GROUP",
            f"the two raters share {len(shared)} label{'s' if len(shared) != 1 else ''} in "
            "common, and Cohen's kappa needs at least 2 labels the raters both use",
        )

    kappa_value = (observed - expected) / (1.0 - expected)
    variance = _fce_variance(grid, kappa_value, expected)
    se = math.sqrt(max(variance, 0.0))
    lower: float | None
    upper: float | None
    if se <= ZERO_SE:
        lower = None
        upper = None
    else:
        quantile = float(scipy_stats.norm.ppf(1.0 - (1.0 - request.level) / 2.0))
        lower = max(-1.0, kappa_value - quantile * se)
        upper = min(1.0, kappa_value + quantile * se)

    null_se = math.sqrt(_null_variance(grid))
    z = kappa_value / null_se
    p_value = float(2.0 * scipy_stats.norm.sf(abs(z)))

    kappa = Estimate(
        label="Cohen's kappa",
        value=kappa_value,
        se=se,
        lower=lower,
        upper=upper,
    )
    test = HypothesisTest(
        name="z test of Cohen's kappa",
        method=("Wald z test of kappa = 0, with the standard error taken under chance agreement"),
        null_hypothesis="the two raters agree no more than chance",
        statistic=z,
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=kappa,
    )

    evidence = (
        f"All {rows} rows used carry a label from both {request.rater_a.name} and "
        f"{request.rater_b.name}."
    )
    excluded_count = len(paired.excluded)
    if excluded_count:
        evidence += f" {excluded_count} rows without both are left out and listed."
    checks = (
        assumption(
            "both_raters",
            "Every row used carries a label from both raters",
            Verdict.PASS,
            evidence,
            next_step=None,
        ),
    )

    listed, unlisted = list_excluded(paired.excluded)
    return ToolResult(
        tool="kappa",
        title=f"Cohen's kappa for {request.rater_a.name} and {request.rater_b.name}",
        level=request.level,
        estimates=(
            Estimate(label="Observed agreement (p_o)", value=observed),
            Estimate(label="Expected agreement (p_e)", value=expected),
            kappa,
        ),
        tests=(test,),
        assumptions=checks,
        warnings=_warnings(rows, observed, expected),
        interpretation=_interpretation(kappa, observed, expected, request.level, excluded_count),
        methods_fragment=_methods(request.level),
        counts=Counts(
            n_offered=rows + excluded_count,
            n_used=rows,
            n_excluded=excluded_count,
        ),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(
            _count_table("Agreement", found, grid),
            _row_percent_table("Row percentages", found, grid),
        ),
    )


# --------------------------------------------------------------------------- registration


TOOLS.register(
    ToolSpec(
        name="kappa",
        family="measurement",
        title="Cohen's kappa",
        summary="Measures how far two raters' agreement exceeds chance, with Cohen's kappa.",
        request=KappaRequest,
        run=run_kappa,
    )
)
