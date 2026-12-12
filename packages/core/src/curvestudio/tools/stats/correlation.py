"""Correlation between every pair of a chosen set of numeric columns.

The tool reads two to twenty columns, takes each pair on the rows complete in both of its
columns (a row missing in one column is left out of both sides of that pair), and reports the
coefficient with an interval and a test for every pair: Pearson's product-moment coefficient
with the t test and Fisher's z interval, Spearman's rank coefficient with the t approximation
and Fisher's z applied to the coefficient as an approximation, or Kendall's tau-b with the
normal approximation and its tie-corrected standard error.

One to ten control columns can be held constant. A partial correlation reads the precision
matrix of the pair's correlation matrix with the controls, ``-p_xy / sqrt(p_xx p_yy)``; a
semi-partial (part) correlation regresses the pair's first column on the controls and
correlates the residual with the second. Both are Pearson's coefficient only, and their t
test and Fisher z interval carry ``n - 2 - c`` and ``n - 3 - c`` in place of ``n - 2`` and
``n - 3``. The pairwise p-values can be adjusted for multiple comparisons with Holm's,
Bonferroni's or Benjamini-Hochberg's method; an adjustment changes no coefficient and no
interval.

A p-value is a statement of evidence, never a statement of proof. A coefficient measures a
linear association for Pearson and a monotone one for the rank methods, so a strong curved
relationship can read near 0 and a scatter plot is the first thing to read. A pair with fewer
complete rows than its coefficient needs (three, one more for each control column), or with a
column that does not vary, has no coefficient: its test carries no statistic, says why, and
warns, and its cells are left empty.

The result also carries the whole correlation matrix (with 1 on its diagonal) and the table of
pairs; the pairs are drawn as scatter plots when there are at most four of them.
"""

import math
from collections.abc import Sequence
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import Column
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import AuditCheck, Verdict
from curvestudio.tools._wording import joined, num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    assumption,
    check_level,
    list_excluded,
    p_text,
    pairs,
)
from curvestudio.tools.stats._display import (
    Cell,
    ColumnKind,
    FloatArray,
    ScatterPlot,
    Table,
    stride,
)
from curvestudio.tools.stats._tables import bonferroni, fdr_bh, holm, table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

Method = Literal["pearson", "spearman", "kendall"]
Part = Literal["none", "partial", "semipartial"]
Correction = Literal["none", "holm", "bonferroni", "fdr_bh"]

MIN_COLUMNS = 2
MAX_COLUMNS = 20
MIN_PAIRS = 3
"""The fewest complete rows a coefficient is computed from."""
MAX_CONTROLS = 10
"""The most control columns a partial or semi-partial correlation holds constant."""

METHODS: dict[str, str] = {
    "pearson": "Pearson correlation, t test, two-sided",
    "spearman": "Spearman rank correlation, t test on the ranks",
    "kendall": "Kendall's tau-b, normal approximation",
}
"""Each coefficient's test, as the methods text names it."""

COEFFICIENT_LABELS: dict[str, str] = {
    "pearson": "Pearson correlation",
    "spearman": "Spearman correlation",
    "kendall": "Kendall's tau-b",
}
"""Each coefficient's estimate label."""

PART_LABELS: dict[str, str] = {
    "partial": "Partial correlation",
    "semipartial": "Semipartial correlation",
}
"""Each controlled coefficient's estimate label."""

NULL_HYPOTHESES: dict[str, str] = {
    "pearson": "the two columns are not associated, so their Pearson correlation is 0",
    "spearman": "the two columns are not associated, so their Spearman correlation is 0",
    "kendall": "the two columns are not associated, so their Kendall tau-b is 0",
}
"""Each test's null hypothesis, in words."""

CORRECTION_NAMES: dict[str, str] = {
    "none": "none",
    "holm": "Holm",
    "bonferroni": "Bonferroni",
    "fdr_bh": "Benjamini-Hochberg",
}
"""Each correction's name in the words a person reads."""

_UNIT_MARGIN = 1e-12
"""How far a coefficient is held from -1 and 1 before Fisher's z transformation."""


class CorrelationRequest(BaseModel):
    """The columns to correlate, the coefficient, the controls and the confidence level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: tuple[Column, ...] = Field(
        description=("The two to twenty numeric columns whose pairwise correlations are computed."),
    )
    method: Method = Field(
        default="pearson",
        description=(
            "The coefficient: pearson for a linear association, spearman for a rank one with "
            "the t approximation, or kendall for tau-b with the normal approximation."
        ),
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of every interval, between 0 and 1.",
    )
    control: tuple[Column, ...] | None = Field(
        default=None,
        description=(
            "One to ten numeric columns to hold constant; give part='partial' or "
            "'semipartial' to say how they are held. None keeps the ordinary correlation."
        ),
    )
    part: Part = Field(
        default="none",
        description=(
            "What the control columns do: none keeps the ordinary correlation, partial "
            "correlates the two columns once the controls are held constant, and semipartial "
            "correlates the first column's residual with the second. Pearson only."
        ),
    )
    correction: Correction = Field(
        default="none",
        description=(
            "How the pairwise p-values are adjusted for multiple comparisons: none, holm, "
            "bonferroni or fdr_bh (Benjamini-Hochberg)."
        ),
    )


class _Measured(NamedTuple):
    """One pair's coefficient, with its interval and the p-value of its test."""

    coefficient: float
    lower: float | None
    upper: float | None
    se: float | None
    p_value: float


class _Pair(NamedTuple):
    """One pair as the result shows it: its rows, its coefficient and why it has none."""

    left_index: int
    right_index: int
    left: str
    right: str
    n: int
    x: FloatArray
    y: FloatArray
    coefficient: float | None
    lower: float | None
    upper: float | None
    se: float | None
    p_value: float | None
    reason: str | None
    df: float | None
    adjusted_p: float | None = None


def _fisher_interval(
    r: float, n: int, level: float, controls: int = 0
) -> tuple[float | None, float | None]:
    """The Fisher z interval for a correlation coefficient, or none from too few rows.

    The coefficient is held just inside -1 and 1, so a perfect linear relationship still
    gives a finite interval. The transformation needs ``n - 3`` in its denominator, so a pair
    of three complete rows has no interval; each control column held constant takes one more
    from that denominator, so ``controls`` gives ``n - 3 - controls``.
    """
    if n - controls <= 3:
        return None, None
    clipped = float(np.clip(r, -1.0 + _UNIT_MARGIN, 1.0 - _UNIT_MARGIN))
    z = math.atanh(clipped)
    half = float(scipy_stats.norm.ppf(1.0 - (1.0 - level) / 2.0)) / math.sqrt(n - 3 - controls)
    return math.tanh(z - half), math.tanh(z + half)


def _tie_counts(values: FloatArray) -> tuple[int, int, int]:
    """The tie counts of one column: tied pairs, tied triples and the weighted sum.

    These are the ``x0``, ``x1`` and ``xtie`` counts of Kendall's normal approximation, read
    from the sizes of the groups of equal values.
    """
    _values, counts = np.unique(np.asarray(values, dtype=np.float64), return_counts=True)
    tied = counts[counts > 1].astype(np.int64)
    tied_pairs = int((tied * (tied - 1) // 2).sum())
    tied_triples = int((tied * (tied - 1) * (tied - 2)).sum())
    weighted = int((tied * (tied - 1) * (2 * tied + 5)).sum())
    return tied_pairs, tied_triples, weighted


def _tau_b_se(x: FloatArray, y: FloatArray) -> float:
    """The standard error of Kendall's tau-b under the normal approximation, with ties.

    This is the tie-corrected variance Kendall (1970) gives, as SciPy applies it, divided by
    the tau-b normalising constant.
    """
    n = int(x.size)
    total = n * (n - 1) // 2
    x_tied, x_triples, x_weighted = _tie_counts(x)
    y_tied, y_triples, y_weighted = _tie_counts(y)
    m = n * (n - 1.0)
    variance = (
        (m * (2 * n + 5) - x_weighted - y_weighted) / 18
        + (2 * x_tied * y_tied) / m
        + x_triples * y_triples / (9 * m * (n - 2))
    )
    return math.sqrt(variance / ((total - x_tied) * (total - y_tied)))


def _coefficient(x: FloatArray, y: FloatArray, method: Method, level: float) -> _Measured:
    """One pair's coefficient with its interval and the p-value of its test.

    Pearson and Spearman use Fisher's z for the interval; Kendall's tau-b uses the normal
    approximation with its tie-corrected standard error, held within -1 and 1.
    """
    check_level(level)
    if method == "pearson":
        found = scipy_stats.pearsonr(x, y)
        r = float(found.statistic)
        lower, upper = _fisher_interval(r, int(x.size), level)
        return _Measured(
            coefficient=r,
            lower=lower,
            upper=upper,
            se=None,
            p_value=float(found.pvalue),
        )
    if method == "spearman":
        found = scipy_stats.spearmanr(x, y)
        rho = float(found.statistic)
        lower, upper = _fisher_interval(rho, int(x.size), level)
        return _Measured(
            coefficient=rho,
            lower=lower,
            upper=upper,
            se=None,
            p_value=float(found.pvalue),
        )
    found = scipy_stats.kendalltau(x, y, variant="b", method="asymptotic")
    tau = float(found.statistic)
    se = _tau_b_se(x, y)
    quantile = float(scipy_stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    return _Measured(
        coefficient=tau,
        lower=max(-1.0, tau - quantile * se),
        upper=min(1.0, tau + quantile * se),
        se=se,
        p_value=float(found.pvalue),
    )


def _precision(correlation: FloatArray) -> FloatArray:
    """The inverse of a correlation matrix, refused as collinear when it has none.

    Raises:
        ToolError: ``COLLINEAR`` when the matrix is singular.
    """
    try:
        inverse = np.linalg.inv(correlation)
    except np.linalg.LinAlgError as exc:
        raise ToolError(
            "COLLINEAR",
            "the correlation matrix of a pair with its control columns is singular, so the "
            "correlation holding them constant is undefined",
        ) from exc
    return np.asarray(inverse, dtype=np.float64)


def _residual(values: FloatArray, controls: FloatArray) -> FloatArray:
    """The residual of ``values`` after a least-squares regression on ``controls`` and a
    constant."""
    design = np.column_stack((np.ones(values.size), controls))
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    return np.asarray(values - design @ coefficients, dtype=np.float64)


def _partial(x: FloatArray, y: FloatArray, controls: FloatArray) -> float:
    """The partial correlation of ``x`` and ``y`` given ``controls``.

    It is read from the precision matrix of their correlation matrix:
    ``-p_xy / sqrt(p_xx p_yy)``. With one control this equals
    ``(r_xy - r_xz r_yz) / sqrt((1 - r_xz^2) (1 - r_yz^2))``.

    Raises:
        ToolError: ``COLLINEAR`` when the correlation matrix is singular or a precision
            diagonal is not positive.
    """
    correlation = np.asarray(
        np.corrcoef(np.column_stack((x, y, controls)), rowvar=False), dtype=np.float64
    )
    inverse = _precision(correlation)
    scale = math.sqrt(float(inverse[0, 0]) * float(inverse[1, 1]))
    if not math.isfinite(scale) or scale <= 0.0:
        raise ToolError(
            "COLLINEAR",
            "the pair and its control columns are linearly dependent, so the correlation "
            "holding them constant is undefined",
        )
    return float(-inverse[0, 1] / scale)


def _semipartial(x: FloatArray, y: FloatArray, controls: FloatArray) -> float:
    """The semi-partial (part) correlation of ``x`` with ``y``.

    ``x`` is regressed on the controls and a constant, and the residual is correlated with
    ``y``.

    Raises:
        ToolError: ``COLLINEAR`` when the controls reproduce ``x`` exactly.
    """
    residual = _residual(x, controls)
    if float(np.ptp(residual)) == 0.0:
        raise ToolError(
            "COLLINEAR",
            "the control columns reproduce the pair's first column exactly, so the "
            "semi-partial correlation is undefined",
        )
    return float(scipy_stats.pearsonr(residual, y).statistic)


def _t_p_value(coefficient: float, df: float, residual_fraction: float) -> float:
    """The two-sided p-value of a coefficient's t test on ``df`` degrees of freedom.

    ``residual_fraction`` is the share of the outcome's variance the test's model leaves
    unexplained; the t statistic is ``coefficient * sqrt(df / residual_fraction)``.
    """
    if residual_fraction <= 0.0 or abs(coefficient) >= 1.0:
        return 0.0
    t = coefficient * math.sqrt(df / residual_fraction)
    return float(2.0 * scipy_stats.t.sf(abs(t), df))


def _full_r_squared(y: FloatArray, x: FloatArray, controls: FloatArray) -> float:
    """The share of ``y``'s variance that ``x`` and the controls explain together."""
    design = np.column_stack((np.ones(y.size), x, controls))
    coefficients = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coefficients
    total = float(np.sum((y - np.mean(y)) ** 2))
    if total <= 0.0:
        return 0.0
    return 1.0 - float(np.sum(residual**2)) / total


def _controlled(
    x: FloatArray, y: FloatArray, controls: FloatArray, part: Part, level: float
) -> _Measured:
    """One pair's partial or semi-partial coefficient, with its interval and t test.

    Both use ``n - 2 - c`` degrees of freedom and the Fisher z interval on ``n - 3 - c``,
    where ``c`` is the number of control columns.
    """
    count = int(controls.shape[1])
    df = float(x.size - 2 - count)
    if part == "partial":
        coefficient = _partial(x, y, controls)
        residual_fraction = 1.0 - coefficient * coefficient
    else:
        coefficient = _semipartial(x, y, controls)
        residual_fraction = 1.0 - _full_r_squared(y, x, controls)
    lower, upper = _fisher_interval(coefficient, int(x.size), level, count)
    return _Measured(
        coefficient=coefficient,
        lower=lower,
        upper=upper,
        se=None,
        p_value=_t_p_value(coefficient, df, residual_fraction),
    )


def _constant(name: str, values: FloatArray) -> str | None:
    """``name`` when ``values`` does not vary, and ``None`` when it does."""
    return name if float(np.min(values)) == float(np.max(values)) else None


def _without_coefficient(
    left_index: int,
    right_index: int,
    left: Column,
    right: Column,
    n: int,
    x: FloatArray,
    y: FloatArray,
    reason: str,
) -> _Pair:
    """A pair whose coefficient cannot be computed, with the reason and empty cells."""
    return _Pair(
        left_index=left_index,
        right_index=right_index,
        left=left.name,
        right=right.name,
        n=n,
        x=x,
        y=y,
        coefficient=None,
        lower=None,
        upper=None,
        se=None,
        p_value=None,
        reason=reason,
        df=None,
    )


def _row_reason(name: str, n: int, controls: int) -> str:
    """Why a pair with ``n`` complete rows has no coefficient when ``controls`` are held."""
    if not controls:
        return (
            f"the pair {name} has {n} complete {'row' if n == 1 else 'rows'}, and a "
            f"coefficient needs at least {MIN_PAIRS}"
        )
    needed = MIN_PAIRS + controls
    return (
        f"the pair {name} has {n} complete {'row' if n == 1 else 'rows'}, and a correlation "
        f"holding {controls} control {'column' if controls == 1 else 'columns'} constant "
        f"needs at least {needed}"
    )


def _pair(
    left_index: int,
    right_index: int,
    left: Column,
    right: Column,
    method: Method,
    level: float,
    part: Part,
    controls: Sequence[Column],
) -> _Pair:
    """One pair, aligned on its complete rows, with its coefficient or the reason it has none."""
    pairing = pairs(left, right, *controls)
    x = pairing.columns[0].values
    y = pairing.columns[1].values
    n = int(x.size)
    if n < MIN_PAIRS + len(controls):
        reason = _row_reason(f"{left.name!r} with {right.name!r}", n, len(controls))
        return _without_coefficient(left_index, right_index, left, right, n, x, y, reason)
    constant = _constant(left.name, x)
    if constant is None:
        constant = _constant(right.name, y)
    if constant is not None:
        reason = (
            f"the column {constant!r} holds one value repeated, so a correlation with it is "
            "undefined"
        )
        return _without_coefficient(left_index, right_index, left, right, n, x, y, reason)
    if controls:
        for control, aligned in zip(controls, pairing.columns[2:], strict=True):
            constant = _constant(control.name, aligned.values)
            if constant is not None:
                reason = (
                    f"the control column {constant!r} holds one value repeated, so a "
                    f"{PART_LABELS[part].lower()} holding it constant is undefined"
                )
                return _without_coefficient(left_index, right_index, left, right, n, x, y, reason)
    if part == "none":
        measured = _coefficient(x, y, method, level)
        df = None if method == "kendall" else float(n - 2)
    else:
        control_values = np.column_stack([column.values for column in pairing.columns[2:]])
        measured = _controlled(x, y, control_values, part, level)
        df = float(n - 2 - len(controls))
    return _Pair(
        left_index=left_index,
        right_index=right_index,
        left=left.name,
        right=right.name,
        n=n,
        x=x,
        y=y,
        coefficient=measured.coefficient,
        lower=measured.lower,
        upper=measured.upper,
        se=measured.se,
        p_value=measured.p_value,
        reason=None,
        df=df,
    )


def _coefficient_label(method: Method, part: Part) -> str:
    """The estimate's label for the coefficient the request asked for."""
    return COEFFICIENT_LABELS[method] if part == "none" else PART_LABELS[part]


def _sentence_label(method: Method, part: Part) -> str:
    """The coefficient as a sentence names it: a proper name where the coefficient has one."""
    if part == "partial":
        return "partial correlation"
    if part == "semipartial":
        return "semipartial correlation"
    return COEFFICIENT_LABELS[method]


def _method_text(method: Method, part: Part, correction: Correction) -> str:
    """The test's method, naming the controls it held and the adjustment it carries."""
    if part == "none":
        text = METHODS[method]
    elif part == "partial":
        text = "Partial correlation given the control columns, t test, two-sided"
    else:
        text = "Semipartial correlation given the control columns, t test, two-sided"
    if correction != "none":
        text = f"{text}, with {CORRECTION_NAMES[correction]} adjustment"
    return text


def _null_hypothesis(method: Method, part: Part) -> str:
    """The test's null hypothesis, naming what was held constant where it was."""
    if part == "partial":
        return (
            "the two columns are not associated once the control columns are held constant, "
            "so their partial correlation is 0"
        )
    if part == "semipartial":
        return (
            "the two columns are not associated once the first column's control columns are "
            "removed, so their semipartial correlation is 0"
        )
    return NULL_HYPOTHESES[method]


def _test(pair: _Pair, method: Method, part: Part, correction: Correction) -> HypothesisTest:
    """One pair's test, with the coefficient and its interval beside the p-value."""
    effect = None
    if pair.coefficient is not None:
        effect = Estimate(
            label=_coefficient_label(method, part),
            value=pair.coefficient,
            se=pair.se,
            lower=pair.lower,
            upper=pair.upper,
        )
    return HypothesisTest(
        name=f"{pair.left} with {pair.right}",
        method=_method_text(method, part, correction),
        null_hypothesis=_null_hypothesis(method, part),
        statistic=pair.coefficient,
        df=pair.df,
        p_value=pair.p_value,
        p_value_text=p_text(pair.p_value),
        effect=effect,
        reason=pair.reason,
    )


def _correct(
    tests: tuple[HypothesisTest, ...], correction: Correction
) -> tuple[HypothesisTest, ...]:
    """The tests with the correction's adjusted p-values; ``none`` leaves them as they are."""
    if correction == "holm":
        return holm(tests)
    if correction == "bonferroni":
        return bonferroni(tests)
    if correction == "fdr_bh":
        return fdr_bh(tests)
    return tests


def _matrix(
    columns: Sequence[Column], measured: Sequence[_Pair], part: Part, controls: Sequence[Column]
) -> Table:
    """The correlation matrix: a text column of names, then one number column per column.

    A partial correlation and an ordinary one are symmetric, so a coefficient fills both
    cells of its pair; a semi-partial one is directional, so it fills only the cell whose row
    is the residualised column.
    """
    keys: list[tuple[str, str, ColumnKind]] = [("column", "Column", "text")]
    keys.extend((f"c{index}", column.name, "number") for index, column in enumerate(columns))
    size = len(columns)
    grid: list[list[Cell]] = [
        [1.0 if row == column else None for column in range(size)] for row in range(size)
    ]
    for pair in measured:
        grid[pair.left_index][pair.right_index] = pair.coefficient
        if part != "semipartial":
            grid[pair.right_index][pair.left_index] = pair.coefficient
    note = None
    if controls:
        held = joined([column.name for column in controls])
        if part == "partial":
            note = (
                f"Each cell is the partial correlation of its row column with its column "
                f"column, holding {held} constant."
            )
        else:
            note = (
                f"Each cell in the upper triangle is the semipartial correlation of its row "
                f"column, with {held} regressed out, against its column column."
            )
    rows = [(column.name, *grid[index]) for index, column in enumerate(columns)]
    return table("Correlation matrix", keys, rows, note=note)


def _reported_p(pair: _Pair) -> float | None:
    """The p-value the result shows for a pair: the adjusted one where there is one."""
    return pair.adjusted_p if pair.adjusted_p is not None else pair.p_value


def _pairs_table(measured: Sequence[_Pair], correction: Correction, family: int) -> Table:
    """One row per pair: its two columns, its complete rows, its coefficient and p-value."""
    columns: tuple[tuple[str, str, ColumnKind], ...] = (
        ("x", "X", "text"),
        ("y", "Y", "text"),
        ("n", "n", "int"),
        ("coefficient", "Coefficient", "number"),
        ("lower", "Lower", "number"),
        ("upper", "Upper", "number"),
        ("p", "p", "p_value"),
    )
    note = None
    if correction != "none":
        noun = "test" if family == 1 else "tests"
        note = (
            f"The p-values carry the {CORRECTION_NAMES[correction]} adjustment over {family} "
            f"{noun}; the coefficients and intervals are unadjusted."
        )
    return table(
        "Pairs",
        columns,
        (
            (
                pair.left,
                pair.right,
                pair.n,
                pair.coefficient,
                pair.lower,
                pair.upper,
                _reported_p(pair),
            )
            for pair in measured
        ),
        note=note,
    )


def _scatter(pair: _Pair) -> ScatterPlot:
    """One pair's points, cut by :func:`stride` with the same indices on both axes."""
    shown_x, note = stride(np.asarray(pair.x, dtype=np.float64))
    shown_y, _ = stride(np.asarray(pair.y, dtype=np.float64))
    return ScatterPlot(
        title=f"Scatter plot of {pair.left} against {pair.right}",
        x_label=pair.left,
        y_label=pair.right,
        x=tuple(float(value) for value in shown_x),
        y=tuple(float(value) for value in shown_y),
        note=note,
    )


def _plots(measured: Sequence[_Pair]) -> tuple[ScatterPlot, ...]:
    """A scatter plot for each pair when there are at most four of them, none otherwise."""
    return () if len(measured) > 4 else tuple(_scatter(pair) for pair in measured)


def _assumptions(method: Method) -> tuple[AuditCheck, ...]:
    """What a coefficient cannot check: independence, and the shape it measures."""
    shape = "linear" if method == "pearson" else "monotone"
    return (
        assumption(
            "independence",
            "Independence cannot be read from two columns",
            Verdict.NOT_APPLICABLE,
            "A pair of columns records no order in time and no repeated measure, which is what "
            "independence would have to be read from.",
            next_step=(
                "Check how the rows were collected: a time order or repeated measures make them "
                "dependent, and the p-values then do not carry their usual meaning."
            ),
        ),
        assumption(
            "association_shape",
            f"A {shape} association is what the coefficient measures",
            Verdict.NOT_APPLICABLE,
            f"A correlation coefficient measures a {shape} association only; a strong curved "
            "relationship can give a coefficient near 0.",
            next_step="Look at a scatter plot of each pair before reading its coefficient.",
        ),
    )


def _evidence(p_value: float) -> str:
    """What a p-value says about the null hypothesis, as a clause of evidence."""
    if p_value >= 0.05:
        return "the data are consistent with no association"
    if p_value >= 0.001:
        return "the data show evidence of an association"
    return "the data show strong evidence of an association"


def _defined_coefficient(pair: _Pair) -> float:
    """The coefficient of a pair known to have one, for the words that read it."""
    assert pair.coefficient is not None
    return float(pair.coefficient)


def _interpretation(
    measured: Sequence[_Pair],
    method: Method,
    level: float,
    part: Part,
    controls: Sequence[Column],
    correction: Correction,
    family: int,
) -> str:
    """One to three sentences: the strongest pair, the rest, and the pairs with no coefficient."""
    defined = [pair for pair in measured if pair.coefficient is not None]
    label = _sentence_label(method, part)
    if not defined:
        count = len(measured)
        return (
            f"None of the {count} {'pair has' if count == 1 else 'pairs have'} the "
            f"{MIN_PAIRS + len(controls)} complete rows a coefficient needs, so no association "
            "is reported."
        )
    strongest = max(defined, key=lambda pair: abs(_defined_coefficient(pair)))
    coefficient = _defined_coefficient(strongest)
    p_value = _reported_p(strongest)
    assert p_value is not None
    if strongest.lower is None or strongest.upper is None:
        interval = "with no interval from so few complete rows"
    else:
        interval = (
            f"with a {num(level * 100)} % interval from {num(strongest.lower)} to "
            f"{num(strongest.upper)}"
        )
    test = "the test"
    if controls and strongest.df is not None:
        test = f"the test on {num(strongest.df)} degrees of freedom"
    sentences = [
        f"The {label} of {strongest.left} with {strongest.right} is "
        f"{num(coefficient)}, {interval}, and {test} gives {p_text(p_value)}; "
        f"{_evidence(p_value)}."
    ]
    others = [pair for pair in defined if pair is not strongest]
    if others:
        values = [_defined_coefficient(pair) for pair in others]
        sentences.append(
            f"The other {len(others)} {'pair gives' if len(others) == 1 else 'pairs give'} "
            f"coefficients from {num(min(values))} to {num(max(values))}."
        )
    if controls:
        held = joined([column.name for column in controls])
        sentences.append(f"The correlation holds {held} constant.")
    if correction != "none":
        noun = "test" if family == 1 else "tests"
        sentences.append(
            f"The p-values carry the {CORRECTION_NAMES[correction]} adjustment over {family} "
            f"{noun}."
        )
    missing = len(measured) - len(defined)
    if missing:
        subject = (
            "pair could not be computed and is"
            if missing == 1
            else ("pairs could not be computed and are")
        )
        sentences.append(f"{missing} {subject} listed in the warnings.")
    return " ".join(sentences)


def _control_methods(part: Part, controls: Sequence[Column]) -> str:
    """The methods text for the control columns a controlled correlation holds constant."""
    held = joined([column.name for column in controls])
    count = len(controls)
    if part == "partial":
        how = (
            "The partial correlation of a pair, on Pearson's coefficient, holds those columns "
            "constant and is read from the precision matrix of the pair's correlation matrix "
            "with them, as -p_xy / sqrt(p_xx p_yy); with one control this is "
            "(r_xy - r_xz r_yz) / sqrt((1 - r_xz^2) (1 - r_yz^2))."
        )
    else:
        how = (
            "The semi-partial (part) correlation of a pair, on Pearson's coefficient, regresses "
            "the pair's first column on those columns and correlates the residual with the "
            "second column."
        )
    return (
        f"It holds {held} constant. {how} The t test uses n - 2 - c degrees of freedom and "
        f"the Fisher z interval uses n - 3 - c, where c is the number of control columns "
        f"({count}); the interval needs at least c + 4 complete pairs."
    )


def _correction_methods(correction: Correction, family: int) -> str:
    """The methods text for the adjustment the pairwise p-values carry."""
    subject = "test that carries" if family == 1 else "tests that carry"
    return (
        f"The pairwise p-values carry the {CORRECTION_NAMES[correction]} adjustment over the "
        f"{family} {subject} one; the adjustment changes no coefficient and no interval."
    )


def _methods(request: CorrelationRequest, controls: Sequence[Column], family: int) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    if controls:
        common = (
            "Each pair is computed on the rows complete in both of its columns and every "
            "control column; the counts report the rows complete in every selected column and "
            "control column."
        )
    else:
        common = (
            "Each pair is computed on the rows complete in both of its columns; the counts "
            "report the rows complete in every selected column."
        )
    texts = {
        "pearson": (
            "Pearson's product-moment correlation is tested with the t statistic on n - 2 "
            "degrees of freedom, and its interval is the Fisher z transformation of the "
            "coefficient, which needs at least four complete pairs."
        ),
        "spearman": (
            "Spearman's rank correlation is tested with the t approximation on n - 2 degrees of "
            "freedom, and its interval applies the Fisher z transformation to the coefficient, "
            "an approximation that needs at least four complete pairs."
        ),
        "kendall": (
            "Kendall's tau-b is tested with the normal approximation, using the tie-corrected "
            "standard error of the coefficient, and its interval is the coefficient plus or "
            "minus the normal quantile times that standard error, held within -1 and 1."
        ),
    }
    if controls:
        fragment = f"{common} {_control_methods(request.part, controls)}"
    else:
        fragment = f"{common} {texts[request.method]}"
    if request.correction != "none":
        fragment = f"{fragment} {_correction_methods(request.correction, family)}"
    return fragment


def _controls(request: CorrelationRequest) -> tuple[Column, ...]:
    """The control columns, refusing an inconsistent request before anything is measured.

    Raises:
        ToolError: ``INVALID_OPTION`` when controls are given with ``part="none"``, when a
            controlled correlation is asked for without controls, when more than
            :data:`MAX_CONTROLS` controls are given, or when a controlled correlation is asked
            for with a rank method.
    """
    controls = request.control or ()
    if request.part == "none":
        if controls:
            raise ToolError(
                "INVALID_OPTION",
                "control columns are given, but part='none' would ignore them; choose "
                "part='partial' or part='semipartial'",
            )
        return ()
    if not controls:
        raise ToolError(
            "INVALID_OPTION",
            f"part={request.part!r} holds control columns constant, and none was given",
        )
    if len(controls) > MAX_CONTROLS:
        raise ToolError(
            "INVALID_OPTION",
            f"correlation holds at most {MAX_CONTROLS} control columns constant, not "
            f"{len(controls)}",
        )
    if request.method != "pearson":
        raise ToolError(
            "INVALID_OPTION",
            "partial and semi-partial correlations are Pearson's coefficient only, not "
            f"{request.method}",
        )
    return tuple(controls)


def run_correlation(request: BaseModel) -> ToolResult:
    """Run the correlation tool on its own request."""
    if not isinstance(request, CorrelationRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"correlation takes a CorrelationRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: CorrelationRequest) -> ToolResult:
    """The analysis itself, once the request is known to be this tool's own."""
    check_level(request.level)
    columns = request.columns
    size = len(columns)
    if not MIN_COLUMNS <= size <= MAX_COLUMNS:
        raise ToolError(
            "INVALID_OPTION",
            f"correlation takes between {MIN_COLUMNS} and {MAX_COLUMNS} columns, not {size}",
        )
    controls = _controls(request)
    complete = pairs(*columns, *controls)
    used = int(complete.columns[0].values.size)
    excluded = len(complete.excluded)
    if controls and used < MIN_PAIRS + len(controls):
        raise ToolError(
            "TOO_FEW_ROWS",
            f"holding the {len(controls)} control "
            f"{'column' if len(controls) == 1 else 'columns'} constant leaves {used} complete "
            f"{'row' if used == 1 else 'rows'}, and the correlation needs at least "
            f"{MIN_PAIRS + len(controls)}",
        )
    measured = [
        _pair(
            index,
            other,
            columns[index],
            columns[other],
            request.method,
            request.level,
            request.part,
            controls,
        )
        for index in range(size)
        for other in range(index + 1, size)
    ]
    family = sum(1 for pair in measured if pair.p_value is not None)
    tests = tuple(
        _test(pair, request.method, request.part, request.correction) for pair in measured
    )
    adjusted = _correct(tests, request.correction)
    measured = [
        pair._replace(adjusted_p=test.adjusted_p)
        for pair, test in zip(measured, adjusted, strict=True)
    ]
    listed, unlisted = list_excluded(complete.excluded)
    names = [column.name for column in columns]
    title = f"Correlation of {joined(names)}" if size <= 4 else f"Correlation of {size} columns"
    warnings = tuple(
        f"The pair {pair.left} with {pair.right} has no coefficient: {pair.reason}."
        for pair in measured
        if pair.reason is not None
    )
    return ToolResult(
        tool="correlation",
        title=title,
        level=request.level,
        tests=adjusted,
        assumptions=_assumptions(request.method),
        warnings=warnings,
        interpretation=_interpretation(
            measured,
            request.method,
            request.level,
            request.part,
            controls,
            request.correction,
            family,
        ),
        methods_fragment=_methods(request, controls, family),
        counts=Counts(n_offered=used + excluded, n_used=used, n_excluded=excluded),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(
            _matrix(columns, measured, request.part, controls),
            _pairs_table(measured, request.correction, family),
        ),
        plots=_plots(measured),
    )


TOOLS.register(
    ToolSpec(
        name="correlation",
        family="relationships",
        title="Correlation",
        summary=(
            "Reports the correlation of every pair of the chosen numeric columns, "
            "with an interval and a test."
        ),
        request=CorrelationRequest,
        run=run_correlation,
    )
)
