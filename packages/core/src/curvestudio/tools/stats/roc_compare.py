"""Two ROC curves compared on the same rows: DeLong's test for correlated areas.

The tool pairs two scores with one two-level outcome by row position and keeps the rows
complete in both scores and in the outcome. The outcome's level that appears second, in the
order of first appearance, is the positive class, and the result names both levels and their
counts. A score can point either way: with ``higher_is_positive`` false both scores are
negated before the analysis, so a lower score is read as positive, and the methods say so.

Each score's area under the curve is the Mann-Whitney probability that a randomly chosen
positive row scores above a randomly chosen negative row, with ties counted as one half. The
difference of the two areas carries DeLong's test for two correlated curves: the placement
values of each curve's positive rows among the negative rows and of its negative rows among
the positive rows give each area's variance and, paired row by row, the covariance between
the two curves. The variance of the difference follows, then the z statistic and its
two-sided p-value, and each area also keeps its own DeLong standard error and normal interval
(DeLong, DeLong and Clarke-Pearson, 1988).

The same rows give both curves, so the test is paired: the covariance is what tells a real
difference in ranking apart from two curves that move together. A ROC curve ranks a score; it
does not establish a diagnosis. Fewer than five rows in either class, or a score that does
not vary, is refused. Every row left out is counted and listed, never dropped without a word.
"""

import math
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import Column, GroupColumn
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import ExcludedRow, Verdict
from curvestudio.tools._wording import num
from curvestudio.tools.stats._base import (
    BoolArray,
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    _Kept,
    _spread,
    assumption,
    check_level,
    levels,
    list_excluded,
    p_text,
)
from curvestudio.tools.stats._display import (
    Cell,
    ColumnKind,
    FloatArray,
    MultiLinePlot,
    Table,
    XYSeries,
    stride,
)
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec
from curvestudio.tools.stats.roc import _Curve, _curve, _placements

MIN_PER_CLASS = 5
"""The fewest rows either class needs for two curves to be compared."""

MIN_DISTINCT = 2
"""A score with one distinct value is a constant, and its curve has no shape."""

WARN_PER_CLASS = 10
"""Fewer rows than this in a class makes the areas unstable enough to warn about."""

_AREA_COLUMNS: tuple[tuple[str, str, ColumnKind], ...] = (
    ("curve", "Curve", "text"),
    ("area", "Area", "number"),
    ("se", "SE", "number"),
    ("lower", "Lower", "number"),
    ("upper", "Upper", "number"),
)


class RocCompareRequest(BaseModel):
    """The two scores, the two-level outcome, the scores' direction and the level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    score_a: Column = Field(
        description=(
            "The first numeric score, whose ability to rank the positive rows above the "
            "negative rows, beside the second score, the comparison measures."
        ),
        json_schema_extra={"label": "Score A"},
    )
    score_b: Column = Field(
        description=(
            "The second numeric score, measured on the same rows as the first, whose area is "
            "compared with the first score's."
        ),
        json_schema_extra={"label": "Score B"},
    )
    outcome: GroupColumn = Field(
        description=(
            "The outcome column, which must hold exactly two labels. The label that appears "
            "second, in the order of first appearance, is the positive class."
        ),
    )
    higher_is_positive: bool = Field(
        default=True,
        description=(
            "Read a higher score as pointing to the positive class, or leave false to read a "
            "lower score as positive; when false both scores are negated before the analysis."
        ),
        json_schema_extra={"label": "A higher score means positive"},
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of the areas' intervals, between 0 and 1.",
    )


class _Cases(NamedTuple):
    """The complete pairs of both scores and the label, and the rows left out."""

    positive: str
    negative: str
    score_a: FloatArray
    score_b: FloatArray
    is_positive: BoolArray
    excluded: tuple[ExcludedRow, ...]
    offered: int


class _CurveStats(NamedTuple):
    """One score's curve, its DeLong placement values, its area and its standard error."""

    curve: _Curve
    v10: FloatArray
    v01: FloatArray
    area: float
    se: float


def _require_levels(outcome: GroupColumn) -> tuple[str, ...]:
    """The outcome's labels in order of first appearance, exactly two of them."""
    found = levels(outcome, minimum=0)
    if len(found) != 2:
        raise ToolError(
            "LEVELS_REQUIRED",
            f"the column {outcome.name!r} holds {len(found)} labels, and a comparison of two "
            "receiver operating characteristic curves needs exactly two",
        )
    return found


def _complete_cases(
    score_a: Column, score_b: Column, outcome: GroupColumn, found: tuple[str, ...]
) -> _Cases:
    """The rows complete in both scores and the outcome, and the rows left out.

    The columns are laid out over every position any of them names, and a position missing in
    the outcome or in a score, or holding a non-finite score, is left out with the reason,
    named after the first column at fault: ``no group label in <outcome>``,
    ``missing in <score>`` or ``not a finite number in <score>``. A row missing in both scores
    is charged to the first score given. The excluded rows come in position order.
    """
    positions = np.unique(np.concatenate([score_a.rows, score_b.rows, outcome.rows]))
    rows = _Kept(positions)
    covered, labels = _spread(positions, outcome.rows, outcome.labels, "")
    rows.drop(~covered, f"no group label in {outcome.name}")
    spread: list[FloatArray] = []
    for score in (score_a, score_b):
        covered, values = _spread(positions, score.rows, score.values, np.nan)
        rows.drop(~covered | np.isnan(values), f"missing in {score.name}")
        rows.drop(np.isinf(values), f"not a finite number in {score.name}")
        spread.append(values)
    kept = rows.kept
    used = labels[kept]
    return _Cases(
        positive=found[1],
        negative=found[0],
        score_a=spread[0][kept],
        score_b=spread[1][kept],
        is_positive=used == found[1],
        excluded=rows.excluded(),
        offered=int(positions.size),
    )


def _curve_stats(scores: FloatArray, is_positive: BoolArray) -> _CurveStats:
    """One score's curve, its DeLong placement values, its area and its standard error.

    The area is the mean of ``V10``, the share of the negative rows each positive row scores
    above, which is the Mann-Whitney probability. The standard error is the square root of
    the two placement-value variances over their counts, DeLong's formula.
    """
    curve = _curve(scores, is_positive)
    positive = scores[is_positive]
    negative = scores[~is_positive]
    v10, v01 = _placements(positive, negative)
    n1, n0 = v10.size, v01.size
    variance = float(np.cov(v10, ddof=1)) / n1 + float(np.cov(v01, ddof=1)) / n0
    return _CurveStats(
        curve=curve,
        v10=v10,
        v01=v01,
        area=float(np.mean(v10)),
        se=math.sqrt(max(variance, 0.0)),
    )


def _paired_covariance(a: _CurveStats, b: _CurveStats) -> float:
    """DeLong's covariance of two areas on the same rows: the paired placements' covariance
    over their counts."""
    n1, n0 = a.v10.size, a.v01.size
    cov10 = float(np.cov(a.v10, b.v10, ddof=1)[0, 1])
    cov01 = float(np.cov(a.v01, b.v01, ddof=1)[0, 1])
    return cov10 / n1 + cov01 / n0


def _percent(level: float) -> str:
    return f"{num(level * 100)} %"


def _direction_words(higher_is_positive: bool) -> str:
    """The direction sentence the methods fragment carries."""
    if higher_is_positive:
        return "A higher score is read as positive for both curves."
    return (
        "A lower score is read as positive for both curves, so both scores were negated "
        "before the analysis."
    )


def _area_table(
    name_a: str,
    area_a: Estimate,
    name_b: str,
    area_b: Estimate,
    difference: Estimate,
    *,
    positive: str,
    negative: str,
    n1: int,
    n0: int,
    level: float,
) -> Table:
    """The two areas and their difference, each with its standard error and interval."""
    rows: list[tuple[Cell, ...]] = [
        (name_a, area_a.value, area_a.se, area_a.lower, area_a.upper),
        (name_b, area_b.value, area_b.se, area_b.lower, area_b.upper),
        ("Difference", difference.value, difference.se, difference.lower, difference.upper),
    ]
    return table(
        "Areas under the curve",
        _AREA_COLUMNS,
        rows,
        note=(
            f"{n1} positive rows ({positive!r}) and {n0} negative rows ({negative!r}). Each "
            f"area's interval is DeLong's normal interval at the {_percent(level)} level; the "
            "difference is the first area minus the second."
        ),
    )


def _comparison_plot(a: _CurveStats, b: _CurveStats, *, name_a: str, name_b: str) -> MultiLinePlot:
    """Both curves on one pair of axes, with the chance line from (0, 0) to (1, 1)."""
    series: list[XYSeries] = []
    note: str | None = None
    for label, curve in ((name_a, a.curve), (name_b, b.curve)):
        x, note_x = stride(curve.fpr)
        y, note_y = stride(curve.tpr)
        note = note or note_x or note_y
        series.append(
            XYSeries(
                label=label,
                x=tuple(float(value) for value in x),
                y=tuple(float(value) for value in y),
            )
        )
    series.append(XYSeries(label="Chance", x=(0.0, 1.0), y=(0.0, 1.0)))
    return MultiLinePlot(
        title="ROC curves",
        x_label="False-positive rate",
        y_label="True-positive rate",
        series=tuple(series),
        note=note,
    )


def _warnings(n1: int, n0: int) -> tuple[str, ...]:
    """Few rows in a class, on either side of the outcome."""
    found: list[str] = []
    if n1 < WARN_PER_CLASS:
        found.append(
            f"Only {n1} positive rows are used, fewer than {WARN_PER_CLASS}; the areas under the "
            "curves may be unstable."
        )
    if n0 < WARN_PER_CLASS:
        found.append(
            f"Only {n0} negative rows are used, fewer than {WARN_PER_CLASS}; the areas under the "
            "curves may be unstable."
        )
    return tuple(found)


def _interpretation(
    name_a: str,
    name_b: str,
    area_a: Estimate,
    area_b: Estimate,
    difference: Estimate,
    test: HypothesisTest,
    *,
    positive: str,
    negative: str,
    n1: int,
    n0: int,
    level: float,
) -> str:
    """Three sentences: the two areas, the difference and its test, and what a curve cannot do."""
    assert area_a.lower is not None and area_a.upper is not None
    assert area_b.lower is not None and area_b.upper is not None
    assert difference.lower is not None and difference.upper is not None
    first = (
        f"The area under the curve is {num(area_a.value)} for {name_a}, with a "
        f"{_percent(level)} interval from {num(area_a.lower)} to {num(area_a.upper)}, and "
        f"{num(area_b.value)} for {name_b}, with a {_percent(level)} interval from "
        f"{num(area_b.lower)} to {num(area_b.upper)}, over {n1} positive rows ({positive!r}) "
        f"and {n0} negative rows ({negative!r})."
    )
    if test.statistic is None or test.p_value is None:
        second = (
            f"The difference, {name_a} minus {name_b}, is {num(difference.value)}, but "
            "DeLong's test could not run because the variance of the difference is zero."
        )
    else:
        second = (
            f"The difference, {name_a} minus {name_b}, is {num(difference.value)}, with a "
            f"{_percent(level)} interval from {num(difference.lower)} to "
            f"{num(difference.upper)}; DeLong's test gives z = {num(test.statistic)} and "
            f"{test.p_value_text}, so a small p is evidence that the two scores rank the rows "
            "differently."
        )
    third = "A ROC curve ranks a score; it does not establish a diagnosis."
    return " ".join((first, second, third))


def _methods(higher_is_positive: bool) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "Two receiver operating characteristic curves are drawn on the same rows, each at every "
        "distinct score, walked from the highest score down, with a tied score given one "
        "threshold. Each area under the curve is the Mann-Whitney probability that a randomly "
        "chosen positive row scores above a randomly chosen negative row, with ties counted as "
        "one half. Each area's interval and the covariance between the two curves follow "
        "DeLong's method for correlated curves: the placement values of the positive rows among "
        "the negative rows and of the negative rows among the positive rows, their variances "
        "and covariance, from which the variance of the difference, the z statistic and its "
        "two-sided p-value follow (DeLong, DeLong and Clarke-Pearson, 1988). "
        f"{_direction_words(higher_is_positive)}"
    )


def run_roc_compare(request: BaseModel) -> ToolResult:
    """Run the ROC curve comparison tool on its own request."""
    if not isinstance(request, RocCompareRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"roccompare takes a RocCompareRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: RocCompareRequest) -> ToolResult:
    """The comparison itself, once the request is known to be this tool's own."""
    check_level(request.level)
    found = _require_levels(request.outcome)
    cases = _complete_cases(request.score_a, request.score_b, request.outcome, found)
    n1 = int(np.count_nonzero(cases.is_positive))
    n0 = int(cases.is_positive.size - n1)
    if n1 < MIN_PER_CLASS or n0 < MIN_PER_CLASS:
        raise ToolError(
            "TOO_FEW_ROWS",
            "a comparison of two receiver operating characteristic curves needs at least "
            f"{MIN_PER_CLASS} rows in each class, and {cases.positive!r} holds {n1} and "
            f"{cases.negative!r} holds {n0}",
        )
    for score, values in ((request.score_a, cases.score_a), (request.score_b, cases.score_b)):
        distinct = int(np.unique(values).size)
        if distinct < MIN_DISTINCT:
            raise ToolError(
                "CONSTANT_COLUMN",
                f"the column {score.name!r} holds {distinct} distinct "
                f"{'value' if distinct == 1 else 'values'} in the rows used, and a curve needs "
                f"at least {MIN_DISTINCT}",
            )

    sign = 1.0 if request.higher_is_positive else -1.0
    first = _curve_stats(sign * cases.score_a, cases.is_positive)
    second = _curve_stats(sign * cases.score_b, cases.is_positive)
    critical = float(scipy_stats.norm.ppf(1.0 - (1.0 - request.level) / 2.0))

    area_a = Estimate(
        label=f"Area under the curve of {request.score_a.name}",
        value=first.area,
        se=first.se,
        lower=first.area - critical * first.se,
        upper=first.area + critical * first.se,
    )
    area_b = Estimate(
        label=f"Area under the curve of {request.score_b.name}",
        value=second.area,
        se=second.se,
        lower=second.area - critical * second.se,
        upper=second.area + critical * second.se,
    )
    difference_value = first.area - second.area
    covariance = _paired_covariance(first, second)
    variance = first.se**2 + second.se**2 - 2.0 * covariance
    se = math.sqrt(max(variance, 0.0))
    difference = Estimate(
        label=f"Difference of the areas ({request.score_a.name} - {request.score_b.name})",
        value=difference_value,
        se=se,
        lower=difference_value - critical * se,
        upper=difference_value + critical * se,
    )

    if se == 0.0:
        if difference_value == 0.0:
            statistic: float | None = 0.0
            p_value: float | None = 1.0
            reason = None
        else:
            statistic = None
            p_value = None
            reason = "the variance of the difference is zero"
    else:
        statistic = difference_value / se
        p_value = float(2.0 * scipy_stats.norm.sf(abs(statistic)))
        reason = None
    test = HypothesisTest(
        name="DeLong's test of two correlated areas",
        method=(
            "DeLong's test for two correlated receiver operating characteristic curves, two-sided"
        ),
        null_hypothesis="the two scores have the same area under the curve",
        statistic=statistic,
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=difference,
        reason=reason,
    )

    excluded, unlisted = list_excluded(cases.excluded)
    used = n1 + n0
    return ToolResult(
        tool="roccompare",
        title=(
            f"ROC curve comparison of {request.score_a.name} and {request.score_b.name} by "
            f"{request.outcome.name}"
        ),
        level=request.level,
        estimates=(area_a, area_b, difference),
        tests=(test,),
        assumptions=(
            assumption(
                "independence",
                "Independence between the rows cannot be read from the columns",
                Verdict.NOT_APPLICABLE,
                "The two scores and the outcome are paired by row, and DeLong's test accounts "
                "for the pairing of the two curves on those rows. Whether the rows are "
                "independent measurements is a fact about how the data were collected, which "
                "the columns cannot record.",
                next_step=(
                    "Check how the rows were collected; dependence between them changes what "
                    "the p-value means."
                ),
            ),
        ),
        warnings=_warnings(n1, n0),
        interpretation=_interpretation(
            request.score_a.name,
            request.score_b.name,
            area_a,
            area_b,
            difference,
            test,
            positive=cases.positive,
            negative=cases.negative,
            n1=n1,
            n0=n0,
            level=request.level,
        ),
        methods_fragment=_methods(request.higher_is_positive),
        counts=Counts(n_offered=cases.offered, n_used=used, n_excluded=len(cases.excluded)),
        excluded=excluded,
        excluded_unlisted=unlisted,
        tables=(
            _area_table(
                request.score_a.name,
                area_a,
                request.score_b.name,
                area_b,
                difference,
                positive=cases.positive,
                negative=cases.negative,
                n1=n1,
                n0=n0,
                level=request.level,
            ),
        ),
        plots=(
            _comparison_plot(
                first,
                second,
                name_a=request.score_a.name,
                name_b=request.score_b.name,
            ),
        ),
    )


TOOLS.register(
    ToolSpec(
        name="roccompare",
        family="measurement",
        title="ROC curve comparison",
        summary=(
            "Compares two scores' areas under the ROC curve on the same rows, by DeLong's test."
        ),
        request=RocCompareRequest,
        run=run_roc_compare,
    )
)
