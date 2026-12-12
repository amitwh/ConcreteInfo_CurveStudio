"""The equivalence test: two one-sided tests (TOST) on a mean or a difference of means.

An equivalence test turns the usual question round. A t test asks whether a difference can be
told apart from zero; failing to tell it apart is not evidence that it is zero. The TOST asks
whether the difference is small enough to call it equivalent within a margin, and it answers
with two one-sided tests. The lower test asks whether the difference lies above the lower
bound, and the upper test asks whether it lies below the upper bound. The larger of their
p-values is the TOST p-value, and equivalence is established when that p-value falls below
``1 - level``, which is the same rule as a ``2 level - 1`` interval for the difference lying
inside the margin.

The difference follows the t tests' convention: the mean of the one-sample test, the mean of
the paired differences with the first column less the second, or the difference of the two
independent means with the first column less the second. The independent test uses Welch's
standard error and Welch-Satterthwaite degrees of freedom, so it assumes neither equal
variances nor equal group sizes.

A p-value is a statement about evidence, never a statement of proof: a TOST p-value below the
level is evidence that the difference lies inside the margin, and one above it is not evidence
that the difference lies outside.
"""

import math
from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import Column
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import AuditCheck, ExcludedRow
from curvestudio.tools._wording import num
from curvestudio.tools.stats._base import (
    Estimate,
    HypothesisTest,
    ToolResult,
    check_level,
    list_excluded,
    p_text,
    pairs,
)
from curvestudio.tools.stats._display import Table
from curvestudio.tools.stats._tables import (
    GroupSummary,
    confidence_interval,
    group_summary,
    group_table,
    table,
)
from curvestudio.tools.stats.means import (
    ONE_SAMPLE_MIN,
    PAIRED_MIN,
    _bounds,
    _completeness,
    _difference,
    _finite_column,
    _independent_statistic,
    _normality,
    _one_sample_statistic,
    _paired_statistic,
    _require_group_size,
    _row_count,
    _sample,
)
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

FEW_ROWS = 10
"""The fewest values a result uses before it warns that the sample is small."""

_KIND_LABEL = "Kind of test"
"""What the kind of comparison is called on a form."""

_MARGIN_LABEL = "Equivalence margin"
"""What the equivalence bound is called on a form."""

_ADJUSTMENT = "TOST (the larger of the two one-sided p-values)"
"""How the TOST p-value relates to the two one-sided p-values."""


class EquivalenceRequest(BaseModel):
    """One TOST equivalence test: what is compared, within which margin, at which level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["one_sample", "paired", "independent"] = Field(
        default="one_sample",
        description=(
            "The comparison: one sample against zero, paired observations, or two independent "
            "groups against zero. The paired and independent differences are the first column "
            "less the second."
        ),
        json_schema_extra={"label": _KIND_LABEL},
    )
    values: Column | None = Field(
        default=None,
        description=(
            "The one-sample test's column. Left empty for the paired and independent tests, "
            "which take two columns."
        ),
    )
    a: Column | None = Field(
        default=None,
        description=(
            "The first column of the paired or independent test. Left empty for the one-sample "
            "test."
        ),
    )
    b: Column | None = Field(
        default=None,
        description=(
            "The second column of the paired or independent test. Left empty for the one-sample "
            "test."
        ),
    )
    margin: float = Field(
        description=(
            "The equivalence bound on the difference scale: the difference is equivalent to zero "
            "when it lies between minus this value and plus this value. It must be greater than "
            "zero."
        ),
        json_schema_extra={"label": _MARGIN_LABEL},
    )
    level: float = Field(
        default=0.95,
        description="The confidence level, between 0 and 1; equivalence is tested at 1 - level.",
    )


class _Tost(NamedTuple):
    """The two one-sided tests and the TOST p-value they combine into."""

    t_low: float
    p_low: float
    t_up: float
    p_up: float
    p_value: float
    established: bool


def run_equivalence(request: BaseModel) -> ToolResult:
    """Run the equivalence test on its own request."""
    if not isinstance(request, EquivalenceRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"equivalence takes an EquivalenceRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: EquivalenceRequest) -> ToolResult:
    """The test itself, once the request is known to be this tool's own."""
    check_level(request.level)
    if not math.isfinite(request.margin) or request.margin <= 0.0:
        raise ToolError(
            "INVALID_OPTION",
            f"the equivalence margin must be a finite number greater than 0, not {request.margin}",
        )
    _check_fields(request)
    if request.kind == "one_sample":
        return _one_sample(request)
    if request.kind == "independent":
        return _independent(request)
    return _paired(request)


def _check_fields(request: EquivalenceRequest) -> None:
    """Refuse a field the chosen kind of test does not take.

    Raises:
        ToolError: ``INVALID_OPTION`` naming the columns that do not fit the kind.
    """
    if request.kind == "one_sample":
        if request.values is None:
            raise ToolError(
                "INVALID_OPTION",
                "the one-sample equivalence test takes the values column, and none was given",
            )
        if request.a is not None or request.b is not None:
            raise ToolError(
                "INVALID_OPTION",
                "the one-sample equivalence test takes the values column, not a or b",
            )
        return
    if request.values is not None:
        raise ToolError(
            "INVALID_OPTION",
            f"the {request.kind} equivalence test takes the a and b columns, not values",
        )
    if request.a is None or request.b is None:
        missing = "a" if request.a is None else "b"
        raise ToolError(
            "INVALID_OPTION",
            "the "
            f"{request.kind} equivalence test takes the a and b columns, and {missing} was "
            "not given",
        )


def _tost(difference: float, se: float, df: float, margin: float, level: float) -> _Tost:
    """The two one-sided tests on ``difference`` against the margin.

    The lower test asks whether the difference lies above ``-margin``, so its statistic is
    ``(difference + margin) / se`` and its p-value is the upper tail. The upper test asks
    whether the difference lies below ``margin``, so its statistic is
    ``(difference - margin) / se`` and its p-value is the lower tail. Equivalence is
    established when the larger of the two p-values is below ``1 - level``.
    """
    t_low = (difference + margin) / se
    t_up = (difference - margin) / se
    p_low = float(scipy_stats.t.sf(t_low, df))
    p_up = float(scipy_stats.t.cdf(t_up, df))
    p_value = max(p_low, p_up)
    return _Tost(
        t_low=t_low,
        p_low=p_low,
        t_up=t_up,
        p_up=p_up,
        p_value=p_value,
        established=p_value < 1.0 - level,
    )


def _equivalence_interval(
    difference: float, se: float, df: float, level: float
) -> tuple[float, float] | None:
    """The interval whose position against the margin matches the TOST.

    It is the interval at ``2 level - 1``. A level of 0.5 or below leaves no such interval,
    and ``None`` is returned: the decision then rests on the p-values alone.
    """
    equivalence_level = 2.0 * level - 1.0
    if equivalence_level <= 0.0:
        return None
    return confidence_interval(difference, se, df, equivalence_level)


def _tests(estimate: Estimate, margin: float, df: float, tost: _Tost) -> tuple[HypothesisTest, ...]:
    """The two one-sided tests and the TOST that combines them, as every surface shows them."""
    band = f"{num(-margin)} to {num(margin)}"
    return (
        HypothesisTest(
            name="Lower one-sided t test",
            method="One-sided t test against the lower equivalence bound",
            null_hypothesis=f"The mean difference is at or below {num(-margin)}.",
            statistic=tost.t_low,
            df=df,
            p_value=tost.p_low,
            p_value_text=p_text(tost.p_low),
            effect=estimate,
            adjusted_p=tost.p_value,
            adjustment=_ADJUSTMENT,
        ),
        HypothesisTest(
            name="Upper one-sided t test",
            method="One-sided t test against the upper equivalence bound",
            null_hypothesis=f"The mean difference is at or above {num(margin)}.",
            statistic=tost.t_up,
            df=df,
            p_value=tost.p_up,
            p_value_text=p_text(tost.p_up),
            effect=estimate,
            adjusted_p=tost.p_value,
            adjustment=_ADJUSTMENT,
        ),
        HypothesisTest(
            name="TOST equivalence test",
            method="Two one-sided tests (TOST)",
            null_hypothesis=f"The mean difference lies outside the margin from {band}.",
            statistic=None,
            df=df,
            p_value=tost.p_value,
            p_value_text=p_text(tost.p_value),
            effect=estimate,
        ),
    )


def _difference_table(
    difference_label: str,
    estimate: Estimate,
    margin: float,
    df: float,
    level: float,
    tost: _Tost,
    equivalence_interval: tuple[float, float] | None,
) -> Table:
    """The difference, its standard error, the margin, and the intervals on one scale."""
    se = estimate.se
    assert se is not None
    lower, upper = _bounds(estimate)
    percent = num(level * 100)
    rows: list[tuple[str, float]] = [
        (difference_label, estimate.value),
        ("Standard error", se),
        ("Degrees of freedom", df),
        ("Equivalence margin", margin),
        ("Lower equivalence bound", -margin),
        ("Upper equivalence bound", margin),
        (f"{percent} % interval, lower", lower),
        (f"{percent} % interval, upper", upper),
    ]
    if equivalence_interval is not None:
        equivalence_percent = num((2.0 * level - 1.0) * 100)
        rows.append(
            (f"The TOST's {equivalence_percent} % interval, lower", equivalence_interval[0])
        )
        rows.append(
            (f"The TOST's {equivalence_percent} % interval, upper", equivalence_interval[1])
        )
    rows.append(("TOST p-value", tost.p_value))
    return table(
        "Difference and margin",
        [("quantity", "Quantity", "text"), ("value", "Value", "number")],
        rows,
        note=(
            "The difference, the standard error, the margin and both intervals sit on the same "
            "scale. The interval at the confidence level is a Student t interval; the TOST's "
            "interval is the one whose position against the margin matches the test. The TOST "
            "p-value is the larger of the two one-sided p-values below."
        ),
    )


def _tests_table(df: float, tost: _Tost) -> Table:
    """The two one-sided tests, with their statistics and p-values, and the TOST."""
    return table(
        "One-sided tests",
        [
            ("test", "Test", "text"),
            ("statistic", "t", "number"),
            ("df", "df", "number"),
            ("p", "p", "p_value"),
        ],
        [
            ("Lower one-sided test", tost.t_low, df, tost.p_low),
            ("Upper one-sided test", tost.t_up, df, tost.p_up),
            ("TOST (larger p-value)", None, df, tost.p_value),
        ],
        note=(
            "The lower test's null hypothesis is that the mean difference is at or below the "
            "lower bound; the upper test's is that it is at or above the upper bound. Equivalence "
            "is established when the TOST p-value is below 1 - the confidence level."
        ),
    )


def _warnings(used: int, excluded_rows: tuple[ExcludedRow, ...], kind: str) -> tuple[str, ...]:
    """What a reader should know before trusting the numbers: a small sample and lost rows."""
    found: list[str] = []
    if used < FEW_ROWS:
        unit = "complete pairs" if kind == "paired" else "values"
        verb = "is" if used == 1 else "are"
        found.append(
            f"Only {used:,} {unit} {verb} used; with so few, the interval and the p-values are "
            "wide."
        )
    if excluded_rows:
        count = len(excluded_rows)
        if count == 1:
            found.append("1 row was left out of the test; it is listed with the result.")
        else:
            found.append(
                f"{count:,} rows were left out of the test; they are listed with the result."
            )
    return tuple(found)


def _words(
    subject: str,
    estimate: Estimate,
    margin: float,
    level: float,
    tost: _Tost,
    equivalence_interval: tuple[float, float] | None,
) -> str:
    """One to three sentences: the estimate, the two tests and the decision."""
    percent = num(level * 100)
    lower, upper = _bounds(estimate)
    first = (
        f"{subject[0].upper()}{subject[1:]} is {num(estimate.value)} with a {percent} % interval "
        f"from {num(lower)} to {num(upper)}."
    )
    second = (
        f"The lower one-sided test gives {p_text(tost.p_low)} and the upper gives "
        f"{p_text(tost.p_up)}; the TOST takes the larger of the two, {p_text(tost.p_value)}."
    )
    decision = (
        f"At the {percent} % confidence level the data are consistent with equivalence within a "
        f"margin of {num(-margin)} to {num(margin)}"
        if tost.established
        else f"At the {percent} % confidence level the data are not consistent with equivalence "
        f"within a margin of {num(-margin)} to {num(margin)}"
    )
    if equivalence_interval is None:
        return f"{first} {second} {decision}."
    equivalence_percent = num((2.0 * level - 1.0) * 100)
    interval = (
        f" The {equivalence_percent} % interval for the difference, from "
        f"{num(equivalence_interval[0])} to {num(equivalence_interval[1])}, "
        f"{'lies inside' if tost.established else 'is not contained in'} the margin."
    )
    return f"{first} {second} {decision}.{interval}"


def _interval_rule(level: float) -> str:
    """The sentence that ties the level to the interval the TOST reads, or nothing below 0.5."""
    if level <= 0.5:
        return ""
    return (
        f", which is the same as the {num((2.0 * level - 1.0) * 100)} % interval for the "
        "difference lying inside the margin"
    )


def _one_sample_methods(label: str, level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        f"Two one-sided tests (TOST) at the {num(level * 100)} % confidence level test whether "
        f"the mean of {label}, taken as a difference from zero, lies inside an equivalence "
        "margin. Each one-sided test uses a Student t reference on n - 1 degrees of freedom, and "
        f"equivalence is established when the larger of the two one-sided p-values is below "
        f"{num(1.0 - level)}{_interval_rule(level)}. Shapiro-Wilk's W test checks normality of "
        "the values."
    )


def _paired_methods(level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        f"Two one-sided tests (TOST) at the {num(level * 100)} % confidence level test whether "
        "the mean of the paired differences, the first column less the second, lies inside an "
        "equivalence margin. Each one-sided test uses a Student t reference on n - 1 degrees of "
        f"freedom, and equivalence is established when the larger of the two one-sided p-values "
        f"is below {num(1.0 - level)}{_interval_rule(level)}. Shapiro-Wilk's W test checks "
        "normality of the differences."
    )


def _independent_methods(level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        f"Two one-sided tests (TOST) at the {num(level * 100)} % confidence level test whether "
        "the difference of the means, the first column less the second, lies inside an "
        "equivalence margin. Each one-sided test uses Welch's standard error and "
        f"Welch-Satterthwaite degrees of freedom, and equivalence is established when the larger "
        f"of the two one-sided p-values is below {num(1.0 - level)}{_interval_rule(level)}. "
        "Shapiro-Wilk's W test checks normality of each group."
    )


def _assemble(
    *,
    title: str,
    difference_label: str,
    subject: str,
    difference: float,
    se: float,
    df: float,
    margin: float,
    level: float,
    kind: str,
    used: int,
    excluded_rows: tuple[ExcludedRow, ...],
    summaries: tuple[GroupSummary, ...],
    assumptions: tuple[AuditCheck, ...],
    methods_fragment: str,
) -> ToolResult:
    """The result every form of the test builds, from the numbers its kind gives it."""
    tost = _tost(difference, se, df, margin, level)
    estimate = _difference(difference_label, difference, se, df, level)
    equivalence_interval = _equivalence_interval(difference, se, df, level)
    listed, unlisted = list_excluded(excluded_rows)
    return ToolResult(
        tool="equivalence",
        title=title,
        level=level,
        estimates=(estimate,),
        tests=_tests(estimate, margin, df, tost),
        assumptions=assumptions,
        warnings=_warnings(used, excluded_rows, kind),
        interpretation=_words(subject, estimate, margin, level, tost, equivalence_interval),
        methods_fragment=methods_fragment,
        counts=_row_count(used, len(excluded_rows)),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(
            group_table(summaries, level=level),
            _difference_table(
                difference_label, estimate, margin, df, level, tost, equivalence_interval
            ),
            _tests_table(df, tost),
        ),
    )


def _one_sample(request: EquivalenceRequest) -> ToolResult:
    """The one-sample equivalence test."""
    assert request.values is not None
    pairing = pairs(request.values)
    column = pairing.columns[0]
    sample = _sample(column.name, column.values)
    if sample.n < ONE_SAMPLE_MIN:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the one-sample equivalence test needs at least {ONE_SAMPLE_MIN} values, and the "
            f"column {column.name!r} holds {sample.n}",
        )
    # The two-sided statistic is not used: the one-sided tests replace it. Reading it through
    # the t tests' helper keeps the standard error, the degrees of freedom and the refusal of
    # a constant column the same.
    statistic = _one_sample_statistic(sample, 0.0)
    return _assemble(
        title=(f"Equivalence test of {sample.label} within a margin of {num(request.margin)}"),
        difference_label=f"Mean of {sample.label} less zero",
        subject=f"the mean of {sample.label}",
        difference=sample.mean,
        se=statistic.se,
        df=statistic.df,
        margin=request.margin,
        level=request.level,
        kind="one_sample",
        used=sample.n,
        excluded_rows=pairing.excluded,
        summaries=(group_summary(sample.label, sample.values),),
        assumptions=(_normality("normality", sample.label, sample.values),),
        methods_fragment=_one_sample_methods(sample.label, request.level),
    )


def _paired(request: EquivalenceRequest) -> ToolResult:
    """The paired equivalence test, on the first column less the second."""
    assert request.a is not None and request.b is not None
    pairing = pairs(request.a, request.b)
    left, right = pairing.columns
    label = f"{left.name} less {right.name}"
    sample = _sample(f"differences, {label}", left.values - right.values)
    if sample.n < PAIRED_MIN:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the paired equivalence test needs at least {PAIRED_MIN} complete pairs, and it "
            f"has {sample.n}",
        )
    # As in the one-sample test, the helper gives the standard error and the degrees of
    # freedom, and refuses differences that do not vary.
    statistic = _paired_statistic(sample, 0.0)
    return _assemble(
        title=(
            f"Equivalence test of {left.name} and {right.name} within a margin of "
            f"{num(request.margin)}"
        ),
        difference_label=f"Mean of the differences, {label}",
        subject=f"the mean of the differences, {label},",
        difference=sample.mean,
        se=statistic.se,
        df=statistic.df,
        margin=request.margin,
        level=request.level,
        kind="paired",
        used=sample.n,
        excluded_rows=pairing.excluded,
        summaries=(
            group_summary(left.name, left.values),
            group_summary(right.name, right.values),
        ),
        assumptions=(
            _normality("normality", "the differences", sample.values, plural=True),
            _completeness(len(pairing.excluded), sample.n, comparable=True),
        ),
        methods_fragment=_paired_methods(request.level),
    )


def _independent(request: EquivalenceRequest) -> ToolResult:
    """Welch's independent two-sample equivalence test."""
    assert request.a is not None and request.b is not None
    # Two independent columns are two samples, not a pairing: each keeps its own rows, so a
    # longer column is not cut down to the shorter one's positions.
    first_values, first_excluded = _finite_column(request.a)
    second_values, second_excluded = _finite_column(request.b)
    first = _sample(request.a.name, first_values)
    second = _sample(request.b.name, second_values)
    _require_group_size(first)
    _require_group_size(second)
    # Welch's standard error and Welch-Satterthwaite degrees of freedom come from the same
    # helper the t tests use; the two-sided statistic it also builds is not reported.
    statistic = _independent_statistic(first, second, 0.0, equal_variances=False)
    excluded_rows = tuple(sorted((*first_excluded, *second_excluded), key=lambda row: row.index))
    return _assemble(
        title=(
            f"Equivalence test of {request.a.name} and {request.b.name} within a margin of "
            f"{num(request.margin)}"
        ),
        difference_label=f"Difference of means, {first.label} less {second.label}",
        subject=f"the difference of the means, {first.label} less {second.label},",
        difference=first.mean - second.mean,
        se=statistic.se,
        df=statistic.df,
        margin=request.margin,
        level=request.level,
        kind="independent",
        used=first.n + second.n,
        excluded_rows=excluded_rows,
        summaries=(
            group_summary(first.label, first.values),
            group_summary(second.label, second.values),
        ),
        assumptions=(
            _normality("normality_first", first.label, first.values),
            _normality("normality_second", second.label, second.values),
        ),
        methods_fragment=_independent_methods(request.level),
    )


TOOLS.register(
    ToolSpec(
        name="equivalence",
        family="means",
        title="Equivalence test (TOST)",
        summary=(
            "Tests whether a mean or a difference of means lies within a margin you "
            "set, using two one-sided tests."
        ),
        request=EquivalenceRequest,
        run=run_equivalence,
    )
)
