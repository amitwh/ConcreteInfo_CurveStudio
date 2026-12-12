"""Tests for one proportion and for the difference of two independent proportions.

The outcome column holds 0 and 1, 1 marking the event of interest. The one-sample kind tests
a single proportion against a null value with the exact two-sided binomial test, and gives the
proportion with its Clopper-Pearson exact interval. The independent kind compares two groups
with the pooled two-proportion z test, and gives each proportion, the difference with
Newcombe's hybrid-score interval, and the odds ratio and risk ratio with their intervals. The
first group level, in the order of first appearance, is the reference for every comparison.

A cell that is blank or not a number is left out and listed; a number that is neither 0 nor 1
is refused, since a proportion is read from a binary outcome. The exact one-sample test makes
no normal approximation. The independent z test does, and its result warns whenever an
expected count falls below 5.

A p-value is a statement about evidence, never one of proof: a small one is evidence against
the null hypothesis, and a large one is not evidence that the null is true.
"""

import math
from typing import Literal, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import Column, GroupColumn
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import AuditCheck, Verdict
from curvestudio.tools._wording import num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    aligned,
    assumption,
    check_level,
    levels,
    list_excluded,
    p_text,
    pairs,
)
from curvestudio.tools.stats._display import Table
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

MIN_EXPECTED = 5.0
"""The expected count below which the normal approximation of the z test is in doubt."""

SUCCESS = 1.0
"""The outcome value that marks the event of interest."""

FAILURE = 0.0
"""The outcome value that marks its absence."""


class ProportionRequest(BaseModel):
    """One proportion test: the binary outcome, the comparison, and the level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["one_sample", "independent"] = Field(
        default="one_sample",
        description=(
            "The test: one sample's proportion against the null proportion, or two independent "
            "groups' proportions against each other."
        ),
        json_schema_extra={"label": "Kind of test"},
    )
    outcome: Column = Field(
        description=(
            "The column of 0 and 1 values: 1 marks the outcome and 0 its absence. A cell that "
            "is neither 0 nor 1 is refused; a blank or non-numeric cell is left out and listed."
        ),
    )
    group: GroupColumn | None = Field(
        default=None,
        description=(
            "The grouping column, which must hold exactly two levels. Required for the "
            "independent kind and left empty for the one-sample kind."
        ),
    )
    probability: float = Field(
        default=0.5,
        description="The one-sample null proportion, between 0 and 1.",
        json_schema_extra={"label": "Null proportion"},
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of the intervals, between 0 and 1.",
    )


class _Ratio(NamedTuple):
    """The odds and risk ratio estimates and the warnings their cells call for."""

    estimates: tuple[Estimate, ...]
    warnings: tuple[str, ...]


def _percent(level: float) -> str:
    return f"{num(level * 100)} %"


def _check_probability(probability: float) -> None:
    """Refuse a null proportion outside [0, 1].

    Raises:
        ToolError: ``INVALID_OPTION`` for a probability outside the closed interval.
    """
    if not 0.0 <= probability <= 1.0:
        raise ToolError(
            "INVALID_OPTION", f"the null proportion must lie between 0 and 1, not {probability}"
        )


def _check_binary(values: NDArray[np.float64], name: str) -> None:
    """Refuse an outcome column that holds a value other than 0 or 1.

    The checked values are the rows the tool uses, so a blank or non-numeric cell has already
    been left out and listed, and never reaches here.

    Raises:
        ToolError: ``INVALID_OPTION`` naming the first value that is neither 0 nor 1.
    """
    offending = values[(values != SUCCESS) & (values != FAILURE)]
    if offending.size:
        raise ToolError(
            "INVALID_OPTION",
            f"the column {name!r} holds the value {num(float(offending[0]))}, and a proportion "
            "test takes only 0 and 1; recode the column to 0 and 1",
        )


def _wilson(count: int, total: int, quantile: float) -> tuple[float, float]:
    """The Wilson score interval for a proportion of ``count`` in ``total``."""
    proportion = count / total
    squared = quantile * quantile
    centre = (count + squared / 2.0) / (total + squared)
    half = quantile * math.sqrt(total * proportion * (1.0 - proportion) + squared / 4.0)
    half /= total + squared
    return max(0.0, centre - half), min(1.0, centre + half)


def _newcombe_interval(
    first: int, first_total: int, second: int, second_total: int, level: float
) -> tuple[float, float]:
    """Newcombe's hybrid-score interval for the difference of two independent proportions.

    Each proportion gets a Wilson score interval, and the difference's limits combine them by
    squaring and adding: the lower limit subtracts the first proportion's distance from its
    lower Wilson limit and the second's distance from its upper limit, and the upper limit
    adds the matching distances the other way. ``first`` is the numerator of the first
    proportion and ``first_total`` its denominator; the difference is first minus second.
    """
    quantile = float(scipy_stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    first_proportion = first / first_total
    second_proportion = second / second_total
    first_low, first_high = _wilson(first, first_total, quantile)
    second_low, second_high = _wilson(second, second_total, quantile)
    difference = first_proportion - second_proportion
    lower = difference - math.sqrt(
        (first_proportion - first_low) ** 2 + (second_high - second_proportion) ** 2
    )
    upper = difference + math.sqrt(
        (first_high - first_proportion) ** 2 + (second_proportion - second_low) ** 2
    )
    return max(-1.0, lower), min(1.0, upper)


def _two_proportion_test(
    first: int, first_total: int, second: int, second_total: int
) -> tuple[float | None, float | None, str | None]:
    """The pooled two-sided z test of equal proportions, and why it cannot run when not."""
    pooled = (first + second) / (first_total + second_total)
    error = math.sqrt(pooled * (1.0 - pooled) * (1.0 / first_total + 1.0 / second_total))
    if error == 0.0:
        return (
            None,
            None,
            "every row holds the same outcome in both groups, so the pooled proportion leaves "
            "no standard error to divide by",
        )
    statistic = (first / first_total - second / second_total) / error
    p_value = float(2.0 * scipy_stats.norm.sf(abs(statistic)))
    return float(statistic), p_value, None


def _expected_counts(
    first: int, first_total: int, second: int, second_total: int
) -> tuple[float, float, float, float]:
    """The four expected counts per group when the two proportions are equal."""
    pooled = (first + second) / (first_total + second_total)
    return (
        first_total * pooled,
        first_total * (1.0 - pooled),
        second_total * pooled,
        second_total * (1.0 - pooled),
    )


def _ratio_estimates(
    first: int,
    first_total: int,
    second: int,
    second_total: int,
    first_label: str,
    second_label: str,
    level: float,
) -> _Ratio:
    """The odds ratio and risk ratio, each with its interval, and the warnings they call for.

    The reference cell is the first group level with the outcome 1. The odds ratio's interval
    is Wald's on the log scale; the risk ratio's is Katz's log interval. An estimate the table
    cannot give is left out, and a warning says why.
    """
    a, b, c, d = first, first_total - first, second, second_total - second
    reference = f"(reference cell: {first_label} and 1)"
    quantile = float(scipy_stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    estimates: list[Estimate] = []
    warnings: list[str] = []

    if min(a, b, c, d) == 0:
        warnings.append(
            "The odds ratio is undefined because a group holds no 1 or no 0 in its rows."
        )
    else:
        odds = a * d / (b * c)
        error = math.sqrt(1.0 / a + 1.0 / b + 1.0 / c + 1.0 / d)
        estimates.append(
            Estimate(
                label=f"Odds ratio {reference}",
                value=float(odds),
                lower=math.exp(math.log(odds) - quantile * error),
                upper=math.exp(math.log(odds) + quantile * error),
            )
        )

    if c == 0:
        warnings.append(
            f"The risk ratio is undefined because the group {second_label!r} holds no 1."
        )
    else:
        risk = (a / (a + b)) / (c / (c + d))
        if a == 0:
            estimates.append(Estimate(label=f"Risk ratio {reference}", value=0.0))
            warnings.append(
                f"The Katz interval for the risk ratio cannot be built because the group "
                f"{first_label!r} holds no 1."
            )
        else:
            error = math.sqrt(1.0 / a - 1.0 / (a + b) + 1.0 / c - 1.0 / (c + d))
            estimates.append(
                Estimate(
                    label=f"Risk ratio {reference}",
                    value=float(risk),
                    lower=math.exp(math.log(risk) - quantile * error),
                    upper=math.exp(math.log(risk) + quantile * error),
                )
            )
    return _Ratio(estimates=tuple(estimates), warnings=tuple(warnings))


def _independence_assumption() -> AuditCheck:
    """The check every one of these tests carries: independence cannot be read from the data."""
    return assumption(
        "independence",
        "Independence between the rows cannot be read from the column",
        Verdict.NOT_APPLICABLE,
        "Each row is one observation; whether the observations are independent is a fact "
        "about how the data were collected, which the column cannot record.",
        next_step=(
            "Check how the rows were collected; dependence between them changes what the "
            "p-value means."
        ),
    )


def _binary_assumption(name: str) -> AuditCheck:
    """The outcome coding the test relies on, which the tool has just checked."""
    return assumption(
        "outcome_coding",
        "Every used value is 0 or 1",
        Verdict.PASS,
        f"The column {name!r} holds only 0 and 1 in the rows used.",
    )


def _one_sample_evidence(p_value: float, probability: float) -> str:
    """What a p-value says about the null proportion, as a clause of evidence."""
    if p_value >= 0.05:
        return f"the data are consistent with a proportion of {num(probability)}"
    if p_value >= 0.001:
        return f"the data show evidence that the proportion differs from {num(probability)}"
    return f"the data show strong evidence that the proportion differs from {num(probability)}"


def _independent_evidence(p_value: float) -> str:
    """What a p-value says about equal proportions, as a clause of evidence."""
    if p_value >= 0.05:
        return "the data are consistent with equal proportions"
    if p_value >= 0.001:
        return "the data show evidence that the proportions differ"
    return "the data show strong evidence that the proportions differ"


def _one_sample_words(
    test: HypothesisTest,
    proportion: Estimate,
    probability: float,
    level: float,
    excluded: int,
) -> str:
    """Two or three sentences: the test, the proportion, and the rows left out."""
    assert test.p_value is not None
    assert proportion.lower is not None and proportion.upper is not None
    sentences = [
        f"{test.name} gives {p_text(test.p_value)}; "
        f"{_one_sample_evidence(test.p_value, probability)}.",
        f"The proportion of 1 is {num(proportion.value)}, with a {_percent(level)} exact "
        f"interval from {num(proportion.lower)} to {num(proportion.upper)}.",
    ]
    if excluded:
        noun = "row was" if excluded == 1 else "rows were"
        sentences.append(f"{excluded} {noun} left out and listed.")
    return " ".join(sentences[:3])


def _one_sample_methods(probability: float, level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "The outcome column holds 0 and 1. The one-sample test is the exact two-sided binomial "
        f"test of the number of 1s against the null proportion {num(probability)}; the "
        f"interval for the proportion is the Clopper-Pearson exact interval at the "
        f"{_percent(level)} level."
    )


def _one_sample_table(k: int, n: int) -> Table:
    """The counts of the two outcome values, and their shares."""
    return table(
        "Counts",
        [
            ("outcome", "Outcome", "text"),
            ("count", "Count", "int"),
            ("share", "Share", "number"),
        ],
        [
            ("1", k, k / n),
            ("0", n - k, (n - k) / n),
            ("Total", n, 1.0),
        ],
        note="Share is the count divided by the total, as a fraction rather than a percentage.",
    )


def run_proportions(request: BaseModel) -> ToolResult:
    """Run the proportion tests on their own request."""
    if not isinstance(request, ProportionRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"proportions takes a ProportionRequest, not a request of {type(request).__name__}",
        )
    return _independent(request) if request.kind == "independent" else _one_sample(request)


def _one_sample(request: ProportionRequest) -> ToolResult:
    """The one-sample exact binomial test of a single proportion."""
    check_level(request.level)
    _check_probability(request.probability)
    if request.group is not None:
        raise ToolError(
            "INVALID_OPTION",
            "the one-sample kind tests a single proportion, so it takes no group; choose the "
            "independent kind to compare two groups",
        )
    pairing = pairs(request.outcome)
    values = pairing.columns[0].values
    _check_binary(values, request.outcome.name)
    n = int(values.size)
    if n == 0:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the column {request.outcome.name!r} holds no usable 0 or 1 value",
        )
    k = int(np.count_nonzero(values == SUCCESS))
    found = scipy_stats.binomtest(k, n, request.probability)
    p_value = float(found.pvalue)
    interval = found.proportion_ci(confidence_level=request.level, method="exact")
    proportion = Estimate(
        label="Proportion of 1",
        value=k / n,
        lower=float(interval.low),
        upper=float(interval.high),
    )
    test = HypothesisTest(
        name="Exact binomial test",
        method="Exact two-sided binomial test",
        null_hypothesis=f"the proportion is {num(request.probability)}",
        statistic=float(k),
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=proportion,
    )

    excluded, unlisted = list_excluded(pairing.excluded)
    offered = int(np.unique(request.outcome.rows).size)
    used = n
    return ToolResult(
        tool="proportions",
        title=f"One-sample binomial test of {request.outcome.name}",
        level=request.level,
        estimates=(proportion,),
        tests=(test,),
        assumptions=(
            _independence_assumption(),
            _binary_assumption(request.outcome.name),
            assumption(
                "exact_test",
                "The exact test does not rest on a normal approximation",
                Verdict.NOT_APPLICABLE,
                f"The exact two-sided binomial test reads the {k} successes in {n} rows "
                "without a normal approximation.",
                next_step=None,
            ),
        ),
        interpretation=_one_sample_words(
            test, proportion, request.probability, request.level, len(pairing.excluded)
        ),
        methods_fragment=_one_sample_methods(request.probability, request.level),
        counts=Counts(n_offered=offered, n_used=used, n_excluded=len(pairing.excluded)),
        excluded=excluded,
        excluded_unlisted=unlisted,
        tables=(_one_sample_table(k, n),),
    )


def _two_levels(group: GroupColumn) -> tuple[str, str]:
    """The group column's two levels, or a refusal naming how many it holds.

    Raises:
        ToolError: ``LEVELS_REQUIRED`` when the column does not hold exactly two labels.
    """
    found = levels(group, minimum=0)
    if len(found) != 2:
        raise ToolError(
            "LEVELS_REQUIRED",
            f"the column {group.name!r} holds {len(found)} labels, and the independent kind "
            "needs exactly two",
        )
    return found[0], found[1]


def _independent_words(
    test: HypothesisTest,
    first: Estimate,
    second: Estimate,
    difference: Estimate,
    first_label: str,
    second_label: str,
    level: float,
    excluded: int,
) -> str:
    """Two or three sentences: the test, the proportions and the difference, and the rows left
    out."""
    if test.p_value is None:
        first_sentence = f"{test.name} could not be run: {test.reason}."
    else:
        first_sentence = (
            f"{test.name} gives {p_text(test.p_value)}; {_independent_evidence(test.p_value)}."
        )
    assert difference.lower is not None and difference.upper is not None
    second_sentence = (
        f"The proportion of 1 is {num(first.value)} in {first_label!r} and {num(second.value)} "
        f"in {second_label!r}, a difference of {num(difference.value)}, with a "
        f"{_percent(level)} interval from {num(difference.lower)} to "
        f"{num(difference.upper)}."
    )
    sentences = [first_sentence, second_sentence]
    if excluded:
        noun = "row was" if excluded == 1 else "rows were"
        sentences.append(f"{excluded} {noun} left out and listed.")
    return " ".join(sentences[:3])


def _independent_methods(first_label: str, level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "The outcome column holds 0 and 1. The two independent groups' proportions are compared "
        "with the pooled two-sided z test, and the difference of the first proportion less the "
        f"second has Newcombe's hybrid-score {_percent(level)} interval, built from the Wilson "
        "score intervals of the two proportions. The odds ratio and the risk ratio take the "
        f"first group level {first_label!r} with the outcome 1 as their reference cell, with "
        "Wald and Katz intervals on the log scale."
    )


def _independent_count_table(
    first_label: str,
    second_label: str,
    first: int,
    first_total: int,
    second: int,
    second_total: int,
) -> Table:
    """The 2 x 2 table of the outcome against the group, with its totals."""
    return table(
        "Counts",
        [
            ("row", "Group", "text"),
            ("one", "1", "int"),
            ("zero", "0", "int"),
            ("total", "Total", "int"),
        ],
        [
            (first_label, first, first_total - first, first_total),
            (second_label, second, second_total - second, second_total),
            (
                "Total",
                first + second,
                first_total + second_total - first - second,
                first_total + second_total,
            ),
        ],
        note="The outcome 1 marks the event of interest and 0 its absence.",
    )


def _expected_table(
    first_label: str,
    second_label: str,
    expected: tuple[float, float, float, float],
) -> Table:
    """The expected counts per group when the two proportions are equal."""
    first_one, first_zero, second_one, second_zero = expected
    return table(
        "Expected counts",
        [
            ("row", "Group", "text"),
            ("one", "1", "number"),
            ("zero", "0", "number"),
        ],
        [
            (first_label, first_one, first_zero),
            (second_label, second_one, second_zero),
        ],
        note=(
            "Expected counts per group when the two proportions are equal, from the pooled "
            "proportion."
        ),
    )


def _expected_assumption(
    first: int,
    first_total: int,
    second: int,
    second_total: int,
    first_label: str,
    second_label: str,
    smallest: float,
) -> AuditCheck:
    """How the expected counts fare against the rule of thumb of the z test."""
    enough = smallest >= MIN_EXPECTED
    return assumption(
        "expected_counts",
        (
            "Every expected count reaches the rule of thumb"
            if enough
            else "An expected count falls below the rule of thumb"
        ),
        Verdict.PASS if enough else Verdict.CAUTION,
        f"The counts are {first} of {first_total} in {first_label!r} and {second} of "
        f"{second_total} in {second_label!r}, so the smallest expected count is {num(smallest)}.",
        statistic=num(smallest),
        threshold=f"every expected count is at least {num(MIN_EXPECTED)}",
        next_step=(
            None
            if enough
            else "Read the z test with care, or collect more rows so every expected count "
            "reaches 5."
        ),
    )


def _independent(request: ProportionRequest) -> ToolResult:
    """The two-proportion comparison of two independent groups."""
    check_level(request.level)
    if request.group is None:
        raise ToolError(
            "INVALID_OPTION",
            "the independent kind compares two groups, so it needs a group column; choose the "
            "one-sample kind to test a single proportion",
        )
    first_label, second_label = _two_levels(request.group)
    alignment = aligned(request.outcome, request.group)
    values = alignment.values.values
    labels = alignment.groups[0].labels
    _check_binary(values, request.outcome.name)

    first_values = values[labels == first_label]
    second_values = values[labels == second_label]
    first_total = int(first_values.size)
    second_total = int(second_values.size)
    if first_total == 0 or second_total == 0:
        empty = first_label if first_total == 0 else second_label
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the group {empty!r} holds no usable 0 or 1 row, and the comparison needs at "
            "least one in each group",
        )
    first = int(np.count_nonzero(first_values == SUCCESS))
    second = int(np.count_nonzero(second_values == SUCCESS))

    statistic, p_value, reason = _two_proportion_test(first, first_total, second, second_total)
    lower, upper = _newcombe_interval(first, first_total, second, second_total, request.level)
    first_estimate = Estimate(label=f"Proportion of 1 in {first_label}", value=first / first_total)
    second_estimate = Estimate(
        label=f"Proportion of 1 in {second_label}", value=second / second_total
    )
    difference = Estimate(
        label=f"Difference in proportions ({first_label} minus {second_label})",
        value=first / first_total - second / second_total,
        lower=lower,
        upper=upper,
    )
    test = HypothesisTest(
        name="Two-proportion z test",
        method="Pooled two-proportion z test, two-sided",
        null_hypothesis="the two proportions are equal",
        statistic=statistic,
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=difference,
        reason=reason,
    )

    expected = _expected_counts(first, first_total, second, second_total)
    smallest = min(expected)
    ratio = _ratio_estimates(
        first,
        first_total,
        second,
        second_total,
        first_label,
        second_label,
        request.level,
    )
    estimates = (first_estimate, second_estimate, difference, *ratio.estimates)

    warnings = list(ratio.warnings)
    if smallest < MIN_EXPECTED and statistic is not None:
        warnings.append(
            f"The smallest expected count is {num(smallest)}, below {num(MIN_EXPECTED)}, so "
            "the normal approximation behind the two-proportion z test is in doubt."
        )

    excluded, unlisted = list_excluded(alignment.excluded)
    offered = int(np.unique(np.concatenate([request.outcome.rows, request.group.rows])).size)
    used = first_total + second_total
    return ToolResult(
        tool="proportions",
        title=f"Two-proportion comparison of {request.outcome.name} by {request.group.name}",
        level=request.level,
        estimates=estimates,
        tests=(test,),
        assumptions=(
            _independence_assumption(),
            _binary_assumption(request.outcome.name),
            _expected_assumption(
                first,
                first_total,
                second,
                second_total,
                first_label,
                second_label,
                smallest,
            ),
        ),
        warnings=tuple(warnings),
        interpretation=_independent_words(
            test,
            first_estimate,
            second_estimate,
            difference,
            first_label,
            second_label,
            request.level,
            len(alignment.excluded),
        ),
        methods_fragment=_independent_methods(first_label, request.level),
        counts=Counts(n_offered=offered, n_used=used, n_excluded=len(alignment.excluded)),
        excluded=excluded,
        excluded_unlisted=unlisted,
        tables=(
            _independent_count_table(
                first_label, second_label, first, first_total, second, second_total
            ),
            _expected_table(first_label, second_label, expected),
        ),
    )


# --------------------------------------------------------------------------- registration


TOOLS.register(
    ToolSpec(
        name="proportions",
        family="counts",
        title="Proportion tests",
        summary=(
            "Tests a single proportion against a null value, or compares two independent "
            "groups' proportions."
        ),
        request=ProportionRequest,
        run=run_proportions,
    )
)
