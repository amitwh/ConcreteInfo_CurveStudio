"""The proportion tests: their references, their worked example, their refusals and their size.

The reference numbers come from SciPy and statsmodels, computed here rather than typed:
``scipy.stats.binomtest`` for the exact one-sample test and its Clopper-Pearson interval,
``statsmodels.stats.proportion.proportions_ztest`` for the pooled two-proportion z test,
``statsmodels.stats.proportion.confint_proportions_2indep`` with Newcombe's method for the
difference interval, and ``statsmodels.stats.contingency_tables.Table2x2`` for the odds ratio
and risk ratio with their intervals.

The worked example is hand-computed. Ten trials with nine 1s and one 0 against a null
proportion of 0.5 give a two-sided exact p of ``2 * (C(10, 9) + C(10, 10)) / 2**10``, which is
``22 / 1024 = 0.021484375``. The Clopper-Pearson limits are the Beta quantiles that the test
reads independently as ``beta.ppf(0.025, 9, 2)`` and ``beta.ppf(0.975, 10, 1)``.
"""

import math
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats as scipy_stats
from statsmodels.stats.contingency_tables import Table2x2
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from curvestudio.data import Column, GroupColumn
from curvestudio.tools import ToolError
from curvestudio.tools._wording import claims_proof
from curvestudio.tools.stats import (
    Counts,
    Estimate,
    ExcludedRow,
    ToolResult,
    Verdict,
    build_request,
    p_text,
    run_tool,
)
from curvestudio.tools.stats.proportions import (
    ProportionRequest,
    _expected_counts,
    _newcombe_interval,
    _two_proportion_test,
    _wilson,
    run_proportions,
)
from curvestudio.tools.stats.registry import TOOL_MODULES, catalogue

STAT_RTOL = 1e-8
"""The tolerance on an estimate or a statistic the reference implementation also computes."""
P_ATOL = 1e-6
"""The tolerance on a p-value the reference implementation also computes."""


def _column(name: str, values: Sequence[float], rows: Sequence[int] | None = None) -> Column:
    positions = list(range(len(values))) if rows is None else list(rows)
    return Column(
        name=name,
        values=np.asarray(values, dtype=np.float64),
        rows=np.asarray(positions, dtype=np.intp),
    )


def _group(name: str, labels: Sequence[str], rows: Sequence[int] | None = None) -> GroupColumn:
    positions = list(range(len(labels))) if rows is None else list(rows)
    return GroupColumn(
        name=name,
        labels=np.asarray(labels, dtype=object),
        rows=np.asarray(positions, dtype=np.intp),
    )


def _run_one_sample(
    outcome: Column, *, probability: float = 0.5, level: float = 0.95
) -> ToolResult:
    return run_proportions(ProportionRequest(outcome=outcome, probability=probability, level=level))


def _run_independent(outcome: Column, group: GroupColumn, *, level: float = 0.95) -> ToolResult:
    return run_proportions(
        ProportionRequest(kind="independent", outcome=outcome, group=group, level=level)
    )


FIRST_COUNTS = (7, 20)
"""The first group's successes and rows: 7 of 20."""
SECOND_COUNTS = (12, 30)
"""The second group's successes and rows: 12 of 30."""


def _independent_result(*, level: float = 0.95) -> ToolResult:
    """The reference comparison: 7 of 20 in group a and 12 of 30 in group b."""
    outcome = _column(
        "outcome",
        [1.0] * FIRST_COUNTS[0]
        + [0.0] * (FIRST_COUNTS[1] - FIRST_COUNTS[0])
        + [1.0] * SECOND_COUNTS[0]
        + [0.0] * (SECOND_COUNTS[1] - SECOND_COUNTS[0]),
    )
    group = _group("group", ["a"] * FIRST_COUNTS[1] + ["b"] * SECOND_COUNTS[1])
    return _run_independent(outcome, group, level=level)


def _estimate(result: ToolResult, prefix: str) -> Estimate:
    for found in result.estimates:
        if found.label.startswith(prefix):
            return found
    raise AssertionError(f"no estimate labelled {prefix!r}: {[e.label for e in result.estimates]}")


def _table(result: ToolResult, title: str):
    return next(found for found in result.tables if found.title == title)


# --------------------------------------------------------------------------- the references


def test_the_one_sample_test_is_scipys_exact_binomial_test() -> None:
    outcome = _column("outcome", [1.0] * 14 + [0.0] * 6)

    result = _run_one_sample(outcome)
    test = result.tests[0]
    reference = scipy_stats.binomtest(14, 20, 0.5)

    assert test.name == "Exact binomial test"
    assert test.method == "Exact two-sided binomial test"
    assert test.null_hypothesis == "the proportion is 0.5"
    assert test.statistic == pytest.approx(14.0)
    assert test.p_value == pytest.approx(float(reference.pvalue), abs=P_ATOL)
    assert test.p_value_text == p_text(test.p_value)
    assert test.effect is not None and test.effect is result.estimates[0]


def test_the_one_sample_interval_is_the_clopper_pearson_exact_interval() -> None:
    outcome = _column("outcome", [1.0] * 7 + [0.0] * 13)

    result = _run_one_sample(outcome, probability=0.4, level=0.9)
    reference = scipy_stats.binomtest(7, 20, 0.4)
    interval = reference.proportion_ci(confidence_level=0.9, method="exact")
    proportion = _estimate(result, "Proportion of 1")

    assert result.level == 0.9
    assert proportion.value == pytest.approx(7 / 20)
    assert proportion.lower == pytest.approx(float(interval.low), rel=STAT_RTOL)
    assert proportion.upper == pytest.approx(float(interval.high), rel=STAT_RTOL)
    assert result.tests[0].p_value == pytest.approx(float(reference.pvalue), abs=P_ATOL)


def test_the_two_proportion_test_is_statsmodels_pooled_z_test() -> None:
    result = _independent_result()
    test = result.tests[0]
    reference = proportions_ztest(
        [FIRST_COUNTS[0], SECOND_COUNTS[0]], [FIRST_COUNTS[1], SECOND_COUNTS[1]]
    )

    assert test.name == "Two-proportion z test"
    assert test.method == "Pooled two-proportion z test, two-sided"
    assert test.null_hypothesis == "the two proportions are equal"
    assert test.statistic == pytest.approx(float(reference[0]), rel=STAT_RTOL)
    assert test.p_value == pytest.approx(float(reference[1]), abs=P_ATOL)
    assert test.p_value_text == p_text(test.p_value)
    assert test.reason is None


def test_the_difference_interval_is_newcombes_hybrid_score_interval() -> None:
    result = _independent_result(level=0.9)
    difference = _estimate(result, "Difference in proportions")
    lower, upper = confint_proportions_2indep(
        FIRST_COUNTS[0],
        FIRST_COUNTS[1],
        SECOND_COUNTS[0],
        SECOND_COUNTS[1],
        method="newcomb",
        compare="diff",
        alpha=0.1,
    )

    assert difference.value == pytest.approx(7 / 20 - 12 / 30, rel=STAT_RTOL)
    assert difference.lower == pytest.approx(float(lower), rel=STAT_RTOL)
    assert difference.upper == pytest.approx(float(upper), rel=STAT_RTOL)
    assert "a minus b" in difference.label
    assert result.tests[0].effect is difference


def test_the_proportions_and_their_difference_are_reported() -> None:
    result = _independent_result()

    first = _estimate(result, "Proportion of 1 in a")
    second = _estimate(result, "Proportion of 1 in b")
    difference = _estimate(result, "Difference in proportions")

    assert first.value == pytest.approx(7 / 20, rel=STAT_RTOL)
    assert second.value == pytest.approx(12 / 30, rel=STAT_RTOL)
    assert difference.value == pytest.approx(first.value - second.value, rel=STAT_RTOL)
    assert difference.lower is not None and difference.upper is not None
    assert difference.lower <= difference.value <= difference.upper


def test_the_odds_ratio_and_risk_ratio_take_the_first_group_as_reference() -> None:
    grid = np.array(
        [
            [FIRST_COUNTS[0], FIRST_COUNTS[1] - FIRST_COUNTS[0]],
            [SECOND_COUNTS[0], SECOND_COUNTS[1] - SECOND_COUNTS[0]],
        ]
    )
    table = Table2x2(grid, shift_zeros=False)

    result = _independent_result()
    odds = _estimate(result, "Odds ratio")
    risk = _estimate(result, "Risk ratio")
    odds_lower, odds_upper = (float(value) for value in table.oddsratio_confint(alpha=0.05))
    risk_lower, risk_upper = (float(value) for value in table.riskratio_confint(alpha=0.05))

    assert odds.value == pytest.approx(float(table.oddsratio), rel=STAT_RTOL)
    assert odds.lower == pytest.approx(odds_lower, rel=STAT_RTOL)
    assert odds.upper == pytest.approx(odds_upper, rel=STAT_RTOL)
    assert risk.value == pytest.approx(float(table.riskratio), rel=STAT_RTOL)
    assert risk.lower == pytest.approx(risk_lower, rel=STAT_RTOL)
    assert risk.upper == pytest.approx(risk_upper, rel=STAT_RTOL)
    assert "reference cell: a and 1" in odds.label
    assert "reference cell: a and 1" in risk.label


def test_the_newcombe_interval_is_symmetric_when_the_proportions_are_equal() -> None:
    lower, upper = _newcombe_interval(10, 20, 15, 30, 0.95)

    assert lower == pytest.approx(-upper, rel=STAT_RTOL)
    assert lower <= 0.0 <= upper


def test_the_wilson_limits_are_the_score_formula_written_out() -> None:
    quantile = float(scipy_stats.norm.ppf(0.975))
    lower, upper = _wilson(7, 20, quantile)

    proportion = 7 / 20
    centre = (7 + quantile**2 / 2.0) / (20 + quantile**2)
    half = quantile * math.sqrt(20 * proportion * (1 - proportion) + quantile**2 / 4.0)
    half /= 20 + quantile**2
    assert lower == pytest.approx(centre - half, rel=STAT_RTOL)
    assert upper == pytest.approx(centre + half, rel=STAT_RTOL)


def test_the_expected_counts_are_the_pooled_counts() -> None:
    result = _independent_result()
    table = _table(result, "Expected counts")
    rows = {row[0]: row for row in table.rows}
    pooled = (FIRST_COUNTS[0] + SECOND_COUNTS[0]) / (FIRST_COUNTS[1] + SECOND_COUNTS[1])

    assert rows["a"][1] == pytest.approx(FIRST_COUNTS[1] * pooled, rel=STAT_RTOL)
    assert rows["a"][2] == pytest.approx(FIRST_COUNTS[1] * (1 - pooled), rel=STAT_RTOL)
    assert rows["b"][1] == pytest.approx(SECOND_COUNTS[1] * pooled, rel=STAT_RTOL)
    assert rows["b"][2] == pytest.approx(SECOND_COUNTS[1] * (1 - pooled), rel=STAT_RTOL)
    check = next(found for found in result.assumptions if found.id == "expected_counts")
    assert check.verdict is Verdict.PASS


def test_the_helper_expected_counts_are_the_two_by_two_margins() -> None:
    first_one, first_zero, second_one, second_zero = _expected_counts(7, 20, 12, 30)

    assert first_one + first_zero == pytest.approx(20.0)
    assert second_one + second_zero == pytest.approx(30.0)
    assert first_one / 20 == pytest.approx(second_one / 30, rel=STAT_RTOL)


def test_the_helper_z_test_reports_no_answer_when_there_is_no_spread() -> None:
    statistic, p_value, reason = _two_proportion_test(5, 5, 5, 5)

    assert statistic is None and p_value is None
    assert reason is not None and "no standard error" in reason


# --------------------------------------------------------------------------- the worked example


def test_the_worked_example_of_nine_successes_in_ten_trials() -> None:
    """Hand-computed, as the module docstring states.

    Two-sided exact p = 2 * (C(10, 9) + C(10, 10)) / 2**10 = 22 / 1024 = 0.021484375. The
    Clopper-Pearson limits are Beta(0.025; 9, 2) and Beta(0.975; 10, 1).
    """
    result = _run_one_sample(_column("outcome", [1.0] * 9 + [0.0]))
    test = result.tests[0]
    proportion = _estimate(result, "Proportion of 1")

    assert test.p_value == pytest.approx(22 / 1024, rel=1e-12)
    assert test.p_value == pytest.approx(0.021484375, rel=1e-12)
    assert proportion.value == pytest.approx(0.9)
    assert proportion.lower == pytest.approx(float(scipy_stats.beta.ppf(0.025, 9, 2)), rel=1e-10)
    assert proportion.upper == pytest.approx(float(scipy_stats.beta.ppf(0.975, 10, 1)), rel=1e-10)
    assert "the data show evidence that the proportion differs from 0.5" in result.interpretation


def test_the_worked_two_proportion_example_is_hand_computable() -> None:
    """7 of 20 and 12 of 30: pooled 0.38, error 0.14011899..., z -0.3568395..., p 0.7212119..."""
    result = _independent_result()
    test = result.tests[0]

    pooled = 19 / 50
    error = math.sqrt(pooled * (1 - pooled) * (1 / 20 + 1 / 30))
    statistic = (7 / 20 - 12 / 30) / error
    p_value = 2.0 * scipy_stats.norm.sf(abs(statistic))

    assert pooled == pytest.approx(0.38)
    assert error == pytest.approx(0.14011899704655803, rel=1e-12)
    assert test.statistic == pytest.approx(statistic, rel=STAT_RTOL)
    assert test.statistic == pytest.approx(-0.35683955105235515, rel=1e-10)
    assert test.p_value == pytest.approx(p_value, abs=P_ATOL)
    assert test.p_value == pytest.approx(0.7212119254165074, rel=1e-10)
    assert "the data are consistent with equal proportions" in result.interpretation


# --------------------------------------------------------------------------- the properties


def test_swapping_the_groups_negates_the_statistic_and_keeps_the_p_value() -> None:
    forward = _run_independent(
        _column("outcome", [1.0] * 7 + [0.0] * 13 + [1.0] * 12 + [0.0] * 18),
        _group("group", ["a"] * 20 + ["b"] * 30),
    )
    backward = _run_independent(
        _column("outcome", [1.0] * 12 + [0.0] * 18 + [1.0] * 7 + [0.0] * 13),
        _group("group", ["a"] * 30 + ["b"] * 20),
    )

    assert backward.tests[0].statistic == pytest.approx(-forward.tests[0].statistic, rel=STAT_RTOL)
    assert backward.tests[0].p_value == pytest.approx(forward.tests[0].p_value, abs=P_ATOL)
    forward_difference = _estimate(forward, "Difference in proportions")
    backward_difference = _estimate(backward, "Difference in proportions")
    assert backward_difference.value == pytest.approx(-forward_difference.value, rel=STAT_RTOL)
    assert backward_difference.lower == pytest.approx(-forward_difference.upper, rel=STAT_RTOL)
    assert backward_difference.upper == pytest.approx(-forward_difference.lower, rel=STAT_RTOL)


# --------------------------------------------------------------------------- the contract


def test_the_one_sample_result_is_the_contract_with_its_counts_table() -> None:
    result = _run_one_sample(_column("outcome", [1.0] * 14 + [0.0] * 6))

    assert type(result) is ToolResult
    assert result.tool == "proportions"
    assert result.title == "One-sample binomial test of outcome"
    assert result.level == 0.95
    assert result.counts == Counts(n_offered=20, n_used=20, n_excluded=0)
    assert result.excluded == () and result.excluded_unlisted == 0
    assert [table.title for table in result.tables] == ["Counts"]
    assert result.tables[0].rows == (("1", 14, 0.7), ("0", 6, 0.3), ("Total", 20, 1.0))
    assert [check.id for check in result.assumptions] == [
        "independence",
        "outcome_coding",
        "exact_test",
    ]
    assert result.tables[0].columns[2].kind == "number"


def test_the_two_proportion_result_is_the_contract_with_the_2_by_2_tables() -> None:
    result = _independent_result()

    assert result.tool == "proportions"
    assert result.title == "Two-proportion comparison of outcome by group"
    assert result.counts == Counts(n_offered=50, n_used=50, n_excluded=0)
    assert [table.title for table in result.tables] == ["Counts", "Expected counts"]
    counts = result.tables[0]
    assert [column.label for column in counts.columns] == ["Group", "1", "0", "Total"]
    assert counts.rows == (
        ("a", 7, 13, 20),
        ("b", 12, 18, 30),
        ("Total", 19, 31, 50),
    )
    assert [check.id for check in result.assumptions] == [
        "independence",
        "outcome_coding",
        "expected_counts",
    ]


def test_the_result_survives_a_json_round_trip() -> None:
    for result in (
        _run_one_sample(_column("outcome", [1.0] * 14 + [0.0] * 6)),
        _independent_result(),
    ):
        back = ToolResult.model_validate_json(result.model_dump_json())
        assert back == result


# --------------------------------------------------------------------------- the accounting


def test_a_blank_outcome_and_a_missing_group_label_are_left_out_and_listed() -> None:
    outcome = _column("outcome", [1.0, 0.0, float("nan"), 1.0, 0.0], rows=[0, 1, 2, 3, 4])
    group = _group("group", ["a", "b", "a", "b"], rows=[0, 1, 2, 3])

    result = _run_independent(outcome, group)

    assert result.counts == Counts(n_offered=5, n_used=3, n_excluded=2)
    assert result.excluded == (
        ExcludedRow(index=2, reason="missing in outcome"),
        ExcludedRow(index=4, reason="no group label in group"),
    )
    assert result.excluded_unlisted == 0


def test_a_non_finite_outcome_is_left_out_and_listed() -> None:
    outcome = _column("outcome", [1.0, float("inf"), 0.0])

    result = _run_one_sample(outcome)

    assert result.counts == Counts(n_offered=3, n_used=2, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=1, reason="not a finite number in outcome"),)


def test_more_than_two_hundred_excluded_rows_are_counted_not_listed() -> None:
    labels = ["a" if index % 2 == 0 else "b" for index in range(216)]
    outcome = _column(
        "outcome",
        [float("nan")] * 208 + [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0],
    )
    group = _group("group", labels)

    result = _run_independent(outcome, group)

    assert result.counts.n_excluded == 208
    assert len(result.excluded) == 200
    assert result.excluded_unlisted == 8


# --------------------------------------------------------------------------- the refusals


def test_a_non_binary_outcome_is_refused_naming_the_first_value() -> None:
    outcome = _column("outcome", [0.0, 1.0, 2.0, 1.0, 3.0])

    with pytest.raises(ToolError) as refused:
        _run_one_sample(outcome)
    assert refused.value.code == "INVALID_OPTION"
    assert "'outcome'" in refused.value.message
    assert "2" in refused.value.message
    assert "3" not in refused.value.message


def test_a_non_binary_outcome_in_the_independent_kind_is_refused() -> None:
    outcome = _column("outcome", [1.0, 0.0, 0.5, 1.0])
    group = _group("group", ["a", "a", "b", "b"])

    with pytest.raises(ToolError) as refused:
        _run_independent(outcome, group)
    assert refused.value.code == "INVALID_OPTION"
    assert "0.5" in refused.value.message


@pytest.mark.parametrize("labels", [["a"] * 5, ["a", "b", "c", "a", "b"]])
def test_an_independent_group_must_hold_exactly_two_levels(labels: list[str]) -> None:
    outcome = _column("outcome", [1.0, 0.0, 1.0, 0.0, 1.0])
    group = _group("group", labels)

    with pytest.raises(ToolError) as refused:
        _run_independent(outcome, group)
    assert refused.value.code == "LEVELS_REQUIRED"
    assert str(len(set(labels))) in refused.value.message


def test_the_independent_kind_needs_a_group() -> None:
    with pytest.raises(ToolError) as refused:
        run_proportions(
            ProportionRequest(kind="independent", outcome=_column("outcome", [1.0, 0.0]))
        )
    assert refused.value.code == "INVALID_OPTION"
    assert "group" in refused.value.message


def test_the_one_sample_kind_takes_no_group() -> None:
    with pytest.raises(ToolError) as refused:
        run_proportions(
            ProportionRequest(
                outcome=_column("outcome", [1.0, 0.0]),
                group=_group("group", ["a", "b"]),
            )
        )
    assert refused.value.code == "INVALID_OPTION"
    assert "group" in refused.value.message


def test_an_outcome_with_no_usable_row_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        _run_one_sample(_column("outcome", [float("nan"), float("nan")]))
    assert refused.value.code == "TOO_FEW_ROWS"

    with pytest.raises(ToolError) as empty:
        _run_one_sample(_column("outcome", [], rows=[]))
    assert empty.value.code == "TOO_FEW_ROWS"


def test_an_empty_independent_group_is_refused() -> None:
    # The only row labelled b has no outcome, so the group has no usable row.
    outcome = _column("outcome", [1.0, 0.0, 1.0], rows=[0, 1, 2])
    group = _group("group", ["a", "a", "a", "b"], rows=[0, 1, 2, 3])

    with pytest.raises(ToolError) as refused:
        _run_independent(outcome, group)
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "'b'" in refused.value.message


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_a_probability_outside_zero_and_one_is_refused(probability: float) -> None:
    with pytest.raises(ToolError) as refused:
        _run_one_sample(_column("outcome", [1.0, 0.0]), probability=probability)
    assert refused.value.code == "INVALID_OPTION"
    assert "proportion" in refused.value.message


@pytest.mark.parametrize("probability", [0.0, 1.0])
def test_a_probability_at_the_boundary_is_accepted(probability: float) -> None:
    result = _run_one_sample(_column("outcome", [1.0, 1.0, 0.0, 0.0]), probability=probability)
    assert result.tests[0].p_value is not None


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1, float("nan"), float("inf")])
def test_a_confidence_level_outside_zero_and_one_is_refused(level: float) -> None:
    with pytest.raises(ToolError) as refused:
        _run_one_sample(_column("outcome", [1.0, 0.0]), level=level)
    assert refused.value.code == "INVALID_OPTION"


def test_a_request_of_another_tool_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        run_proportions(object())  # type: ignore[arg-type]
    assert refused.value.code == "INVALID_OPTION"


def test_an_unknown_option_is_refused_by_the_model() -> None:
    with pytest.raises(ValidationError):
        ProportionRequest(
            outcome=_column("outcome", [1.0, 0.0]),
            alternative="greater",  # type: ignore[call-arg]
        )


def test_an_independent_test_that_cannot_divide_reports_no_p_value() -> None:
    outcome = _column("outcome", [1.0] * 5 + [1.0] * 5)
    group = _group("group", ["a"] * 5 + ["b"] * 5)

    result = _run_independent(outcome, group)
    test = result.tests[0]

    assert test.statistic is None and test.p_value is None
    assert test.p_value_text == "not computed"
    assert test.reason is not None and "no standard error" in test.reason
    assert "could not be run" in result.interpretation


def test_a_zero_cell_leaves_the_odds_ratio_out_with_a_warning() -> None:
    outcome = _column("outcome", [0.0] * 5 + [1.0] * 3 + [0.0] * 2)
    group = _group("group", ["a"] * 5 + ["b"] * 5)

    result = _run_independent(outcome, group)

    assert all(not found.label.startswith("Odds ratio") for found in result.estimates)
    assert any("odds ratio is undefined" in warning for warning in result.warnings)


def test_a_risk_ratio_with_no_success_in_the_second_group_is_left_out() -> None:
    outcome = _column("outcome", [1.0] * 2 + [0.0] * 3 + [0.0] * 5)
    group = _group("group", ["a"] * 5 + ["b"] * 5)

    result = _run_independent(outcome, group)

    assert all(not found.label.startswith("Risk ratio") for found in result.estimates)
    assert any("risk ratio is undefined" in warning for warning in result.warnings)


# --------------------------------------------------------------------------- the approximations


def test_a_small_expected_count_warns_and_cautions() -> None:
    # 1 of 5 and 4 of 5: the pooled proportion is 0.5, so every expected count is 2.5.
    outcome = _column("outcome", [1.0] + [0.0] * 4 + [1.0] * 4 + [0.0])
    group = _group("group", ["a"] * 5 + ["b"] * 5)

    result = _run_independent(outcome, group)
    check = next(found for found in result.assumptions if found.id == "expected_counts")

    assert check.verdict is Verdict.CAUTION
    assert check.statistic == "2.5"
    assert any(
        "normal approximation behind the two-proportion z test is in doubt" in warning
        for warning in result.warnings
    )


def test_the_one_sample_test_needs_no_normal_approximation() -> None:
    result = _run_one_sample(_column("outcome", [1.0] * 30 + [0.0] * 30))

    assert result.assumptions[-1].id == "exact_test"
    assert result.assumptions[-1].verdict is Verdict.NOT_APPLICABLE
    assert not any("normal approximation" in warning for warning in result.warnings)


def test_the_words_state_evidence_and_claim_no_proof() -> None:
    results = (
        _run_one_sample(_column("outcome", [1.0] * 14 + [0.0] * 6)),
        _independent_result(),
        _run_independent(
            _column("outcome", [1.0] + [0.0] * 4 + [1.0] * 4 + [0.0]),
            _group("group", ["a"] * 5 + ["b"] * 5),
        ),
        _run_independent(_column("outcome", [1.0] * 10), _group("group", ["a"] * 5 + ["b"] * 5)),
    )

    for result in results:
        texts = [result.interpretation, result.methods_fragment, *result.warnings]
        for check in result.assumptions:
            texts.extend([check.title, check.evidence, check.explanation, check.next_step or ""])
        for text in texts:
            assert not claims_proof(text), text


# --------------------------------------------------------------------------- the registry


def test_the_registry_lists_and_runs_the_tool() -> None:
    outcome = _column("outcome", [1.0, 0.0, 1.0, 0.0])
    columns = {"outcome": outcome}

    def column(name: str) -> Column:
        return columns[name]

    def group(name: str) -> GroupColumn:
        raise AssertionError(f"{name} is not a group column")

    request = build_request(
        "proportions",
        {"kind": "one_sample", "outcome": "outcome"},
        column=column,
        group=group,
    )
    assert run_tool("proportions", request).tool == "proportions"

    found = next(info for info in catalogue() if info.name == "proportions")
    assert found.family == "counts"
    assert found.title == "Proportion tests"
    assert found.summary.endswith(".")
    assert [field.name for field in found.fields] == [
        "kind",
        "outcome",
        "group",
        "probability",
        "level",
    ]
    assert [field.kind for field in found.fields] == [
        "option",
        "column",
        "group",
        "option",
        "option",
    ]
    assert all(field.description for field in found.fields)
    assert "curvestudio.tools.stats.proportions" in TOOL_MODULES


def test_the_registry_builds_the_independent_request_with_a_group() -> None:
    outcome = _column("outcome", [1.0, 0.0, 1.0, 0.0])
    group = _group("group", ["a", "a", "b", "b"])
    columns = {"outcome": outcome}
    groups = {"group": group}

    request = build_request(
        "proportions",
        {"kind": "independent", "outcome": "outcome", "group": "group"},
        column=columns.__getitem__,
        group=groups.__getitem__,
    )
    result = run_tool("proportions", request)

    assert result.title == "Two-proportion comparison of outcome by group"
