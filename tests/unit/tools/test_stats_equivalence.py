"""The equivalence test: two one-sided tests (TOST) on a mean or a difference of means.

The reference numbers come from statsmodels' own TOST implementations for the paired and
independent tests (``ttost_paired`` and ``ttost_ind`` with Welch's variances) and from
``DescrStatsW.ttost_mean`` for the one-sample test. The worked example is small enough to
check by hand: five values ``-1, -1, 0, 1, 1`` have a mean of 0 and a sample standard
deviation of 1, so the standard error is ``1 / sqrt(5)`` and each one-sided statistic is
``margin * sqrt(5)``. At a margin of 1 the statistic is ``sqrt(5) = 2.2361`` and the one-sided
p-value is 0.04450, below 0.05; at a margin of 0.9 it is 2.0125 and p is 0.05724, above it.
The pair pins the decision on both sides of the level.

The tests call the tool's own request model and runner; nothing here re-implements the TOST
except the reference formulas that hold it to statsmodels.
"""

import json
import math

import numpy as np
import pytest
from scipy import stats as scipy_stats
from statsmodels.stats.weightstats import DescrStatsW, ttost_ind, ttost_paired

from curvestudio.data import Column, GroupColumn
from curvestudio.tools import ExcludedRow, ToolError
from curvestudio.tools._wording import claims_proof
from curvestudio.tools.stats import Counts, Table, ToolResult, Verdict, p_text
from curvestudio.tools.stats.equivalence import EquivalenceRequest, run_equivalence
from curvestudio.tools.stats.registry import TOOL_MODULES, TOOLS, catalogue

P_ATOL = 1e-12
"""The tolerance on a p-value the reference implementation also computes."""
STAT_RTOL = 1e-12
"""The tolerance on an estimate or a statistic the reference implementation also computes."""


def _column(name: str, values: object, rows: object | None = None) -> Column:
    """A column over positions 0..n-1, as the data layer builds it."""
    array = np.asarray(values, dtype=np.float64)
    positions = np.arange(array.size, dtype=np.intp) if rows is None else np.asarray(rows)
    return Column(name=name, values=array, rows=np.asarray(positions, dtype=np.intp))


def _run(**options: object) -> ToolResult:
    return run_equivalence(EquivalenceRequest(**options))  # type: ignore[arg-type]


def _one(values: object, *, margin: float, level: float = 0.95) -> ToolResult:
    return _run(kind="one_sample", values=_column("y", values), margin=margin, level=level)


def _paired(a: object, b: object, *, margin: float, level: float = 0.95) -> ToolResult:
    return _run(
        kind="paired",
        a=_column("before", a),
        b=_column("after", b),
        margin=margin,
        level=level,
    )


def _independent(a: object, b: object, *, margin: float, level: float = 0.95) -> ToolResult:
    return _run(
        kind="independent",
        a=_column("first", a),
        b=_column("second", b),
        margin=margin,
        level=level,
    )


def _no_group(name: str) -> GroupColumn:
    raise AssertionError(f"the tool takes no group column, asked for {name!r}")


# --------------------------------------------------------------------------- the reference tests


def test_the_one_sample_tost_matches_statsmodels() -> None:
    values = np.random.default_rng(1).normal(0.15, 0.4, 30)
    margin = 0.5
    result = _one(values, margin=margin)
    lower, upper, tost = result.tests

    p_value, (t1, p1, df1), (t2, p2, _df2) = DescrStatsW(values).ttost_mean(-margin, margin)
    assert tost.p_value == pytest.approx(float(p_value), abs=P_ATOL)
    assert lower.statistic == pytest.approx(float(t1), rel=STAT_RTOL)
    assert lower.p_value == pytest.approx(float(p1), abs=P_ATOL)
    assert upper.statistic == pytest.approx(float(t2), rel=STAT_RTOL)
    assert upper.p_value == pytest.approx(float(p2), abs=P_ATOL)
    assert tost.p_value == pytest.approx(max(lower.p_value, upper.p_value), abs=P_ATOL)
    assert lower.df == pytest.approx(float(df1), rel=STAT_RTOL) == 29.0
    assert lower.adjusted_p == pytest.approx(tost.p_value, abs=P_ATOL)
    assert upper.adjusted_p == pytest.approx(tost.p_value, abs=P_ATOL)
    assert lower.adjustment == upper.adjustment == "TOST (the larger of the two one-sided p-values)"
    assert tost.p_value_text == p_text(tost.p_value)
    assert result.tool == "equivalence" and result.level == 0.95


def test_the_paired_tost_matches_statsmodels() -> None:
    rng = np.random.default_rng(2)
    before = rng.normal(5.0, 1.0, 24)
    after = before + rng.normal(0.2, 0.5, 24)
    margin = 0.4
    result = _paired(before, after, margin=margin)
    lower, upper, tost = result.tests

    p_value, (t1, p1, df1), (t2, p2, _df2) = ttost_paired(before, after, -margin, margin)
    assert tost.p_value == pytest.approx(float(p_value), abs=P_ATOL)
    assert lower.statistic == pytest.approx(float(t1), rel=STAT_RTOL)
    assert lower.p_value == pytest.approx(float(p1), abs=P_ATOL)
    assert upper.statistic == pytest.approx(float(t2), rel=STAT_RTOL)
    assert upper.p_value == pytest.approx(float(p2), abs=P_ATOL)
    assert tost.p_value == pytest.approx(max(lower.p_value, upper.p_value), abs=P_ATOL)
    assert lower.df == pytest.approx(float(df1), rel=STAT_RTOL) == 23.0
    # The tool's convention is the first column less the second, as the t tests use.
    assert result.estimates[0].value == pytest.approx(float(np.mean(before - after)), rel=STAT_RTOL)


def test_the_welch_independent_tost_matches_statsmodels() -> None:
    rng = np.random.default_rng(3)
    first = rng.normal(0.1, 1.0, 28)
    second = rng.normal(0.25, 2.0, 33)
    margin = 0.6
    result = _independent(first, second, margin=margin)
    lower, upper, tost = result.tests

    p_value, (t1, p1, _df1), (t2, p2, _df2) = ttost_ind(
        first, second, -margin, margin, usevar="unequal"
    )
    assert tost.p_value == pytest.approx(float(p_value), abs=P_ATOL)
    assert lower.statistic == pytest.approx(float(t1), rel=STAT_RTOL)
    assert lower.p_value == pytest.approx(float(p1), abs=P_ATOL)
    assert upper.statistic == pytest.approx(float(t2), rel=STAT_RTOL)
    assert upper.p_value == pytest.approx(float(p2), abs=P_ATOL)
    assert tost.p_value == pytest.approx(max(lower.p_value, upper.p_value), abs=P_ATOL)

    first_variance = float(np.var(first, ddof=1)) / first.size
    second_variance = float(np.var(second, ddof=1)) / second.size
    degrees = (first_variance + second_variance) ** 2 / (
        first_variance**2 / (first.size - 1) + second_variance**2 / (second.size - 1)
    )
    assert lower.df == pytest.approx(degrees, rel=STAT_RTOL)
    estimate = result.estimates[0]
    assert estimate.value == pytest.approx(float(np.mean(first) - np.mean(second)), rel=STAT_RTOL)
    assert estimate.se == pytest.approx(math.sqrt(first_variance + second_variance), rel=STAT_RTOL)


# --------------------------------------------------------------------------- the worked example


def test_the_worked_example_gives_the_hand_computed_numbers() -> None:
    values = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])
    result = _one(values, margin=1.0)
    difference = result.estimates[0]
    lower, upper, tost = result.tests

    # The mean is 0, the sample SD is 1, and the SE of the mean is 1/sqrt(5).
    standard_error = 1.0 / math.sqrt(5.0)
    statistic = math.sqrt(5.0)
    assert difference.value == pytest.approx(0.0, abs=1e-15)
    assert difference.se == pytest.approx(standard_error, rel=STAT_RTOL)
    assert lower.statistic == pytest.approx(statistic, rel=STAT_RTOL)
    assert upper.statistic == pytest.approx(-statistic, rel=STAT_RTOL)
    assert lower.p_value == pytest.approx(0.044504671250042836, abs=P_ATOL)
    assert upper.p_value == pytest.approx(0.044504671250042836, abs=P_ATOL)
    assert tost.p_value == pytest.approx(0.044504671250042836, abs=P_ATOL)

    # The interval at the confidence level is a 95 % Student t interval; the TOST reads the
    # 90 % interval, and both are on the difference's scale.
    half_95 = float(scipy_stats.t.ppf(0.975, 4)) * standard_error
    assert difference.lower == pytest.approx(-half_95, rel=STAT_RTOL)
    assert difference.upper == pytest.approx(half_95, rel=STAT_RTOL)
    rows = dict(result.tables[1].rows)
    assert rows["The TOST's 90 % interval, lower"] == pytest.approx(-0.9533908663681715, rel=1e-9)
    assert rows["The TOST's 90 % interval, upper"] == pytest.approx(0.9533908663681715, rel=1e-9)
    assert rows["TOST p-value"] == pytest.approx(0.044504671250042836, abs=P_ATOL)

    # The result itself says what the estimate is and what the decision is.
    assert difference.label == "Mean of y less zero"
    assert "are consistent with equivalence" in result.interpretation
    assert "are not consistent" not in result.interpretation
    assert "lies inside the margin" in result.interpretation


def test_the_equivalence_decision_is_reported_both_ways() -> None:
    values = np.array([-1.0, -1.0, 0.0, 1.0, 1.0])

    inside = _one(values, margin=1.0)
    outside = _one(values, margin=0.9)

    assert inside.tests[2].p_value < 0.05
    assert outside.tests[2].p_value > 0.05
    assert outside.tests[2].p_value == pytest.approx(0.057238594755735055, abs=P_ATOL)
    assert "are consistent with equivalence" in inside.interpretation
    assert "are not consistent with equivalence" in outside.interpretation
    assert "lies inside the margin" in inside.interpretation
    assert "is not contained in the margin" in outside.interpretation


# --------------------------------------------------------------------------- refusals


@pytest.mark.parametrize("margin", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
def test_a_margin_that_is_not_a_positive_finite_number_is_refused(margin: float) -> None:
    with pytest.raises(ToolError) as refused:
        _one(np.arange(10.0), margin=margin)
    assert refused.value.code == "INVALID_OPTION"
    assert "margin" in refused.value.message


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.5, float("nan"), float("inf")])
def test_a_confidence_level_outside_zero_and_one_is_refused(level: float) -> None:
    with pytest.raises(ToolError) as refused:
        _one(np.arange(10.0), margin=1.0, level=level)
    assert refused.value.code == "INVALID_OPTION"


def test_the_columns_the_kind_does_not_take_are_refused() -> None:
    column = _column("y", np.arange(10.0))
    cases = [
        {"kind": "one_sample", "margin": 1.0},
        {"kind": "one_sample", "values": column, "a": column, "margin": 1.0},
        {"kind": "one_sample", "values": column, "b": column, "margin": 1.0},
        {"kind": "paired", "a": column, "margin": 1.0},
        {"kind": "paired", "values": column, "margin": 1.0},
        {"kind": "independent", "b": column, "margin": 1.0},
        {"kind": "independent", "values": column, "a": column, "b": column, "margin": 1.0},
    ]
    for options in cases:
        with pytest.raises(ToolError) as refused:
            _run(**options)
        assert refused.value.code == "INVALID_OPTION", options


def test_a_one_sample_test_needs_three_values() -> None:
    with pytest.raises(ToolError) as refused:
        _one([1.0, 2.0], margin=1.0)
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "3" in refused.value.message


def test_a_paired_test_needs_two_complete_pairs() -> None:
    with pytest.raises(ToolError) as refused:
        _paired([1.0], [2.0], margin=1.0)
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "2" in refused.value.message


def test_an_independent_group_of_one_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        _independent([1.0, 2.0, 3.0], [4.0], margin=1.0)
    assert refused.value.code == "GROUP_OF_ONE"


def test_a_column_that_does_not_vary_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        _one([4.0, 4.0, 4.0, 4.0], margin=1.0)
    assert refused.value.code == "CONSTANT_COLUMN"

    with pytest.raises(ToolError) as paired:
        _paired([1.0, 2.0, 3.0], [0.0, 1.0, 2.0], margin=1.0)
    assert paired.value.code == "CONSTANT_COLUMN"

    with pytest.raises(ToolError) as independent:
        _independent([1.0, 1.0, 1.0], [2.0, 2.0, 2.0], margin=1.0)
    assert independent.value.code == "CONSTANT_COLUMN"


# --------------------------------------------------------------------------- rows and counts


def test_missing_and_non_finite_values_are_listed_not_dropped() -> None:
    result = _one([1.0, float("nan"), 3.0, float("inf"), 5.0, 7.0, float("-inf")], margin=2.0)

    assert result.counts == Counts(n_offered=7, n_used=4, n_excluded=3)
    assert result.excluded == (
        ExcludedRow(index=1, reason="missing in y"),
        ExcludedRow(index=3, reason="not a finite number in y"),
        ExcludedRow(index=6, reason="not a finite number in y"),
    )
    assert result.excluded_unlisted == 0


def test_a_row_missing_in_one_column_of_a_pair_is_left_out_of_both() -> None:
    result = _run(
        kind="paired",
        a=_column("before", [1.0, 2.0, 3.0, float("nan"), 5.0]),
        b=_column("after", [2.0, 2.0, float("nan"), 4.0, 6.0]),
        margin=1.0,
    )

    assert result.counts == Counts(n_offered=5, n_used=3, n_excluded=2)
    assert result.excluded == (
        ExcludedRow(index=2, reason="missing in after"),
        ExcludedRow(index=3, reason="missing in before"),
    )
    assert result.tests[0].df == 2.0


def test_each_independent_column_keeps_its_own_rows_and_lists_its_missing_values() -> None:
    result = _run(
        kind="independent",
        a=_column("first", [1.0, 2.0, float("nan"), 4.0]),
        b=_column("second", [2.0, 3.0, 4.0, 5.0]),
        margin=2.0,
    )

    assert result.counts == Counts(n_offered=8, n_used=7, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=2, reason="missing in first"),)
    assert result.tests[0].df != 6.0  # Welch's degrees, not the pooled n1 + n2 - 2


# --------------------------------------------------------------------------- assumption checks


def test_the_one_sample_test_checks_normality() -> None:
    result = _one(np.random.default_rng(4).normal(0.0, 1.0, 60), margin=0.5)
    (normality,) = result.assumptions
    assert normality.id == "normality"
    assert normality.verdict is Verdict.PASS
    assert normality.statistic is not None and normality.statistic.startswith("W = ")


def test_the_independent_test_checks_the_normality_of_each_group() -> None:
    rng = np.random.default_rng(5)
    result = _independent(rng.normal(0.0, 1.0, 40), rng.normal(0.2, 1.0, 40), margin=0.5)
    assert [check.id for check in result.assumptions] == ["normality_first", "normality_second"]


def test_the_paired_test_checks_normality_and_the_completeness_of_the_pairs() -> None:
    rng = np.random.default_rng(6)
    before = rng.normal(1.0, 0.2, 30)
    complete = _paired(before, before + rng.normal(0.0, 0.1, 30), margin=0.2)
    checks = {check.id: check for check in complete.assumptions}
    assert set(checks) == {"normality", "complete_pairs"}
    assert checks["complete_pairs"].verdict is Verdict.PASS

    incomplete = _run(
        kind="paired",
        a=_column("before", [1.0, 2.0, 3.0, float("nan"), 5.0]),
        b=_column("after", [2.0, 4.0, 5.0, 7.0, 9.0]),
        margin=1.0,
    )
    (completeness,) = [check for check in incomplete.assumptions if check.id == "complete_pairs"]
    assert completeness.verdict is Verdict.CAUTION
    assert "1" in completeness.title


# --------------------------------------------------------------------------- warnings and words


def test_a_small_sample_and_lost_rows_are_warned_about() -> None:
    small = _one([1.0, 2.0, 3.0], margin=5.0)
    assert any("Only 3 values" in warning for warning in small.warnings)

    dropped = _one([1.0, float("nan"), 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0], margin=5.0)
    assert any("1 row was left out" in warning for warning in dropped.warnings)

    normal = _one(np.random.default_rng(7).normal(0.0, 1.0, 30), margin=1.0)
    assert normal.warnings == ()


def test_the_words_name_the_methods_and_claim_no_proof() -> None:
    rng = np.random.default_rng(8)
    before = rng.normal(1.0, 0.2, 30)
    results = [
        _one(rng.normal(0.0, 1.0, 30), margin=1.0),
        _paired(before, before + rng.normal(0.0, 0.1, 30), margin=0.5),
        _independent(rng.normal(0.0, 1.0, 40), rng.normal(0.2, 1.0, 40), margin=1.0),
    ]
    for result in results:
        texts = [result.title, result.interpretation, result.methods_fragment, *result.warnings]
        for check in result.assumptions:
            texts += [check.title, check.evidence, check.explanation, check.next_step or ""]
        for test in result.tests:
            texts += [test.name, test.method, test.null_hypothesis]
        for text in texts:
            assert not claims_proof(text), text

    assert "TOST" in results[0].methods_fragment
    assert "Shapiro-Wilk" in results[0].methods_fragment
    assert "Welch" in results[2].methods_fragment


# --------------------------------------------------------------------------- the blocks


def test_every_p_value_text_is_the_shared_reading() -> None:
    result = _independent(
        np.random.default_rng(9).normal(0.0, 1.0, 30),
        np.random.default_rng(10).normal(0.2, 1.0, 30),
        margin=0.5,
    )
    for test in result.tests:
        assert test.p_value_text == p_text(test.p_value)
        assert test.effect == result.estimates[0]


def test_the_tables_hold_the_difference_the_margin_and_both_one_sided_tests() -> None:
    result = _one(np.random.default_rng(11).normal(0.05, 0.3, 25), margin=0.5)

    assert [table.title for table in result.tables] == [
        "Summary by group",
        "Difference and margin",
        "One-sided tests",
    ]
    difference_rows = dict(result.tables[1].rows)
    estimate = result.estimates[0]
    assert estimate.se is not None
    assert difference_rows["Mean of y less zero"] == pytest.approx(estimate.value, rel=STAT_RTOL)
    assert difference_rows["Standard error"] == pytest.approx(estimate.se, rel=STAT_RTOL)
    assert difference_rows["Equivalence margin"] == 0.5
    assert difference_rows["Lower equivalence bound"] == -0.5
    assert difference_rows["Upper equivalence bound"] == 0.5
    assert difference_rows["TOST p-value"] == pytest.approx(result.tests[2].p_value, abs=P_ATOL)

    rows = result.tables[2].rows
    assert [row[0] for row in rows] == [
        "Lower one-sided test",
        "Upper one-sided test",
        "TOST (larger p-value)",
    ]
    lower, upper, tost = result.tests
    assert lower.statistic is not None
    assert rows[0][1] == pytest.approx(lower.statistic, rel=STAT_RTOL)
    assert rows[0][3] == pytest.approx(lower.p_value, abs=P_ATOL)
    assert rows[1][3] == pytest.approx(upper.p_value, abs=P_ATOL)
    assert rows[2][3] == pytest.approx(tost.p_value, abs=P_ATOL)


def test_the_result_is_plain_json_and_round_trips_as_its_own_classes() -> None:
    rng = np.random.default_rng(12)
    result = _paired(
        rng.normal(1.0, 0.2, 30),
        rng.normal(1.02, 0.2, 30),
        margin=0.5,
    )

    dump = result.model_dump(mode="json")
    assert json.loads(json.dumps(dump)) == dump
    back = ToolResult.model_validate_json(json.dumps(dump))
    assert back == result
    assert isinstance(back.tables[0], Table)
    assert back.assumptions[0].verdict is Verdict.PASS
    assert back.tests[2].statistic is None
    assert back.plots == ()


def test_the_difference_follows_the_t_tests_convention() -> None:
    rng = np.random.default_rng(13)
    first = rng.normal(1.0, 0.3, 30)
    second = rng.normal(1.2, 0.4, 30)
    independent = _independent(first, second, margin=0.5)
    assert independent.estimates[0].value == pytest.approx(
        float(np.mean(first) - np.mean(second)), rel=STAT_RTOL
    )
    assert independent.estimates[0].label == "Difference of means, first less second"

    before = rng.normal(2.0, 0.3, 25)
    after = before + rng.normal(0.1, 0.2, 25)
    paired = _paired(before, after, margin=0.5)
    assert paired.estimates[0].value == pytest.approx(float(np.mean(before - after)), rel=STAT_RTOL)
    assert paired.estimates[0].label == "Mean of the differences, before less after"


# --------------------------------------------------------------------------- the registry


def test_the_registry_lists_and_runs_the_tool() -> None:
    assert "curvestudio.tools.stats.equivalence" in TOOL_MODULES

    info = TOOLS.info("equivalence")
    assert (info.name, info.family, info.title, info.needs_data) == (
        "equivalence",
        "means",
        "Equivalence test (TOST)",
        True,
    )
    assert [(field.name, field.kind, field.label, field.required) for field in info.fields] == [
        ("kind", "option", "Kind of test", False),
        ("values", "column", "Values", False),
        ("a", "column", "First column", False),
        ("b", "column", "Second column", False),
        ("margin", "option", "Equivalence margin", True),
        ("level", "option", "Level", False),
    ]
    assert all(field.description for field in info.fields)
    assert "equivalence" in [entry.name for entry in catalogue()]

    values = _column("y", np.arange(20.0))
    request = TOOLS.build_request(
        "equivalence",
        {"kind": "one_sample", "values": "y", "margin": 2.0, "level": 0.9},
        column=lambda name: values,
        group=_no_group,
    )
    assert isinstance(request, EquivalenceRequest)
    assert request.values is values and request.margin == 2.0 and request.level == 0.9
    assert TOOLS.run("equivalence", request).tool == "equivalence"


def test_the_registry_refuses_a_missing_margin() -> None:
    values = _column("y", np.arange(20.0))
    with pytest.raises(ToolError) as refused:
        TOOLS.build_request(
            "equivalence",
            {"values": "y"},
            column=lambda name: values,
            group=_no_group,
        )
    assert refused.value.code == "INVALID_OPTION"
    assert refused.value.message.startswith("margin: ")
