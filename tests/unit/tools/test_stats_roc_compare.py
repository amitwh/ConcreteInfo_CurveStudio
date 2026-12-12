"""The ROC curve comparison tool: two areas, their difference, and DeLong's paired test.

Each area is checked against the Mann-Whitney rank formula written out in this file and
against ``scipy.stats.mannwhitneyu`` on the same rows. DeLong's variance, the covariance
between the two curves and the z statistic are checked against an independent implementation
written here, its placement values computed row by row rather than by the tool's searchsorted
route; the method is DeLong, DeLong and Clarke-Pearson (1988), *Biometrics* 44(3):837-845.
The published pROC aSAH area is reproduced as the second oracle, as in the ROC curve tests.

The tool's properties are checked too: the same score twice gives a zero difference and
p = 1, and the direction can be reversed for both scores at once. Every refusal is checked,
as are the rows left out, the JSON round trip and the registry.
"""

import math
from collections.abc import Sequence

import numpy as np
import pytest
from pydantic import BaseModel
from scipy import stats
from test_stats_roc import _ASAH

from curvestudio.data import Column, DataError, GroupColumn
from curvestudio.tools import ToolError
from curvestudio.tools._wording import claims_proof
from curvestudio.tools.stats import (
    Counts,
    ToolResult,
    Verdict,
    build_request,
    catalogue,
    run_tool,
)
from curvestudio.tools.stats.registry import TOOL_MODULES, TOOLS
from curvestudio.tools.stats.roc_compare import RocCompareRequest, run_roc_compare

AUC_RTOL = 1e-12
P_ATOL = 1e-10

_NEGATIVE_A = [0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0]
_POSITIVE_A = [1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 6.0, 8.0, 9.0, 10.0]
_NEGATIVE_B = [1.0, 0.0, 3.0, 2.0, 4.0, 3.0, 7.0, 6.0, 8.0, 9.0]
_POSITIVE_B = [2.0, 1.0, 3.0, 2.0, 6.0, 4.0, 7.0, 5.0, 10.0, 8.0]
"""Two scores over the same twenty rows, ten negative and ten positive, with ties in each."""


def _column(
    values: Sequence[float], name: str = "score", rows: Sequence[int] | None = None
) -> Column:
    positions = list(range(len(values))) if rows is None else list(rows)
    return Column(
        name=name,
        values=np.asarray(values, dtype=np.float64),
        rows=np.asarray(positions, dtype=np.intp),
    )


def _group(
    labels: Sequence[str], name: str = "outcome", rows: Sequence[int] | None = None
) -> GroupColumn:
    positions = list(range(len(labels))) if rows is None else list(rows)
    return GroupColumn(
        name=name,
        labels=np.asarray(labels, dtype=object),
        rows=np.asarray(positions, dtype=np.intp),
    )


def _request(
    score_a: Column,
    score_b: Column,
    outcome: GroupColumn,
    *,
    higher_is_positive: bool = True,
    level: float = 0.95,
) -> RocCompareRequest:
    return RocCompareRequest(
        score_a=score_a,
        score_b=score_b,
        outcome=outcome,
        higher_is_positive=higher_is_positive,
        level=level,
    )


def _two_scores(
    negative_a: Sequence[float],
    positive_a: Sequence[float],
    negative_b: Sequence[float],
    positive_b: Sequence[float],
) -> tuple[Column, Column, GroupColumn]:
    """Two score columns and the labels that split the same rows, the positive class second."""
    labels = ["neg"] * len(negative_a) + ["pos"] * len(positive_a)
    return (
        _column(list(negative_a) + list(positive_a), "score_a"),
        _column(list(negative_b) + list(positive_b), "score_b"),
        _group(labels),
    )


def _sample() -> tuple[Column, Column, GroupColumn]:
    return _two_scores(_NEGATIVE_A, _POSITIVE_A, _NEGATIVE_B, _POSITIVE_B)


def _estimate(result: ToolResult, label: str):
    for found in result.estimates:
        if found.label == label:
            return found
    raise AssertionError(f"no estimate labelled {label!r}: {[e.label for e in result.estimates]}")


def _asah_case() -> tuple[Column, Column, GroupColumn]:
    rows = [line.split(",") for line in _ASAH.strip().splitlines()]
    labels = [row[0] for row in rows]
    values = [float(row[1]) for row in rows]
    reverse = max(values) + min(values)
    return (
        _column(values, "ndka"),
        _column([reverse - value for value in values], "ndka_reversed"),
        _group(labels),
    )


def _written_u(positive: Sequence[float], negative: Sequence[float]) -> float:
    """The Mann-Whitney U by its definition: wins plus one half for each tie."""
    return sum(1.0 if x > y else 0.5 if x == y else 0.0 for x in positive for y in negative)


def _placements_by_definition(
    positive: np.ndarray, negative: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """V10 and V01 row by row, the DeLong placement values written from their meaning."""
    v10 = np.array(
        [np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for n in negative]) for p in positive]
    )
    v01 = np.array(
        [np.mean([1.0 if p > n else 0.5 if p == n else 0.0 for p in positive]) for n in negative]
    )
    return v10, v01


def _delong_two(
    score_a: np.ndarray, score_b: np.ndarray, is_positive: np.ndarray
) -> tuple[float, float, float, float, float, float, float]:
    """DeLong's statistics for two correlated curves, written from the 1988 paper.

    Each curve has placement values V10 (positives against negatives) and V01 (negatives
    against positives), whose means are its area. The variance of an area is ``s10 / n1 +
    s01 / n0``; between two curves the covariance adds the paired covariances of V10 and V01
    the same way, and the variance of the difference is ``var_a + var_b - 2 * cov``.
    """
    positive_a = score_a[is_positive]
    negative_a = score_a[~is_positive]
    positive_b = score_b[is_positive]
    negative_b = score_b[~is_positive]
    n1, n0 = positive_a.size, negative_a.size
    a10, a01 = _placements_by_definition(positive_a, negative_a)
    b10, b01 = _placements_by_definition(positive_b, negative_b)
    area_a = float(np.mean(a10))
    area_b = float(np.mean(b10))
    var_a = float(np.var(a10, ddof=1)) / n1 + float(np.var(a01, ddof=1)) / n0
    var_b = float(np.var(b10, ddof=1)) / n1 + float(np.var(b01, ddof=1)) / n0
    cov = float(np.cov(a10, b10, ddof=1)[0, 1]) / n1 + float(np.cov(a01, b01, ddof=1)[0, 1]) / n0
    var_diff = var_a + var_b - 2.0 * cov
    z = (area_a - area_b) / math.sqrt(var_diff)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return area_a, area_b, math.sqrt(var_a), math.sqrt(var_b), math.sqrt(var_diff), z, p


# --------------------------------------------------------------------------- the contract


def test_the_result_is_the_contract_with_two_curves_and_a_table() -> None:
    score_a, score_b, outcome = _sample()

    result = run_roc_compare(_request(score_a, score_b, outcome))

    assert type(result) is ToolResult
    assert result.tool == "roccompare"
    assert result.title == "ROC curve comparison of score_a and score_b by outcome"
    assert result.level == 0.95
    assert result.counts == Counts(n_offered=20, n_used=20, n_excluded=0)
    assert [estimate.label for estimate in result.estimates] == [
        "Area under the curve of score_a",
        "Area under the curve of score_b",
        "Difference of the areas (score_a - score_b)",
    ]
    assert len(result.tests) == 1
    test = result.tests[0]
    assert test.name == "DeLong's test of two correlated areas"
    assert test.null_hypothesis == "the two scores have the same area under the curve"
    assert test.effect == result.estimates[2]
    assert [check.id for check in result.assumptions] == ["independence"]
    assert result.assumptions[0].verdict is Verdict.NOT_APPLICABLE
    assert [found.title for found in result.tables] == ["Areas under the curve"]
    assert [column.label for column in result.tables[0].columns] == [
        "Curve",
        "Area",
        "SE",
        "Lower",
        "Upper",
    ]
    assert [column.kind for column in result.tables[0].columns] == [
        "text",
        "number",
        "number",
        "number",
        "number",
    ]
    assert len(result.tables[0].rows) == 3
    assert "10 positive rows ('pos') and 10 negative rows ('neg')" in result.tables[0].note
    assert result.plots[0].kind == "lines"
    assert result.plots[0].title == "ROC curves"
    assert [series.label for series in result.plots[0].series] == ["score_a", "score_b", "Chance"]
    assert result.plots[0].series[2].x == (0.0, 1.0)
    assert result.plots[0].series[2].y == (0.0, 1.0)
    assert result.plots[0].series[0].x[0] == 0.0 and result.plots[0].series[0].y[0] == 0.0
    assert result.plots[0].series[0].x[-1] == 1.0 and result.plots[0].series[0].y[-1] == 1.0
    assert result.warnings == ()
    assert "does not establish a diagnosis" in result.interpretation


# --------------------------------------------------------------------------- references


def test_each_area_is_the_mann_whitney_rank_formula_and_matches_scipy() -> None:
    score_a, score_b, outcome = _sample()

    result = run_roc_compare(_request(score_a, score_b, outcome))

    for label, positive, negative in (
        ("Area under the curve of score_a", _POSITIVE_A, _NEGATIVE_A),
        ("Area under the curve of score_b", _POSITIVE_B, _NEGATIVE_B),
    ):
        written = _written_u(positive, negative)
        expected = written / (len(positive) * len(negative))
        assert _estimate(result, label).value == pytest.approx(expected, rel=AUC_RTOL)

        reference = stats.mannwhitneyu(
            positive, negative, alternative="two-sided", method="asymptotic"
        )
        assert reference.statistic / (len(positive) * len(negative)) == pytest.approx(
            expected, rel=AUC_RTOL
        )


def test_the_published_asah_area_is_reproduced_beside_a_reversed_score() -> None:
    score_a, score_b, outcome = _asah_case()

    result = run_roc_compare(_request(score_a, score_b, outcome))

    area_a = _estimate(result, "Area under the curve of ndka")
    area_b = _estimate(result, "Area under the curve of ndka_reversed")
    assert result.counts == Counts(n_offered=113, n_used=113, n_excluded=0)
    assert round(area_a.value, 3) == 0.612
    assert area_a.lower == pytest.approx(0.5012, abs=5e-5)
    assert area_a.upper == pytest.approx(0.7227, abs=5e-5)
    # A strictly decreasing transform sweeps the same curve backwards.
    assert round(area_b.value, 3) == 0.388
    assert area_b.value == pytest.approx(1.0 - area_a.value, rel=AUC_RTOL)
    assert "41 positive rows ('Poor') and 72 negative rows ('Good')" in result.tables[0].note
    assert result.warnings == ()


def test_the_delong_variance_covariance_and_z_follow_the_1988_paper() -> None:
    """The paired placements give the variance of the difference and the z statistic.

    The independent implementation below reads every placement value from its definition,
    row by row, rather than through the tool's sorted arrays; its arithmetic is the one in
    DeLong, DeLong and Clarke-Pearson (1988), *Biometrics* 44(3):837-845, section 3.
    """
    score_a, score_b, outcome = _sample()
    values_a = np.asarray(_NEGATIVE_A + _POSITIVE_A, dtype=np.float64)
    values_b = np.asarray(_NEGATIVE_B + _POSITIVE_B, dtype=np.float64)
    is_positive = np.asarray([False] * 10 + [True] * 10)

    expected = _delong_two(values_a, values_b, is_positive)
    result = run_roc_compare(_request(score_a, score_b, outcome))
    area_a = _estimate(result, "Area under the curve of score_a")
    area_b = _estimate(result, "Area under the curve of score_b")
    difference = _estimate(result, "Difference of the areas (score_a - score_b)")

    assert area_a.value == pytest.approx(expected[0], rel=AUC_RTOL)
    assert area_b.value == pytest.approx(expected[1], rel=AUC_RTOL)
    assert area_a.se == pytest.approx(expected[2], rel=AUC_RTOL)
    assert area_b.se == pytest.approx(expected[3], rel=AUC_RTOL)
    assert difference.value == pytest.approx(expected[0] - expected[1], rel=AUC_RTOL)
    assert difference.se == pytest.approx(expected[4], rel=AUC_RTOL)
    assert result.tests[0].statistic == pytest.approx(expected[5], rel=AUC_RTOL)
    assert result.tests[0].p_value == pytest.approx(expected[6], abs=P_ATOL)

    critical = float(stats.norm.ppf(0.975))
    assert area_a.lower == pytest.approx(expected[0] - critical * expected[2], rel=1e-12)
    assert area_a.upper == pytest.approx(expected[0] + critical * expected[2], rel=1e-12)
    assert difference.lower == pytest.approx(difference.value - critical * expected[4], rel=1e-12)
    assert difference.upper == pytest.approx(difference.value + critical * expected[4], rel=1e-12)


# --------------------------------------------------------------------------- properties


def test_the_same_score_twice_gives_a_zero_difference_and_p_one() -> None:
    score_a, _score_b, outcome = _sample()
    same = _column(list(_NEGATIVE_A) + list(_POSITIVE_A), "score_b")

    result = run_roc_compare(_request(score_a, same, outcome))

    area_a = _estimate(result, "Area under the curve of score_a")
    area_b = _estimate(result, "Area under the curve of score_b")
    difference = _estimate(result, "Difference of the areas (score_a - score_b)")
    assert area_a.value == area_b.value
    assert difference.value == 0.0
    assert difference.se == pytest.approx(0.0, abs=1e-12)
    assert difference.lower == pytest.approx(0.0, abs=1e-12)
    assert difference.upper == pytest.approx(0.0, abs=1e-12)
    assert result.tests[0].statistic == 0.0
    assert result.tests[0].p_value == 1.0
    assert result.tests[0].p_value_text == "p = 1.000"


def test_a_lower_score_can_be_read_as_positive_for_both_curves() -> None:
    score_a, score_b, outcome = _sample()
    forward = run_roc_compare(_request(score_a, score_b, outcome))
    backward = run_roc_compare(_request(score_a, score_b, outcome, higher_is_positive=False))

    for label in ("Area under the curve of score_a", "Area under the curve of score_b"):
        assert _estimate(backward, label).value == pytest.approx(
            1.0 - _estimate(forward, label).value, rel=AUC_RTOL
        )
    # Both areas become one minus themselves, so the difference is negated.
    forward_difference = _estimate(forward, "Difference of the areas (score_a - score_b)")
    backward_difference = _estimate(backward, "Difference of the areas (score_a - score_b)")
    assert backward_difference.value == pytest.approx(-forward_difference.value, rel=AUC_RTOL)
    assert "negated" in backward.methods_fragment


# --------------------------------------------------------------------------- edge cases


def test_an_outcome_with_three_levels_is_refused() -> None:
    labels = ["a", "b", "c"] * 4
    score_a = _column([float(value) for value in range(len(labels))], "score_a")
    score_b = _column([float(value) % 5.0 for value in range(len(labels))], "score_b")

    with pytest.raises(ToolError) as refused:
        run_roc_compare(_request(score_a, score_b, _group(labels)))
    assert refused.value.code == "LEVELS_REQUIRED"
    assert "3 labels" in refused.value.message
    assert "exactly two" in refused.value.message


def test_four_rows_in_a_class_are_refused() -> None:
    score_a, score_b, outcome = _two_scores(
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        [6.0, 7.0, 8.0, 9.0],
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        [7.0, 8.0, 9.0, 10.0],
    )

    with pytest.raises(ToolError) as refused:
        run_roc_compare(_request(score_a, score_b, outcome))
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "at least 5" in refused.value.message
    assert "'pos' holds 4" in refused.value.message


def test_a_constant_score_is_refused() -> None:
    score_a = _column([5.0] * 12, "score_a")
    score_b = _column([float(value) for value in range(12)], "score_b")
    outcome = _group(["neg"] * 6 + ["pos"] * 6)

    with pytest.raises(ToolError) as refused:
        run_roc_compare(_request(score_a, score_b, outcome))
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "score_a" in refused.value.message
    assert "1 distinct value" in refused.value.message


def test_a_level_outside_zero_to_one_is_refused() -> None:
    score_a, score_b, outcome = _sample()

    with pytest.raises(ToolError) as refused:
        run_roc_compare(_request(score_a, score_b, outcome, level=1.0))
    assert refused.value.code == "INVALID_OPTION"


def test_a_missing_column_is_refused_by_the_registry() -> None:
    score_a, score_b, outcome = _sample()
    columns = {"a": score_a, "b": score_b}
    groups = {"o": outcome}

    def column(name: str) -> Column:
        if name not in columns:
            raise DataError("UNKNOWN_COLUMN", f"Column {name!r} does not exist")
        return columns[name]

    with pytest.raises(ToolError) as refused:
        build_request(
            "roccompare",
            {"score_a": "nope", "score_b": "b", "outcome": "o"},
            column=column,
            group=lambda name: groups[name],
        )
    assert refused.value.code == "UNKNOWN_COLUMN"
    assert "nope" in refused.value.message


def test_a_request_that_is_not_its_own_is_refused() -> None:
    class Other(BaseModel):
        x: int = 1

    with pytest.raises(ToolError) as refused:
        run_roc_compare(Other())
    assert refused.value.code == "INVALID_OPTION"
    assert "RocCompareRequest" in refused.value.message


# --------------------------------------------------------------------------- excluded rows


def test_the_excluded_rows_are_listed_with_their_reason_and_the_warnings_are_raised() -> None:
    values_a = [float(value) for value in range(1, 13)] + [float("nan"), 99.0]
    values_b = [float(value) for value in range(1, 13)] + [50.0, float("nan")]
    labels = ["neg"] * 6 + ["pos"] * 6 + ["pos"]

    result = run_roc_compare(
        _request(
            _column(values_a, "a"),
            _column(values_b, "b"),
            _group(labels, "g", rows=list(range(13))),
        )
    )

    assert result.counts == Counts(n_offered=14, n_used=12, n_excluded=2)
    assert [(row.index, row.reason) for row in result.excluded] == [
        (12, "missing in a"),
        (13, "no group label in g"),
    ]
    assert result.excluded_unlisted == 0
    assert len(result.warnings) == 2
    assert any("positive rows" in warning for warning in result.warnings)
    assert any("negative rows" in warning for warning in result.warnings)


# --------------------------------------------------------------------------- words and JSON


def test_the_words_name_the_methods_and_claim_no_proof() -> None:
    score_a, score_b, outcome = _sample()
    result = run_roc_compare(_request(score_a, score_b, outcome))

    texts = [result.title, result.interpretation, result.methods_fragment, *result.warnings]
    for check in result.assumptions:
        texts += [check.title, check.evidence, check.explanation, check.next_step or ""]
    for text in texts:
        assert not claims_proof(text), text

    for phrase in ("receiver operating characteristic", "Mann-Whitney", "DeLong", "1988"):
        assert phrase in result.methods_fragment, phrase
    assert "correlated" in result.methods_fragment
    assert "does not establish a diagnosis" in result.interpretation
    assert "evidence that the two scores rank the rows differently" in result.interpretation


def test_the_result_survives_a_json_round_trip_without_a_nan() -> None:
    score_a, score_b, outcome = _sample()

    result = run_roc_compare(_request(score_a, score_b, outcome))
    payload = result.model_dump_json()

    assert ToolResult.model_validate_json(payload) == result
    assert "NaN" not in payload


# --------------------------------------------------------------------------- registration


def test_the_tool_is_registered_under_measurement_with_described_fields() -> None:
    assert "curvestudio.tools.stats.roc_compare" in TOOL_MODULES
    assert TOOL_MODULES.index("curvestudio.tools.stats.roc_compare") == (
        TOOL_MODULES.index("curvestudio.tools.stats.roc") + 1
    )
    assert "roccompare" in TOOLS
    spec = TOOLS["roccompare"]
    assert spec.family == "measurement"
    assert spec.title == "ROC curve comparison"
    assert spec.summary == (
        "Compares two scores' areas under the ROC curve on the same rows, by DeLong's test."
    )

    info = TOOLS.info("roccompare")
    assert info.needs_data
    assert [field.name for field in info.fields] == [
        "score_a",
        "score_b",
        "outcome",
        "higher_is_positive",
        "level",
    ]
    assert [field.kind for field in info.fields] == [
        "column",
        "column",
        "group",
        "option",
        "option",
    ]
    assert [field.label for field in info.fields] == [
        "Score A",
        "Score B",
        "Outcome",
        "A higher score means positive",
        "Level",
    ]
    assert all(field.description for field in info.fields)
    assert info.fields[-1].option_schema is not None
    assert {entry.name for entry in catalogue() if entry.family == "measurement"} >= {
        "roc",
        "roccompare",
    }


def test_the_registry_builds_and_runs_the_comparison_from_column_names() -> None:
    score_a, score_b, outcome = _sample()
    columns = {"a": score_a, "b": score_b}
    groups = {"o": outcome}

    request = build_request(
        "roccompare",
        {
            "score_a": "a",
            "score_b": "b",
            "outcome": "o",
            "higher_is_positive": True,
            "level": 0.9,
        },
        column=lambda name: columns[name],
        group=lambda name: groups[name],
    )
    assert isinstance(request, RocCompareRequest) and request.level == 0.9
    result = run_tool("roccompare", request)
    assert result.tool == "roccompare" and result.level == 0.9
