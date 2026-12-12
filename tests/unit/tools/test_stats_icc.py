"""The intraclass correlation tool: ICC(2,1) from a two-way analysis of variance.

The reference example is the worked one of Shrout and Fleiss (1979), "Intraclass
correlations: uses in assessing rater reliability", *Psychological Bulletin*, 86(2), 420-428:
six subjects scored by four raters, with ICC(2,1) reported as about .29. The mean squares and
the F ratio are checked beside it, and the interval is rebuilt here from independently taken
F quantiles and the published formula.

A second, small case is computed by hand in this file with plain loops, so the vectorised mean
squares are held to the definition rather than to themselves. The refusals, the exclusion of a
row or a non-numeric cell, and the JSON round trip are checked as well.
"""

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats as scipy_stats

from curvestudio.data import Column
from curvestudio.tools import ToolError
from curvestudio.tools._wording import claims_proof
from curvestudio.tools.stats import (
    Counts,
    Estimate,
    ExcludedRow,
    ToolResult,
    build_request,
    catalogue,
    run_tool,
)
from curvestudio.tools.stats.icc import IccRequest, run_icc
from curvestudio.tools.stats.registry import TOOL_MODULES, TOOLS

STAT_RTOL = 1e-9
"""The tolerance on a number the test computes by the same formula on the same data."""

ICC_LABEL = "Intraclass correlation (ICC(2,1))"

_PUBLISHED = np.array(
    [
        [9.0, 2.0, 5.0, 8.0],
        [6.0, 1.0, 3.0, 2.0],
        [8.0, 4.0, 6.0, 8.0],
        [7.0, 1.0, 2.0, 6.0],
        [10.0, 5.0, 6.0, 9.0],
        [6.0, 2.0, 4.0, 7.0],
    ]
)
"""The 6 subjects by 4 raters of Shrout and Fleiss (1979), Table 1."""

_HAND = np.array(
    [
        [2.0, 4.0],
        [4.0, 5.0],
        [6.0, 9.0],
        [8.0, 10.0],
    ]
)
"""Four subjects by two raters, with the mean squares worked out in this file."""


def _column(name: str, values: object) -> Column:
    """A column over positions 0..n-1, as the data layer builds it."""
    array = np.asarray(values, dtype=np.float64)
    return Column(name=name, values=array, rows=np.arange(array.size, dtype=np.intp))


def _raters(data: np.ndarray) -> tuple[Column, ...]:
    return tuple(_column(f"rater{index + 1}", data[:, index]) for index in range(data.shape[1]))


def _run(**options: object) -> ToolResult:
    return run_icc(IccRequest(**options))  # type: ignore[arg-type]


def _estimate(result: ToolResult) -> Estimate:
    return next(found for found in result.estimates if found.label == ICC_LABEL)


def _squares(result: ToolResult) -> dict[str, tuple[float, int, float]]:
    """The mean-squares table as ``source -> (sum of squares, df, mean square)``."""
    table = next(found for found in result.tables if found.title == "Mean squares")
    return {
        str(row[0]): (float(row[1]), int(row[2]), float(row[3]))  # type: ignore[arg-type]
        for row in table.rows
    }


def _hand_squares(data: np.ndarray) -> tuple[float, float, float]:
    """The three sums of squares of a two-way analysis, by plain loops."""
    values = data.tolist()
    subjects = len(values)
    raters = len(values[0])
    grand = sum(sum(row) for row in values) / (subjects * raters)
    subject_means = [sum(row) / raters for row in values]
    rater_means = [
        sum(values[subject][rater] for subject in range(subjects)) / subjects
        for rater in range(raters)
    ]
    between_subjects = raters * sum((mean - grand) ** 2 for mean in subject_means)
    between_raters = subjects * sum((mean - grand) ** 2 for mean in rater_means)
    residual = sum(
        (values[subject][rater] - subject_means[subject] - rater_means[rater] + grand) ** 2
        for subject in range(subjects)
        for rater in range(raters)
    )
    return between_subjects, between_raters, residual


# --------------------------------------------------------------------------- the reference


def test_the_published_shrout_and_fleiss_example_reproduces_the_coefficient() -> None:
    result = _run(raters=_raters(_PUBLISHED))

    coefficient = _estimate(result)
    assert coefficient.value == pytest.approx(0.28976, abs=5e-5)

    squares = _squares(result)
    assert squares["Subjects (between)"][2] == pytest.approx(11.24167, abs=5e-5)
    assert squares["Raters (between)"][2] == pytest.approx(32.48611, abs=5e-5)
    assert squares["Residual"][2] == pytest.approx(1.01944, abs=5e-5)


def test_the_published_example_gives_the_f_ratio_on_five_and_fifteen_degrees_of_freedom() -> None:
    result = _run(raters=_raters(_PUBLISHED))
    squares = _squares(result)
    msr = squares["Subjects (between)"][2]
    mse = squares["Residual"][2]
    expected = msr / mse

    test = result.tests[0]

    assert test.name == "F test of the intraclass correlation"
    assert test.statistic == pytest.approx(expected, rel=STAT_RTOL)
    assert test.statistic == pytest.approx(11.02725, abs=5e-5)
    assert test.df == 5.0 and test.df_denominator == 15.0
    assert test.p_value == pytest.approx(float(scipy_stats.f.sf(expected, 5.0, 15.0)), rel=1e-9)
    assert test.effect is not None and test.effect.value == _estimate(result).value
    assert test.null_hypothesis.startswith("the intraclass correlation is zero")


def test_the_interval_is_built_from_independent_f_quantiles() -> None:
    result = _run(raters=_raters(_PUBLISHED), level=0.9)
    coefficient = _estimate(result)
    squares = _squares(result)
    subjects, raters = _PUBLISHED.shape
    msr = squares["Subjects (between)"][2]
    msc = squares["Raters (between)"][2]
    mse = squares["Residual"][2]
    upper_quantile = float(scipy_stats.f.ppf(0.95, subjects - 1, (subjects - 1) * (raters - 1)))
    lower_quantile = float(scipy_stats.f.ppf(0.05, subjects - 1, (subjects - 1) * (raters - 1)))
    correction = (raters - 1) * mse + (raters / subjects) * (msc - mse)
    expected_lower = (msr - upper_quantile * mse) / (msr + upper_quantile * correction)
    expected_upper = (msr - lower_quantile * mse) / (msr + lower_quantile * correction)

    assert coefficient.lower is not None and coefficient.upper is not None
    assert coefficient.lower == pytest.approx(expected_lower, rel=STAT_RTOL)
    assert coefficient.upper == pytest.approx(expected_upper, rel=STAT_RTOL)
    assert coefficient.lower < coefficient.value < coefficient.upper


def test_a_hand_computed_mean_squares_case() -> None:
    between_subjects, between_raters, residual = _hand_squares(_HAND)
    assert (between_subjects, between_raters, residual) == pytest.approx((45.0, 8.0, 1.0))

    result = _run(raters=_raters(_HAND))
    squares = _squares(result)

    assert squares["Subjects (between)"] == pytest.approx((45.0, 3, 15.0))
    assert squares["Raters (between)"] == pytest.approx((8.0, 1, 8.0))
    assert squares["Residual"] == pytest.approx((1.0, 3, 1.0 / 3.0))

    subjects, raters = _HAND.shape
    expected = (15.0 - 1.0 / 3.0) / (
        15.0 + (raters - 1) * (1.0 / 3.0) + (raters / subjects) * (8.0 - 1.0 / 3.0)
    )
    assert _estimate(result).value == pytest.approx(expected, rel=STAT_RTOL)
    assert _estimate(result).value == pytest.approx(0.7652173913043478, rel=STAT_RTOL)
    assert result.tests[0].statistic == pytest.approx(45.0, rel=STAT_RTOL)


# --------------------------------------------------------------------------- the blocks


def test_the_mean_squares_table_reports_the_three_sources() -> None:
    result = _run(raters=_raters(_PUBLISHED))
    table = next(found for found in result.tables if found.title == "Mean squares")

    assert [column.label for column in table.columns] == [
        "Source",
        "Sum of squares",
        "df",
        "Mean square",
    ]
    assert [row[0] for row in table.rows] == [
        "Subjects (between)",
        "Raters (between)",
        "Residual",
    ]
    assert table.note is not None and "two-way" in table.note


def test_a_row_missing_in_one_rater_is_left_out_and_listed() -> None:
    columns = (
        _column("r1", [1.0, 2.0, float("nan"), 4.0, 5.0]),
        _column("r2", [2.0, 4.0, 5.0, 8.0, 10.0]),
        _column("r3", [3.0, 5.0, 9.0, 11.0, 14.0]),
    )

    result = _run(raters=columns)

    assert result.counts == Counts(n_offered=5, n_used=4, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=2, reason="missing in r1"),)


def test_a_non_numeric_cell_is_left_out_and_listed_as_missing() -> None:
    """A non-numeric cell arrives as NaN in its column, and the row is left out and listed."""
    columns = (
        _column("r1", [2.0, 4.0, 6.0, 8.0]),
        _column("r2", [4.0, 5.0, 9.0, float("nan")]),
        _column("r3", [1.0, 3.0, 7.0, 10.0]),
    )

    result = _run(raters=columns)

    assert result.counts == Counts(n_offered=4, n_used=3, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=3, reason="missing in r2"),)


def test_the_result_is_the_contract() -> None:
    result = _run(raters=_raters(_PUBLISHED))

    assert type(result) is ToolResult
    assert result.tool == "icc"
    assert result.title == "Intraclass correlation (ICC)"
    assert result.level == 0.95
    assert result.counts == Counts(n_offered=6, n_used=6, n_excluded=0)
    assert [estimate.label for estimate in result.estimates] == [ICC_LABEL]
    assert len(result.tests) == 1
    assert [table.title for table in result.tables] == ["Mean squares"]
    assert result.assumptions == () and result.plots == ()


def test_two_runs_give_the_same_json() -> None:
    raters = _raters(_PUBLISHED)

    first = _run(raters=raters).model_dump_json()
    second = _run(raters=raters).model_dump_json()

    assert first == second


def test_the_result_survives_a_json_round_trip_without_a_nan() -> None:
    result = _run(raters=_raters(_PUBLISHED))
    payload = result.model_dump_json()

    assert ToolResult.model_validate_json(payload) == result
    assert "NaN" not in payload


def test_the_words_state_the_measure_and_claim_no_proof() -> None:
    result = _run(raters=_raters(_PUBLISHED))

    texts = [result.title, result.interpretation, result.methods_fragment, *result.warnings]
    for check in result.assumptions:
        texts += [check.title, check.evidence, check.explanation, check.next_step or ""]
    for text in texts:
        assert not claims_proof(text), text

    assert "two-way random-effects" in result.interpretation
    assert "does not establish that any one rater is correct" in result.interpretation
    for phrase in ("two-way random-effects", "absolute agreement", "Shrout and Fleiss"):
        assert phrase in result.methods_fragment, phrase


# --------------------------------------------------------------------------- the refusals


def test_one_rater_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        _run(raters=(_column("r1", [1.0, 2.0, 3.0, 4.0]),))
    assert refused.value.code == "INVALID_OPTION"
    assert "between 2 and 20" in refused.value.message


def test_twenty_one_raters_are_refused_and_twenty_are_taken() -> None:
    rng = np.random.default_rng(1)
    many = tuple(_column(f"rater{index}", rng.normal(size=5)) for index in range(20))
    assert _run(raters=many).counts.n_used == 5

    too_many = (*many, _column("rater20", rng.normal(size=5)))
    with pytest.raises(ToolError) as refused:
        _run(raters=too_many)
    assert refused.value.code == "INVALID_OPTION"


def test_two_subjects_are_too_few() -> None:
    columns = (
        _column("r1", [1.0, 2.0]),
        _column("r2", [2.0, 4.0]),
        _column("r3", [3.0, 6.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(raters=columns)
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "at least 3" in refused.value.message


def test_a_constant_rater_is_refused() -> None:
    columns = (
        _column("r1", [1.0, 2.0, 3.0, 4.0]),
        _column("r2", [2.0, 4.0, 5.0, 7.0]),
        _column("constant", [7.0, 7.0, 7.0, 7.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(raters=columns)
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "constant" in refused.value.message


def test_exact_agreement_with_no_residual_is_refused() -> None:
    columns = (
        _column("r1", [1.0, 2.0, 3.0, 4.0]),
        _column("r2", [1.0, 2.0, 3.0, 4.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(raters=columns)
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "residual mean square is zero" in refused.value.message


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1])
def test_a_confidence_level_outside_zero_and_one_is_refused(level: float) -> None:
    columns = (
        _column("r1", [1.0, 2.0, 3.0]),
        _column("r2", [2.0, 4.0, 5.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(raters=columns, level=level)
    assert refused.value.code == "INVALID_OPTION"


def test_a_request_of_another_tool_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        run_icc(object())  # type: ignore[arg-type]
    assert refused.value.code == "INVALID_OPTION"


def test_an_unknown_option_is_refused_by_the_model() -> None:
    with pytest.raises(ValidationError):
        IccRequest(raters=(_column("r1", [1.0, 2.0, 3.0]),), alternative="greater")  # type: ignore[call-arg]


# --------------------------------------------------------------------------- registration


def test_the_registry_lists_and_runs_the_tool() -> None:
    assert "curvestudio.tools.stats.icc" in TOOL_MODULES
    assert "icc" in TOOLS
    spec = TOOLS["icc"]
    assert spec.family == "measurement"
    assert spec.title == "Intraclass correlation (ICC)"
    assert spec.summary == (
        "Measures agreement among two or more raters on the same subjects with ICC(2,1)."
    )

    info = TOOLS.info("icc")
    assert info.needs_data
    assert [field.name for field in info.fields] == ["raters", "level"]
    assert [field.kind for field in info.fields] == ["columns", "option"]
    assert [field.label for field in info.fields] == ["Raters", "Level"]
    assert all(field.description for field in info.fields)
    assert info.fields[-1].option_schema is not None
    assert "icc" in {entry.name for entry in catalogue() if entry.family == "measurement"}

    columns = dict(zip(("a", "b", "c"), _raters(_PUBLISHED[:, :3]), strict=True))

    def group(name: str) -> object:
        raise AssertionError("icc takes no group column")

    request = build_request(
        "icc",
        {"raters": ["a", "b", "c"], "level": 0.9},
        column=columns.__getitem__,
        group=group,  # type: ignore[arg-type]
    )
    result = run_tool("icc", request)

    assert result.tool == "icc"
    assert result.level == 0.9
    assert np.isfinite(result.estimates[0].value)
