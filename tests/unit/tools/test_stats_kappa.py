"""Cohen's kappa: the agreement table, the kappa, its Fleiss-Cohen-Everitt standard error.

Two examples pin the numbers:

- A hand-computed 2 x 2 table. Twenty rows agree on "yes", five give "yes" to rater A and
  "no" to rater B, ten the other way round, and fifteen agree on "no": 50 rows in all. The
  observed agreement is 35/50 = 0.70, the expected agreement is (25/50)(30/50) +
  (25/50)(20/50) = 0.50, and kappa is (0.70 - 0.50) / (1 - 0.50) = 0.40.
- The SAS PROC FREQ output reproduced in statsmodels' own test suite,
  ``statsmodels/stats/tests/test_inter_rater.py``: the table
  ``[[0, 4, 1], [0, 8, 0], [0, 1, 5]]`` gives kappa 0.4842, asymptotic standard error 0.1380,
  95 % limits 0.2137 and 0.7547, and under the null of chance agreement a standard error of
  0.1484, z = 3.2626 and a two-sided p of 0.0011.

The standard error and the interval are checked against the Fleiss, Cohen and Everitt (1969)
formula, written out independently in this file, and against the statsmodels implementation of
it. The conventional bands are Landis and Koch's (1977); the tool states them as a convention.
"""

import math

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import stats as scipy_stats
from statsmodels.stats.inter_rater import cohens_kappa

from curvestudio.data import GroupColumn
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
from curvestudio.tools.stats.kappa import KappaRequest, run_kappa
from curvestudio.tools.stats.registry import TOOL_MODULES

STAT_RTOL = 1e-9
"""The tolerance on a number this file computes by the same formula on the same data."""
P_ATOL = 1e-9
"""The tolerance on a p-value the reference implementation also computes."""


def _group(name: str, labels: object, rows: object | None = None) -> GroupColumn:
    values = [str(label) for label in labels]  # type: ignore[union-attr]
    positions = list(range(len(values))) if rows is None else list(rows)  # type: ignore[call-overload]
    return GroupColumn(
        name=name,
        labels=np.asarray(values, dtype=object),
        rows=np.asarray(positions, dtype=np.intp),
    )


def _classify(
    grid: np.ndarray,
    row_levels: object,
    column_levels: object,
    *,
    row_name: str = "rater_a",
    column_name: str = "rater_b",
) -> tuple[GroupColumn, GroupColumn]:
    """Two label columns whose counts are ``grid``, in row-major order."""
    rows: list[str] = []
    columns: list[str] = []
    for index, row in enumerate(row_levels):  # type: ignore[arg-type]
        for other, column in enumerate(column_levels):  # type: ignore[arg-type]
            count = int(grid[index][other])
            rows.extend([str(row)] * count)
            columns.extend([str(column)] * count)
    return _group(row_name, rows), _group(column_name, columns)


def _kappa(
    grid: np.ndarray,
    row_levels: object | None = None,
    column_levels: object | None = None,
    *,
    level: float = 0.95,
) -> ToolResult:
    rows = (
        list(row_levels)
        if row_levels is not None
        else [f"r{index}" for index in range(grid.shape[0])]
    )
    # The two raters classify the same levels, so an unpublished table uses the same labels.
    columns = list(column_levels) if column_levels is not None else rows
    rater_a, rater_b = _classify(grid, rows, columns)
    return run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b, level=level))


def _estimate(result: ToolResult, prefix: str) -> Estimate:
    for found in result.estimates:
        if found.label.startswith(prefix):
            return found
    raise AssertionError(f"no estimate labelled {prefix!r}: {[e.label for e in result.estimates]}")


def _table(result: ToolResult, title: str):
    return next(found for found in result.tables if found.title == title)


def _row(table, key: str, value: object) -> dict[str, object]:
    keys = [column.key for column in table.columns]
    for row in table.rows:
        cells = dict(zip(keys, row, strict=True))
        if cells[key] == value:
            return cells
    raise AssertionError(f"no row with {key} = {value!r}: {table.rows}")


def _fce_reference(
    grid: np.ndarray, level: float
) -> tuple[float, float, float, float, float, float]:
    """Kappa, its Fleiss-Cohen-Everitt standard error, the interval, and the null z test.

    Written out from the formula: the variance is the sum over cells of the cell's share times
    ``(delta_ij - (p_.i + p_j.)(1 - kappa))^2``, less ``(kappa - p_e (1 - kappa))^2``, divided by
    ``n (1 - p_e)^2``. The null standard error uses the variance under chance agreement.
    """
    counts = np.asarray(grid, dtype=float)
    total = float(counts.sum())
    shares = counts / total
    row = shares.sum(axis=1)
    column = shares.sum(axis=0)
    observed = float(np.trace(counts)) / total
    expected = float((row * column).sum())
    kappa = (observed - expected) / (1.0 - expected)
    identity = np.eye(counts.shape[0])
    term = identity - (column[:, None] + row[None, :]) * (1.0 - kappa)
    variance = float((shares * term * term).sum()) - float((shares * term).sum()) ** 2
    se = math.sqrt(variance / (total * (1.0 - expected) ** 2))
    quantile = float(scipy_stats.norm.ppf(1.0 - (1.0 - level) / 2.0))
    null_variance = (
        expected + expected * expected - float((row * column * (row + column)).sum())
    ) / ((1.0 - expected) ** 2 * total)
    z = kappa / math.sqrt(null_variance)
    p_value = float(2.0 * scipy_stats.norm.sf(abs(z)))
    return kappa, se, kappa - quantile * se, kappa + quantile * se, z, p_value


# --------------------------------------------------------------------------- the references


def test_the_hand_computed_two_by_two_gives_the_familiar_kappa() -> None:
    result = _kappa(np.array([[20, 5], [10, 15]]), ("yes", "no"), ("yes", "no"))

    observed = _estimate(result, "Observed agreement")
    expected = _estimate(result, "Expected agreement")
    kappa = _estimate(result, "Cohen's kappa")

    assert observed.value == pytest.approx(0.70, rel=STAT_RTOL)
    assert expected.value == pytest.approx(0.50, rel=STAT_RTOL)
    assert kappa.value == pytest.approx(0.40, rel=STAT_RTOL)
    assert result.tests[0].effect == kappa
    assert "fair agreement" in result.interpretation


def test_the_sas_example_reproduces_the_published_kappa_and_standard_error() -> None:
    """The table and the printed values are the SAS example in statsmodels' test suite.

    statsmodels ``stats/tests/test_inter_rater.py`` reproduces the SAS PROC FREQ printout:
    kappa 0.4842, ASE 0.1380, 95 % limits 0.2137 and 0.7547, null ASE 0.1484, z 3.2626, and a
    two-sided p of 0.0011.
    """
    grid = np.array([[0, 4, 1], [0, 8, 0], [0, 1, 5]])

    result = _kappa(grid, ("0", "1", "2"), ("0", "1", "2"))
    kappa = _estimate(result, "Cohen's kappa")
    test = result.tests[0]
    reference = cohens_kappa(np.asarray(grid, dtype=float))

    assert kappa.value == pytest.approx(0.4842, abs=5e-5)
    assert kappa.value == pytest.approx(float(reference.kappa), rel=STAT_RTOL)
    assert kappa.se == pytest.approx(float(reference.std_kappa), rel=STAT_RTOL)
    assert kappa.se == pytest.approx(0.1380, abs=5e-5)
    assert kappa.lower == pytest.approx(0.2137, abs=5e-5)
    assert kappa.upper == pytest.approx(0.7547, abs=5e-5)
    assert test.statistic == pytest.approx(3.2626, abs=5e-4)
    assert test.p_value == pytest.approx(0.0011, abs=5e-5)
    assert test.p_value == pytest.approx(float(reference.pvalue_two_sided), abs=P_ATOL)


def test_the_standard_error_interval_and_z_test_match_the_formula_written_out() -> None:
    grid = np.array([[0, 4, 1], [0, 8, 0], [0, 1, 5]])

    result = _kappa(grid, ("0", "1", "2"), ("0", "1", "2"), level=0.90)
    kappa = _estimate(result, "Cohen's kappa")
    test = result.tests[0]
    value, se, lower, upper, z, p_value = _fce_reference(grid, 0.90)

    assert kappa.value == pytest.approx(value, rel=STAT_RTOL)
    assert kappa.se == pytest.approx(se, rel=STAT_RTOL)
    assert kappa.lower == pytest.approx(lower, rel=STAT_RTOL)
    assert kappa.upper == pytest.approx(upper, rel=STAT_RTOL)
    assert test.statistic == pytest.approx(z, rel=STAT_RTOL)
    assert test.p_value == pytest.approx(p_value, abs=P_ATOL)


def test_the_interval_widens_with_the_confidence_level() -> None:
    grid = np.array([[20, 5], [10, 15]])

    at_ninety = _estimate(_kappa(grid, level=0.90), "Cohen's kappa")
    at_ninety_nine = _estimate(_kappa(grid, level=0.99), "Cohen's kappa")

    assert at_ninety.lower is not None and at_ninety.upper is not None
    assert at_ninety_nine.lower is not None and at_ninety_nine.upper is not None
    assert at_ninety_nine.upper - at_ninety_nine.lower > at_ninety.upper - at_ninety.lower


def test_perfect_agreement_gives_a_kappa_of_one_and_a_warning() -> None:
    result = _kappa(np.array([[10, 0], [0, 20]]), ("yes", "no"), ("yes", "no"))
    kappa = _estimate(result, "Cohen's kappa")

    assert kappa.value == pytest.approx(1.0, rel=STAT_RTOL)
    assert "almost perfect agreement" in result.interpretation
    assert any("agree on every row" in warning for warning in result.warnings)


def test_the_wald_interval_is_clipped_to_the_kappa_range() -> None:
    result = _kappa(np.array([[3, 1], [1, 3]]), ("yes", "no"), ("yes", "no"))
    kappa = _estimate(result, "Cohen's kappa")

    assert kappa.value == pytest.approx(0.5, rel=STAT_RTOL)
    assert kappa.lower == pytest.approx(-0.1001139595, abs=1e-6)
    assert kappa.upper == 1.0


def test_a_negative_interval_below_minus_one_is_clipped() -> None:
    result = _kappa(np.array([[0, 3], [7, 0]]), ("a", "b"), ("a", "b"))
    kappa = _estimate(result, "Cohen's kappa")

    assert kappa.value == pytest.approx(-0.724137931, rel=STAT_RTOL)
    assert kappa.lower == -1.0
    assert kappa.upper == pytest.approx(-0.0486902138, abs=1e-6)


def test_perfect_agreement_reports_no_interval_with_a_reason() -> None:
    result = _kappa(np.array([[10, 0], [0, 20]]), ("yes", "no"), ("yes", "no"))
    kappa = _estimate(result, "Cohen's kappa")

    assert kappa.se == 0.0
    assert kappa.lower is None
    assert kappa.upper is None
    assert "standard error is zero" in result.interpretation
    assert any("standard error is zero" in warning for warning in result.warnings)


def test_less_than_chance_agreement_reads_as_the_lowest_band() -> None:
    result = _kappa(np.array([[0, 10], [10, 0]]), ("a", "b"), ("a", "b"))
    kappa = _estimate(result, "Cohen's kappa")

    assert kappa.value == pytest.approx(-1.0, rel=STAT_RTOL)
    assert "less than chance agreement" in result.interpretation


def test_the_bands_are_stated_as_a_convention_and_cite_landis_and_koch() -> None:
    result = _kappa(np.array([[20, 5], [10, 15]]))

    assert "Landis and Koch (1977)" in result.interpretation
    assert "a convention, not a law" in result.interpretation


# --------------------------------------------------------------------------- the tables


def test_the_agreement_table_has_counts_and_row_percentages() -> None:
    result = _kappa(np.array([[0, 4, 1], [0, 8, 0], [0, 1, 5]]), ("0", "1", "2"), ("0", "1", "2"))

    assert [found.title for found in result.tables] == ["Agreement", "Row percentages"]
    counts = _table(result, "Agreement")
    assert [column.label for column in counts.columns] == ["Rater A", "0", "1", "2", "Total"]
    assert counts.rows[0] == ("0", 0, 4, 1, 5)
    assert counts.rows[3] == ("Total", 0, 13, 6, 19)

    percentages = _table(result, "Row percentages")
    first = _row(percentages, "rater_a", "0")
    assert first["c0"] == pytest.approx(0.0)
    assert first["c1"] == pytest.approx(80.0)
    assert first["c2"] == pytest.approx(20.0)
    assert first["total"] == pytest.approx(100.0)
    total = _row(percentages, "rater_a", "Total")
    assert total["c1"] == pytest.approx(100.0 * 13 / 19)
    assert total["c2"] == pytest.approx(100.0 * 6 / 19)
    assert total["total"] == pytest.approx(100.0)


def test_a_level_only_the_second_rater_gave_has_no_row_percentages() -> None:
    rater_a = _group("rater_a", ["a", "b", "a", "b"])
    rater_b = _group("rater_b", ["a", "b", "c", "c"])

    result = run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))
    percentages = _table(result, "Row percentages")

    assert _row(percentages, "rater_a", "c") == {
        "rater_a": "c",
        "c0": None,
        "c1": None,
        "c2": None,
        "total": None,
    }


# --------------------------------------------------------------------------- the refusals


def test_no_row_with_a_label_from_both_raters_is_refused() -> None:
    rater_a = _group("rater_a", ["a", "b"], rows=(0, 1))
    rater_b = _group("rater_b", ["x", "y"], rows=(2, 3))

    with pytest.raises(ToolError) as refused:
        run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))
    assert refused.value.code == "NO_DATA"
    assert "share no row" in refused.value.message


def test_fewer_than_two_shared_labels_is_refused() -> None:
    rater_a = _group("rater_a", ["x", "y", "x", "y"])
    rater_b = _group("rater_b", ["x", "z", "x", "z"])

    with pytest.raises(ToolError) as refused:
        run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))
    assert refused.value.code == "SINGLE_GROUP"
    assert "share 1 label" in refused.value.message


def test_a_constant_rater_is_refused() -> None:
    rater_a = _group("rater_a", ["x", "x", "x"])
    rater_b = _group("rater_b", ["x", "y", "x"])

    with pytest.raises(ToolError) as refused:
        run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "rater_a" in refused.value.message
    assert "one label to every row" in refused.value.message


def test_identical_labels_in_a_degenerate_table_are_refused() -> None:
    rater_a = _group("rater_a", ["x", "x", "x"])
    rater_b = _group("rater_b", ["x", "x", "x"])

    with pytest.raises(ToolError) as refused:
        run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "expected agreement is 1" in refused.value.message


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1])
def test_a_confidence_level_outside_zero_and_one_is_refused(level: float) -> None:
    rater_a = _group("rater_a", ["x", "y"])
    rater_b = _group("rater_b", ["x", "y"])

    with pytest.raises(ToolError) as refused:
        run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b, level=level))
    assert refused.value.code == "INVALID_OPTION"


def test_a_request_of_another_tool_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        run_kappa(object())  # type: ignore[arg-type]
    assert refused.value.code == "INVALID_OPTION"


def test_an_unknown_option_is_refused_by_the_model() -> None:
    rater_a = _group("rater_a", ["x", "y"])
    rater_b = _group("rater_b", ["x", "y"])

    with pytest.raises(ValidationError):
        KappaRequest(rater_a=rater_a, rater_b=rater_b, alternative="greater")  # type: ignore[call-arg]


# --------------------------------------------------------------------------- the counts


def test_a_row_missing_one_label_is_left_out_and_listed() -> None:
    rater_a = _group("rater_a", ["x", "y", "z"], rows=(0, 1, 2))
    rater_b = _group("rater_b", ["x", "y"], rows=(0, 1))

    result = run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))

    assert result.counts == Counts(n_offered=3, n_used=2, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=2, reason="no group label in rater_b"),)
    assert result.excluded_unlisted == 0
    assert "1 row was left out" in result.interpretation


def test_more_than_two_hundred_excluded_rows_are_counted_not_listed() -> None:
    labels = ["x" if index % 2 == 0 else "y" for index in range(208)]
    rater_a = _group("rater_a", labels, rows=range(208))
    rater_b = _group("rater_b", ["x", "y"], rows=(0, 1))

    result = run_kappa(KappaRequest(rater_a=rater_a, rater_b=rater_b))

    assert result.counts == Counts(n_offered=208, n_used=2, n_excluded=206)
    assert len(result.excluded) == 200
    assert result.excluded_unlisted == 6


def test_the_assumption_names_both_raters_on_every_row() -> None:
    result = _kappa(np.array([[20, 5], [10, 15]]))

    assert [check.id for check in result.assumptions] == ["both_raters"]
    assert result.assumptions[0].verdict is not None
    assert "carry a label from both" in result.assumptions[0].evidence


def test_few_rows_and_a_near_one_expected_agreement_are_warned_about() -> None:
    few = _kappa(np.array([[3, 0], [0, 2]]))
    concentrated = run_kappa(
        KappaRequest(
            rater_a=_group("rater_a", ["a"] * 95 + ["b"] * 5),
            rater_b=_group("rater_b", ["a"] * 95 + ["b"] * 5),
        )
    )

    assert any("fewer than 10" in warning for warning in few.warnings)
    assert any(
        "expected agreement is" in warning and "close to 1" in warning
        for warning in concentrated.warnings
    )


# --------------------------------------------------------------------------- the contract


def test_the_result_is_the_contract_with_two_tables_and_one_test() -> None:
    result = _kappa(np.array([[20, 5], [10, 15]]), ("yes", "no"), ("yes", "no"))

    assert type(result) is ToolResult
    assert result.tool == "kappa"
    assert result.title == "Cohen's kappa for rater_a and rater_b"
    assert result.level == 0.95
    assert [estimate.label for estimate in result.estimates] == [
        "Observed agreement (p_o)",
        "Expected agreement (p_e)",
        "Cohen's kappa",
    ]
    assert len(result.tests) == 1
    assert result.tests[0].name == "z test of Cohen's kappa"
    assert result.tests[0].null_hypothesis == "the two raters agree no more than chance"
    assert [found.title for found in result.tables] == ["Agreement", "Row percentages"]
    assert result.plots == ()


def test_the_methods_fragment_states_the_asymptotic_standard_error() -> None:
    result = _kappa(np.array([[20, 5], [10, 15]]))

    assert "Fleiss-Cohen-Everitt" in result.methods_fragment
    assert "delta method" in result.methods_fragment
    assert "Wald" in result.methods_fragment


def test_the_result_survives_a_json_round_trip() -> None:
    result = _kappa(np.array([[0, 4, 1], [0, 8, 0], [0, 1, 5]]), ("0", "1", "2"), ("0", "1", "2"))

    back = ToolResult.model_validate_json(result.model_dump_json())

    assert back == result
    assert [type(table) for table in back.tables] == [type(table) for table in result.tables]


def test_the_words_state_evidence_and_claim_no_proof() -> None:
    results = (
        _kappa(np.array([[20, 5], [10, 15]])),
        _kappa(np.array([[0, 10], [10, 0]])),
        _kappa(np.array([[10, 0], [0, 20]])),
    )

    for result in results:
        texts = [result.interpretation, result.methods_fragment, *result.warnings]
        for check in result.assumptions:
            texts.extend([check.title, check.evidence, check.explanation, check.next_step or ""])
        for text in texts:
            assert not claims_proof(text), text


# --------------------------------------------------------------------------- the registry


def test_the_registry_lists_and_runs_the_tool() -> None:
    rater_a = _group("rater_a", ["x", "y"])
    rater_b = _group("rater_b", ["x", "y"])
    groups = {"rater_a": rater_a, "rater_b": rater_b}

    def column(name: str) -> object:
        raise AssertionError(f"{name} is not a numeric column")

    request = build_request(
        "kappa",
        {"rater_a": "rater_a", "rater_b": "rater_b"},
        column=column,  # type: ignore[arg-type]
        group=groups.__getitem__,
    )
    result = run_tool("kappa", request)
    assert result.tool == "kappa"

    found = next(info for info in catalogue() if info.name == "kappa")
    assert found.family == "measurement"
    assert found.title == "Cohen's kappa"
    assert (
        found.summary
        == "Measures how far two raters' agreement exceeds chance, with Cohen's kappa."
    )
    assert [field.name for field in found.fields] == ["rater_a", "rater_b", "level"]
    assert [field.kind for field in found.fields] == ["group", "group", "option"]
    assert [field.label for field in found.fields[:2]] == ["Rater A", "Rater B"]
    assert all(field.description for field in found.fields)

    assert "curvestudio.tools.stats.kappa" in TOOL_MODULES
