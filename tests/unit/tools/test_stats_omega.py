"""The omega tool: McDonald's omega total from a one-factor principal-axis solution.

The two-item case is derived here. For two standardised items with correlation ``r`` the
principal-axis fixed point has both loadings ``sqrt(r)`` and both uniquenesses ``1 - r``, so
omega is ``4r / (4r + 2(1 - r)) = 2r / (1 + r)``, the two-item reliability formula; the test
solves for that closed form. A set with known loadings is built exactly: an orthonormal basis
of the centred scores gives a one-factor correlation matrix ``lambda lambda'`` with ones on
the diagonal, so the extraction must recover the loadings and omega follows from them.

The refusals, the recorded warnings and the JSON round trip are checked as well. The one
factor is signed so its largest absolute loading is positive, as the factor tool does.
"""

import math

import numpy as np
import pytest
from pydantic import ValidationError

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
from curvestudio.tools.stats.omega import OmegaRequest, run_omega
from curvestudio.tools.stats.registry import TOOL_MODULES, TOOLS

STAT_RTOL = 1e-5
"""The tolerance on the two-item closed form, limited by the iteration's 1e-6 stop."""


def _column(name: str, values: object) -> Column:
    """A column over positions 0..n-1, as the data layer builds it."""
    array = np.asarray(values, dtype=np.float64)
    return Column(name=name, values=array, rows=np.arange(array.size, dtype=np.intp))


def _columns(data: np.ndarray) -> tuple[Column, ...]:
    return tuple(_column(f"item{index + 1}", data[:, index]) for index in range(data.shape[1]))


def _run(**options: object) -> ToolResult:
    return run_omega(OmegaRequest(**options))  # type: ignore[arg-type]


def _estimate(result: ToolResult, label: str) -> Estimate:
    return next(found for found in result.estimates if found.label == label)


def _rows(result: ToolResult) -> list[tuple[object, ...]]:
    return list(next(table for table in result.tables if table.title == "Factor loadings").rows)


def _one_factor_data(loadings: tuple[float, ...], seed: int = 0) -> np.ndarray:
    """Rows whose sample correlation matrix is exactly ``lambda lambda'`` with ones on the
    diagonal.

    The centred scores span ``n - 1`` dimensions. One orthonormal direction carries the
    common factor and one carries each item's unique part, so ``k`` items need ``k + 2``
    rows. Each item is scaled so its sample variance is one, and the off-diagonal sample
    correlations are ``lambda_i lambda_j`` exactly.
    """
    lam = np.asarray(loadings, dtype=np.float64)
    items = lam.size
    rows = items + 2
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(rows, rows - 1))
    raw -= np.mean(raw, axis=0)
    basis, _ = np.linalg.qr(raw)
    common = math.sqrt(rows - 1) * basis[:, 0]
    return np.column_stack(
        [
            lam[index] * common
            + math.sqrt((rows - 1) * (1.0 - lam[index] ** 2)) * basis[:, index + 1]
            for index in range(items)
        ]
    )


# --------------------------------------------------------------------------- the two-item case


def test_two_items_reproduce_the_two_item_correlation_formula() -> None:
    """With two standardised items of correlation r, omega is 2r / (1 + r)."""
    rng = np.random.default_rng(6)
    first = rng.normal(size=30)
    second = 0.5 * first + rng.normal(size=30)
    standardised = [(values - values.mean()) / values.std(ddof=1) for values in (first, second)]
    r = float(np.corrcoef(standardised[0], standardised[1])[0, 1])
    columns = (_column("a", standardised[0]), _column("b", standardised[1]))

    result = _run(items=columns)

    loadings = [row[1] for row in _rows(result)]
    assert loadings == pytest.approx([math.sqrt(r), math.sqrt(r)], rel=STAT_RTOL)
    assert _estimate(result, "McDonald's omega").value == pytest.approx(
        2.0 * r / (1.0 + r), rel=STAT_RTOL
    )


# --------------------------------------------------------------------------- known loadings


def test_known_loadings_are_recovered_from_an_exact_one_factor_matrix() -> None:
    lam = (0.8, 0.7, 0.6)
    data = _one_factor_data(lam)
    expected_correlation = np.outer(lam, lam)
    np.fill_diagonal(expected_correlation, 1.0)
    assert np.allclose(np.corrcoef(data, rowvar=False), expected_correlation)

    result = _run(items=_columns(data))

    assert [row[1] for row in _rows(result)] == pytest.approx(list(lam), abs=STAT_RTOL)
    common = sum(lam) ** 2
    expected = common / (common + sum(1.0 - value**2 for value in lam))
    assert _estimate(result, "McDonald's omega").value == pytest.approx(expected, abs=STAT_RTOL)


def test_the_loadings_table_reports_every_item() -> None:
    data = _one_factor_data((0.8, 0.7, 0.6))
    columns = _columns(data)

    result = _run(items=columns)
    table = next(found for found in result.tables if found.title == "Factor loadings")

    assert [column.label for column in table.columns] == [
        "Item",
        "Loading",
        "Communality",
        "Uniqueness",
    ]
    assert [row[0] for row in table.rows] == ["item1", "item2", "item3"]
    for row in table.rows:
        loading, communality, uniqueness = row[1], row[2], row[3]
        assert isinstance(loading, float)
        assert communality == pytest.approx(loading**2, rel=STAT_RTOL)
        assert uniqueness == pytest.approx(1.0 - loading**2, rel=STAT_RTOL)
    assert table.note is not None and "communality" in table.note


# --------------------------------------------------------------------------- the warnings


def test_a_negative_loading_is_warned_about() -> None:
    rng = np.random.default_rng(11)
    first = rng.normal(size=25)
    second = -0.7 * first + rng.normal(scale=0.7, size=25)

    result = _run(items=(_column("a", first), _column("b", second)))

    assert any("loads negatively" in warning for warning in result.warnings)
    assert any("item b" in warning for warning in result.warnings)
    assert _estimate(result, "McDonald's omega").value == pytest.approx(0.0, abs=1e-9)


def test_a_heywood_case_is_warned_about() -> None:
    """A correlation matrix whose one-factor principal-axis communality passes one."""
    correlation = np.array(
        [
            [1.0, -0.0215, 0.5092, -0.1961],
            [-0.0215, 1.0, 0.7240, -0.9722],
            [0.5092, 0.7240, 1.0, -0.7851],
            [-0.1961, -0.9722, -0.7851, 1.0],
        ]
    )
    rng = np.random.default_rng(17)
    raw = rng.normal(size=(40, correlation.shape[0]))
    raw -= np.mean(raw, axis=0)
    orthonormal, _ = np.linalg.qr(raw)
    data = math.sqrt(39.0) * orthonormal @ np.linalg.cholesky(correlation).T

    result = _run(items=_columns(data))

    assert any("Heywood" in warning for warning in result.warnings)
    assert any(float(row[2]) >= 1.0 for row in _rows(result))  # type: ignore[arg-type]


# --------------------------------------------------------------------------- the blocks


def test_a_row_missing_in_one_item_is_left_out_and_listed() -> None:
    columns = (
        _column("a", [1.0, 2.0, 3.0, float("nan"), 5.0]),
        _column("b", [2.0, 2.0, 4.0, 4.0, 6.0]),
        _column("c", [3.0, 1.0, 5.0, 2.0, 8.0]),
    )

    result = _run(items=columns)

    assert result.counts == Counts(n_offered=5, n_used=4, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=3, reason="missing in a"),)


def test_the_result_is_the_contract() -> None:
    result = _run(items=_columns(_one_factor_data((0.8, 0.7, 0.6, 0.5))))

    assert type(result) is ToolResult
    assert result.tool == "omega"
    assert result.title == "McDonald's omega"
    assert result.level is None
    assert result.counts == Counts(n_offered=6, n_used=6, n_excluded=0)
    assert [estimate.label for estimate in result.estimates] == ["McDonald's omega"]
    assert [table.title for table in result.tables] == ["Factor loadings"]
    assert result.tests == () and result.assumptions == () and result.plots == ()
    assert 0.0 <= result.estimates[0].value <= 1.0


def test_two_runs_give_the_same_json() -> None:
    columns = _columns(_one_factor_data((0.8, 0.7, 0.6), seed=3))

    first = _run(items=columns).model_dump_json()
    second = _run(items=columns).model_dump_json()

    assert first == second


def test_the_result_survives_a_json_round_trip_without_a_nan() -> None:
    result = _run(items=_columns(_one_factor_data((0.8, 0.7, 0.6), seed=4)))
    payload = result.model_dump_json()

    assert ToolResult.model_validate_json(payload) == result
    assert "NaN" not in payload


def test_the_words_state_the_measure_and_claim_no_proof() -> None:
    result = _run(items=_columns(_one_factor_data((0.8, 0.7, 0.6), seed=5)))

    texts = [result.title, result.interpretation, result.methods_fragment, *result.warnings]
    for text in texts:
        assert not claims_proof(text), text

    assert (
        "the proportion of the total score's variance that is common to the items"
        in result.interpretation
    )
    assert "does not establish that the items measure one construct" in result.interpretation
    for phrase in ("principal-axis", "lambda", "uniquenesses"):
        assert phrase in result.methods_fragment, phrase


# --------------------------------------------------------------------------- the refusals


def test_two_rows_are_too_few() -> None:
    columns = (
        _column("a", [1.0, 2.0]),
        _column("b", [2.0, 4.0]),
        _column("c", [3.0, 6.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(items=columns)
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "at least 3" in refused.value.message


def test_one_item_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        _run(items=(_column("a", [1.0, 2.0, 3.0]),))
    assert refused.value.code == "INVALID_OPTION"
    assert "between 2 and 50" in refused.value.message


def test_fifty_one_items_are_refused_and_fifty_are_taken() -> None:
    rng = np.random.default_rng(14)
    many = tuple(_column(f"item{index}", rng.normal(size=60)) for index in range(50))
    assert _run(items=many).counts.n_used == 60

    too_many = (*many, _column("item50", rng.normal(size=60)))
    with pytest.raises(ToolError) as refused:
        _run(items=too_many)
    assert refused.value.code == "INVALID_OPTION"


def test_a_constant_item_is_refused() -> None:
    columns = (
        _column("a", [1.0, 2.0, 3.0, 4.0]),
        _column("b", [2.0, 4.0, 3.0, 5.0]),
        _column("constant", [7.0, 7.0, 7.0, 7.0]),
    )

    with pytest.raises(ToolError) as refused:
        _run(items=columns)
    assert refused.value.code == "CONSTANT_COLUMN"
    assert "constant" in refused.value.message


def test_a_singular_correlation_matrix_is_refused() -> None:
    values = np.arange(1.0, 10.0)

    with pytest.raises(ToolError) as refused:
        _run(items=(_column("a", values), _column("b", 2.0 * values + 1.0)))
    assert refused.value.code == "COLLINEAR"
    assert "singular" in refused.value.message


def test_a_total_beside_its_parts_is_refused_as_singular() -> None:
    rng = np.random.default_rng(3)
    base = rng.normal(size=(30, 2))
    data = np.column_stack([base, base.sum(axis=1)])

    with pytest.raises(ToolError) as refused:
        _run(items=_columns(data))
    assert refused.value.code == "COLLINEAR"


def test_the_level_option_is_not_accepted_because_no_interval_is_built() -> None:
    columns = (_column("a", [1.0, 2.0, 3.0]), _column("b", [2.0, 4.0, 5.0]))

    with pytest.raises(ValidationError):
        OmegaRequest(items=columns, level=0.9)  # type: ignore[call-arg]


def test_the_principal_axis_iteration_converges_on_a_slow_three_item_dataset() -> None:
    rng = np.random.default_rng(7)
    loadings = rng.normal(size=(3, 1))
    data = rng.normal(size=(100, 1)) @ loadings.T + rng.normal(size=(100, 3))

    result = _run(items=_columns(data))

    assert not any("iteration limit" in warning for warning in result.warnings)
    omega = _estimate(result, "McDonald's omega")
    assert omega.value == pytest.approx(0.22151839, abs=1e-5)


def test_a_request_of_another_tool_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        run_omega(object())  # type: ignore[arg-type]
    assert refused.value.code == "INVALID_OPTION"


def test_an_unknown_option_is_refused_by_the_model() -> None:
    with pytest.raises(ValidationError):
        OmegaRequest(items=(_column("a", [1.0, 2.0, 3.0]),), alternative="greater")  # type: ignore[call-arg]


# --------------------------------------------------------------------------- registration


def test_the_registry_lists_and_runs_the_tool() -> None:
    assert "curvestudio.tools.stats.omega" in TOOL_MODULES
    assert "omega" in TOOLS
    spec = TOOLS["omega"]
    assert spec.family == "measurement"
    assert spec.title == "McDonald's omega"
    assert spec.summary == (
        "Measures the reliability of a set of items as the share of their total-score "
        "variance common to the items."
    )

    info = TOOLS.info("omega")
    assert info.needs_data
    assert [field.name for field in info.fields] == ["items"]
    assert [field.kind for field in info.fields] == ["columns"]
    assert [field.label for field in info.fields] == ["Items"]
    assert all(field.description for field in info.fields)
    assert info.fields[-1].option_schema is None
    assert "omega" in {entry.name for entry in catalogue() if entry.family == "measurement"}

    data = _one_factor_data((0.8, 0.7, 0.6), seed=6)
    columns = dict(zip("abc", _columns(data), strict=True))

    def group(name: str) -> object:
        raise AssertionError("omega takes no group column")

    request = build_request(
        "omega",
        {"items": ["a", "b", "c"]},
        column=columns.__getitem__,
        group=group,  # type: ignore[arg-type]
    )
    result = run_tool("omega", request)

    assert result.tool == "omega"
    assert result.level is None
    assert math.isfinite(result.estimates[0].value)
