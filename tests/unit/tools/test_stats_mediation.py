"""The mediation tool: the three OLS paths, the indirect effect and its bootstrap interval.

Every path is checked against ``statsmodels.api.OLS(...).fit()`` on the same complete rows:
path a (the mediator on the predictor), path b and the direct effect c' (the outcome on the
predictor and the mediator), and the total effect c (the outcome on the predictor alone). The
indirect effect is checked to be a times b exactly, and the bootstrap interval to be
reproducible from its seed and to move with another seed.

The worked values are not tabulated anywhere: a mediation analysis has no single published
summary table, so the reference implementation is statsmodels itself, and the Baron-Kenny
and Preacher-Hayes definitions are the standard ones named in the module's methods text.

The zero-total-effect sample is built from integers so the total effect is exactly zero: the
outcome is the centred square of a symmetric predictor, whose odd-power sums cancel exactly.
"""

import numpy as np
import pytest
from pydantic import ValidationError
from statsmodels.api import OLS, add_constant

from curvestudio.data import Column, DataError
from curvestudio.tools import ToolError
from curvestudio.tools._wording import claims_proof
from curvestudio.tools.stats import (
    Counts,
    Estimate,
    ExcludedRow,
    ToolResult,
    Verdict,
    build_request,
    run_tool,
)
from curvestudio.tools.stats.mediation import (
    MediationRequest,
    _interpretation,
    run_mediation,
)
from curvestudio.tools.stats.registry import TOOL_MODULES, catalogue

STAT_RTOL = 1e-8
"""The tolerance on a path the reference implementation also computes."""
P_ATOL = 1e-6
"""The tolerance on a p-value the reference implementation also computes."""

SUMMARY = (
    "Asks whether one column's effect on another runs through a third, with a bootstrap "
    "interval for the indirect effect."
)


def _column(name: str, values: object, rows: object | None = None) -> Column:
    """A column over positions 0..n-1, as the data layer builds it."""
    array = np.asarray(values, dtype=np.float64)
    positions = np.arange(array.size, dtype=np.intp) if rows is None else np.asarray(rows)
    return Column(name=name, values=array, rows=np.asarray(positions, dtype=np.intp))


def _run(**options: object) -> ToolResult:
    return run_mediation(MediationRequest(**options))  # type: ignore[arg-type]


def _sample(n: int = 80, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A predictor, a mediator that carries part of its effect, and an outcome."""
    rng = np.random.default_rng(seed)
    predictor = rng.normal(size=n)
    mediator = 0.6 * predictor + rng.normal(size=n)
    outcome = 0.5 * predictor + 1.0 * mediator + rng.normal(size=n)
    return predictor, mediator, outcome


def _zero_total() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A sample whose total effect is exactly zero: the outcome is the centred square of a
    symmetric integer predictor, and the mediator adds it to the predictor."""
    predictor = np.arange(-20.0, 21.0)
    centred = predictor**2 - float(np.mean(predictor**2))
    mediator = predictor + centred
    return predictor, mediator, centred


def _table(result: ToolResult, title: str) -> list[tuple[object, ...]]:
    return list(next(table for table in result.tables if table.title == title).rows)


def _paths(result: ToolResult) -> dict[str, tuple[object, ...]]:
    """The paths table by the letter its row opens with: ``a``, ``b``, ``c'`` or ``c``."""
    return {str(row[0]).split(":")[0]: row for row in _table(result, "Paths")}


def _estimate(result: ToolResult, label: str) -> Estimate:
    return next(estimate for estimate in result.estimates if estimate.label == label)


# --------------------------------------------------------------------------- the references


def test_every_path_is_statsmodels_ols_on_the_same_rows() -> None:
    predictor, mediator, outcome = _sample()
    reference_a = OLS(mediator, add_constant(predictor)).fit()
    reference_full = OLS(outcome, add_constant(np.column_stack([predictor, mediator]))).fit()
    reference_total = OLS(outcome, add_constant(predictor)).fit()

    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )
    paths = _paths(result)

    expected = {
        "a": (reference_a, 1),
        "b": (reference_full, 2),
        "c'": (reference_full, 1),
        "c": (reference_total, 1),
    }
    for key, (reference, index) in expected.items():
        row = paths[key]
        assert row[1] == pytest.approx(float(np.asarray(reference.params)[index]), rel=STAT_RTOL)
        assert row[2] == pytest.approx(float(np.asarray(reference.bse)[index]), rel=STAT_RTOL)
        assert row[3] == pytest.approx(float(np.asarray(reference.tvalues)[index]), rel=STAT_RTOL)
        assert row[4] == pytest.approx(float(np.asarray(reference.pvalues)[index]), abs=P_ATOL)

    tests = {test.name: test for test in result.tests}
    assert tests["Path a"].statistic == pytest.approx(
        float(np.asarray(reference_a.tvalues)[1]), rel=STAT_RTOL
    )
    assert tests["Path a"].p_value == pytest.approx(
        float(np.asarray(reference_a.pvalues)[1]), abs=P_ATOL
    )
    assert tests["Path a"].df == float(predictor.size - 2)
    assert tests["Path b"].statistic == pytest.approx(
        float(np.asarray(reference_full.tvalues)[2]), rel=STAT_RTOL
    )
    assert tests["Path b"].p_value == pytest.approx(
        float(np.asarray(reference_full.pvalues)[2]), abs=P_ATOL
    )
    assert tests["Path b"].df == float(predictor.size - 3)


def test_the_indirect_effect_is_a_times_b_exactly() -> None:
    predictor, mediator, outcome = _sample(seed=1)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    a = _estimate(result, "Path a").value
    b = _estimate(result, "Path b").value
    indirect = _estimate(result, "Indirect effect (a*b)")

    assert indirect.value == a * b


def test_the_same_seed_reproduces_the_interval_and_another_seed_moves_it() -> None:
    predictor, mediator, outcome = _sample(seed=2)
    request = {
        "predictor": _column("x", predictor),
        "mediator": _column("m", mediator),
        "outcome": _column("y", outcome),
        "draws": 200,
    }

    first = _estimate(_run(**request, seed=11), "Indirect effect (a*b)")
    again = _estimate(_run(**request, seed=11), "Indirect effect (a*b)")
    other = _estimate(_run(**request, seed=12), "Indirect effect (a*b)")

    assert (first.lower, first.upper) == (again.lower, again.upper)
    assert first.value == again.value
    assert (first.lower, first.upper) != (other.lower, other.upper)
    assert first.lower is not None and first.upper is not None
    assert first.lower < first.upper


def test_the_interval_is_the_stated_level_and_the_draws_are_named_in_the_methods() -> None:
    predictor, mediator, outcome = _sample(seed=3)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=150,
        level=0.9,
    )
    indirect = _estimate(result, "Indirect effect (a*b)")

    assert indirect.lower is not None and indirect.upper is not None
    assert "Baron and Kenny" in result.methods_fragment
    assert "Preacher and Hayes" in result.methods_fragment
    assert "150" in result.methods_fragment
    assert "90 %" in result.methods_fragment
    assert result.level == 0.9
    note = result.tables[0].note
    assert note is not None and "150" in note and "90 %" in note


def test_the_proportion_mediated_is_the_indirect_effect_over_the_total() -> None:
    predictor, mediator, outcome = _sample(seed=4)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    indirect = _estimate(result, "Indirect effect (a*b)").value
    total = _estimate(result, "Total effect (c)").value
    proportion = _estimate(result, "Proportion mediated").value

    assert total != 0.0
    assert proportion == pytest.approx(indirect / total, rel=1e-12)


# --------------------------------------------------------------------------- the blocks


def test_the_result_is_the_contract_with_the_effects_tests_and_paths() -> None:
    predictor, mediator, outcome = _sample(seed=5)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    assert type(result) is ToolResult
    assert result.tool == "mediation"
    assert result.title == "Mediation of x on y through m"
    assert result.level == 0.95
    assert result.counts == Counts(n_offered=80, n_used=80, n_excluded=0)
    assert result.excluded == () and result.excluded_unlisted == 0
    assert [estimate.label for estimate in result.estimates] == [
        "Path a",
        "Path b",
        "Direct effect (c')",
        "Total effect (c)",
        "Indirect effect (a*b)",
        "Proportion mediated",
    ]
    assert [test.name for test in result.tests] == ["Path a", "Path b"]
    assert [table.title for table in result.tables] == ["Paths"]
    assert [column.label for column in result.tables[0].columns] == [
        "Path",
        "Estimate",
        "SE",
        "t",
        "p",
    ]
    assert [row[0] for row in result.tables[0].rows] == [
        "a: x -> m",
        "b: m -> y",
        "c': x -> y (direct)",
        "c: x -> y (total)",
    ]
    assert result.plots == ()


def test_the_request_defaults_are_the_documented_ones() -> None:
    predictor, mediator, outcome = _sample(n=15, seed=18)
    request = MediationRequest(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
    )

    assert request.draws == 2_000
    assert request.seed == 0
    assert request.level == 0.95


def test_the_assumptions_state_linearity_unreadable_and_the_complete_rows() -> None:
    predictor, mediator, outcome = _sample(seed=6)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    assert [check.id for check in result.assumptions] == ["linearity", "complete_rows"]
    linearity, complete = result.assumptions
    assert linearity.verdict is Verdict.NOT_APPLICABLE
    assert linearity.next_step == "Look at the residuals of each model against its predictor."
    assert complete.verdict is Verdict.PASS
    assert "80" in complete.evidence


def test_more_rows_left_out_than_none_marks_the_complete_case_check() -> None:
    predictor, mediator, outcome = _sample(seed=7)
    mediator_values = np.array(mediator, dtype=np.float64)
    mediator_values[3] = np.nan

    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator_values),
        outcome=_column("y", outcome),
        draws=200,
    )

    assert result.counts == Counts(n_offered=80, n_used=79, n_excluded=1)
    assert result.excluded == (ExcludedRow(index=3, reason="missing in m"),)
    complete = next(check for check in result.assumptions if check.id == "complete_rows")
    assert complete.verdict is Verdict.CAUTION


def test_a_sample_whose_total_effect_is_zero_warns_about_the_proportion() -> None:
    predictor, mediator, outcome = _zero_total()

    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    assert abs(_estimate(result, "Total effect (c)").value) < 1e-12
    assert any("total effect" in warning for warning in result.warnings)


def test_the_interpretation_says_why_a_zero_total_leaves_no_proportion() -> None:
    text = _interpretation("x", "m", "y", 0.5, 0.8, 0.4, -0.1, 0.9, 0.0, None, 0.95)

    assert "proportion mediated is undefined" in text
    assert "consistent with" in text


def test_a_few_complete_rows_are_called_out() -> None:
    predictor, mediator, outcome = _sample(n=12, seed=8)

    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=100,
    )

    assert any("few" in warning for warning in result.warnings)
    assert "12 complete rows" in result.warnings[0]


def test_the_words_state_evidence_and_claim_no_proof() -> None:
    predictor, mediator, outcome = _sample(seed=9)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    texts = [result.title, result.interpretation, result.methods_fragment, *result.warnings]
    for check in result.assumptions:
        texts.extend([check.title, check.evidence, check.explanation, check.next_step or ""])
    for text in texts:
        assert not claims_proof(text), text
    assert "consistent with" in result.interpretation


def test_a_result_survives_a_json_round_trip() -> None:
    predictor, mediator, outcome = _sample(seed=10)
    result = _run(
        predictor=_column("x", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=200,
    )

    back = ToolResult.model_validate_json(result.model_dump_json())

    assert back == result
    assert back.tool == "mediation"
    assert [estimate.label for estimate in back.estimates] == [
        estimate.label for estimate in result.estimates
    ]


# --------------------------------------------------------------------------- the refusals


def test_fewer_than_ten_complete_rows_is_refused() -> None:
    predictor, mediator, outcome = _sample(n=9, seed=11)
    with pytest.raises(ToolError) as refused:
        _run(
            predictor=_column("x", predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
        )
    assert refused.value.code == "TOO_FEW_ROWS"
    assert "at least 10 complete rows" in refused.value.message


@pytest.mark.parametrize("constant_at", ["predictor", "mediator", "outcome"])
def test_a_constant_column_is_refused(constant_at: str) -> None:
    predictor, mediator, outcome = _sample(n=15, seed=12)
    columns = {
        "predictor": _column("x", predictor),
        "mediator": _column("m", mediator),
        "outcome": _column("y", outcome),
    }
    columns[constant_at] = _column(columns[constant_at].name, [2.0] * 15)

    with pytest.raises(ToolError) as refused:
        _run(**columns)
    assert refused.value.code == "CONSTANT_COLUMN"
    assert columns[constant_at].name in refused.value.message


@pytest.mark.parametrize("draws", [99, 10_001])
def test_bootstrap_draws_outside_the_range_are_refused(draws: int) -> None:
    predictor, mediator, outcome = _sample(n=15, seed=13)
    with pytest.raises(ToolError) as refused:
        _run(
            predictor=_column("x", predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
            draws=draws,
        )
    assert refused.value.code == "INVALID_OPTION"
    assert "bootstrap draws" in refused.value.message


@pytest.mark.parametrize("level", [0.0, 1.0, -0.1, 1.1])
def test_a_confidence_level_outside_zero_and_one_is_refused(level: float) -> None:
    predictor, mediator, outcome = _sample(n=15, seed=14)
    with pytest.raises(ToolError) as refused:
        _run(
            predictor=_column("x", predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
            level=level,
        )
    assert refused.value.code == "INVALID_OPTION"


def test_a_missing_column_is_refused_by_the_lookup() -> None:
    predictor, mediator, outcome = _sample(n=15, seed=15)
    columns = {
        "x": _column("x", predictor),
        "m": _column("m", mediator),
        "y": _column("y", outcome),
    }

    def lookup(name: str) -> Column:
        if name not in columns:
            raise DataError("UNKNOWN_COLUMN", f"Column {name!r} does not exist")
        return columns[name]

    def group(name: str) -> object:
        raise AssertionError("mediation takes no group column")

    with pytest.raises(ToolError) as refused:
        build_request(
            "mediation",
            {"predictor": "x", "mediator": "m", "outcome": "nope"},
            column=lookup,
            group=group,  # type: ignore[arg-type]
        )
    assert refused.value.code == "UNKNOWN_COLUMN"
    assert "nope" in refused.value.message


def test_a_request_of_another_tool_is_refused() -> None:
    with pytest.raises(ToolError) as refused:
        run_mediation(object())  # type: ignore[arg-type]
    assert refused.value.code == "INVALID_OPTION"


def test_an_unknown_option_is_refused_by_the_model() -> None:
    predictor, mediator, outcome = _sample(n=15, seed=16)
    with pytest.raises(ValidationError):
        MediationRequest(  # type: ignore[call-arg]
            predictor=_column("x", predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
            method="bars",
        )


# ------------------------------------------------------------------ the words and the registry


def test_the_registry_lists_and_builds_the_tool() -> None:
    assert "curvestudio.tools.stats.mediation" in TOOL_MODULES
    found = next(info for info in catalogue() if info.name == "mediation")

    assert found.family == "relationships"
    assert found.title == "Mediation analysis"
    assert found.summary == SUMMARY
    assert [field.name for field in found.fields] == [
        "predictor",
        "mediator",
        "outcome",
        "draws",
        "seed",
        "level",
    ]
    assert [field.kind for field in found.fields] == [
        "column",
        "column",
        "column",
        "option",
        "option",
        "option",
    ]
    assert [field.label for field in found.fields] == [
        "Predictor",
        "Mediator",
        "Outcome",
        "Draws",
        "Seed",
        "Level",
    ]
    assert all(field.description for field in found.fields)


def test_the_registry_runs_the_tool_from_column_names() -> None:
    predictor, mediator, outcome = _sample(n=30, seed=17)
    columns = {
        "x": _column("x", predictor),
        "m": _column("m", mediator),
        "y": _column("y", outcome),
    }

    def group(name: str) -> object:
        raise AssertionError("mediation takes no group column")

    request = build_request(
        "mediation",
        {
            "predictor": "x",
            "mediator": "m",
            "outcome": "y",
            "draws": 150,
            "seed": 3,
            "level": 0.9,
        },
        column=columns.__getitem__,
        group=group,  # type: ignore[arg-type]
    )
    result = run_tool("mediation", request)

    assert isinstance(request, MediationRequest)
    assert result.tool == "mediation"
    assert result.level == 0.9
    assert result.title == "Mediation of x on y through m"
    assert "150" in result.methods_fragment


# ----------------------------------------------------------------- S5 audit regressions (mediation)


def test_the_binary_predictor_bootstrap_discards_rank_deficient_resamples() -> None:
    rng = np.random.default_rng(21)
    n = 16
    predictor = np.full(n, 1.0)
    predictor[[3, 11]] = 2.0
    mediator = 20.0 + 4.0 * (predictor - 1.0) + rng.normal(size=n)
    outcome = 0.5 * mediator + rng.normal(size=n)

    result = _run(
        predictor=_column("group", predictor),
        mediator=_column("m", mediator),
        outcome=_column("y", outcome),
        draws=2_000,
        seed=0,
    )
    interval = _estimate(result, "Indirect effect (a*b)")

    assert interval.lower == pytest.approx(2.63, abs=1.0)
    assert interval.upper == pytest.approx(6.94, abs=1.0)
    assert interval.upper < 8.0
    redrawn = next(warning for warning in result.warnings if "redrawn" in warning)
    assert "296 bootstrap resamples" in redrawn
    assert "rank-deficient" in result.methods_fragment


def test_the_total_effect_near_zero_warning_is_invariant_to_predictor_units() -> None:
    rng = np.random.default_rng(5)
    n = 80
    predictor = rng.normal(size=n)
    mediator = 0.5 * predictor + rng.normal(size=n)
    outcome = 0.6 * mediator + 0.8 * predictor + rng.normal(size=n)

    for factor in (1.0, 1e6):
        result = _run(
            predictor=_column("x", factor * predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
            draws=100,
            seed=0,
        )
        assert not any("close to zero" in warning for warning in result.warnings)


def test_a_genuinely_small_total_effect_still_warns_whatever_the_predictor_units() -> None:
    rng = np.random.default_rng(22)
    n = 200
    predictor = rng.normal(size=n)
    mediator = 0.5 * predictor + rng.normal(size=n)
    outcome = 0.001 * predictor + rng.normal(size=n)

    for factor in (1.0, 1e6):
        result = _run(
            predictor=_column("x", factor * predictor),
            mediator=_column("m", mediator),
            outcome=_column("y", outcome),
            draws=100,
            seed=1,
        )
        assert any("close to zero" in warning for warning in result.warnings)
