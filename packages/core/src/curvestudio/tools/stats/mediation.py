"""Simple mediation: one column's effect on another, and whether it runs through a third.

The tool fits three ordinary-least-squares models on the rows complete in the predictor X,
the mediator M and the outcome Y:

- path a is the coefficient of X in the model of M on X;
- path b and the direct effect c' are the coefficients of M and X in the model of Y on M and
  X;
- the total effect c is the coefficient of X in the model of Y on X alone.

The indirect effect is a times b. Its interval is the percentile bootstrap of Preacher and
Hayes: the rows are resampled with replacement, both models are refit in every resample, and
the a times b of the resamples are ordered so the stated level's interval can be read off
them. The seed of the generator is part of the request, so a run can be repeated exactly.
The proportion mediated is the indirect effect over the total effect, and is given only when
the total effect is not zero.

A p-value and a bootstrap interval are statements of evidence, never of proof. The models
assume straight-line relations, which no single number can check; the rows left out for a
missing value are counted and listed, never dropped without a word. Fewer than ten complete
rows, a column that holds one value repeated, exactly collinear predictor and mediator, a
bootstrap draw count outside the accepted range, a confidence level outside (0, 1), and a
request that is not this tool's own are all refused.
"""

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy import stats as scipy_stats

from curvestudio.data import Column
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import AuditCheck, Verdict
from curvestudio.tools._wording import num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    assumption,
    check_level,
    list_excluded,
    p_text,
    pairs,
)
from curvestudio.tools.stats._display import Cell, ColumnKind, FloatArray
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

MIN_ROWS = 10
"""The fewest complete rows a mediation is fitted on."""

MIN_DRAWS = 100
"""The fewest bootstrap resamples the indirect effect's interval is built from."""

MAX_DRAWS = 10_000
"""The most bootstrap resamples the indirect effect's interval is built from."""

SMALL_ROWS = 30
"""Below this many complete rows the bootstrap interval is called approximate."""

NEAR_ZERO_TOTAL = 0.05
"""A total effect whose standardised value, |c| times SD(X) over SD(Y), is at most this is called
near zero."""

_PATH_COLUMNS: tuple[tuple[str, str, ColumnKind], ...] = (
    ("path", "Path", "text"),
    ("estimate", "Estimate", "number"),
    ("se", "SE", "number"),
    ("statistic", "t", "number"),
    ("p", "p", "p_value"),
)


class MediationRequest(BaseModel):
    """The predictor, the mediator, the outcome, the bootstrap and the confidence level."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    predictor: Column = Field(
        description="The numeric column whose effect is followed; the independent variable X."
    )
    mediator: Column = Field(
        description="The numeric column the effect is thought to run through; M."
    )
    outcome: Column = Field(
        description="The numeric column whose effect is explained; the dependent variable Y."
    )
    draws: int = Field(
        default=2_000,
        description=(
            "The number of bootstrap resamples of the rows the indirect effect's interval is "
            "built from, between 100 and 10,000."
        ),
    )
    seed: int = Field(
        default=0,
        description="The seed of the bootstrap's random generator, so a run can be repeated.",
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of the bootstrap interval, between 0 and 1.",
    )


class _Fit(NamedTuple):
    """One least-squares fit: the coefficients and their t statistics, on the rows it used."""

    beta: FloatArray
    se: FloatArray
    statistic: FloatArray | None
    p_value: FloatArray | None
    df: int


def _require_draws(draws: int) -> None:
    """Refuse a bootstrap draw count outside the accepted range."""
    if not MIN_DRAWS <= draws <= MAX_DRAWS:
        raise ToolError(
            "INVALID_OPTION",
            f"mediation takes between {MIN_DRAWS:,} and {MAX_DRAWS:,} bootstrap draws, "
            f"not {draws:,}",
        )


def _constant(values: FloatArray) -> bool:
    """Whether ``values`` holds one value repeated."""
    return float(np.min(values)) == float(np.max(values))


def _require_varying(names: Sequence[str], columns: Sequence[FloatArray]) -> None:
    """Refuse a column that holds one value repeated in the rows used."""
    for name, values in zip(names, columns, strict=True):
        if _constant(values):
            raise ToolError(
                "CONSTANT_COLUMN",
                f"the column {name!r} holds one value repeated in the rows used, so a path "
                "through it is undefined",
            )


def _ols(design: FloatArray, outcome: FloatArray, *, where: str) -> _Fit:
    """Fit ``outcome`` on the ``design`` matrix, whose first column is the intercept.

    Raises:
        ToolError: ``TOO_FEW_ROWS`` when there is no residual degree of freedom;
            ``COLLINEAR`` when the design's columns are dependent.
    """
    n, parameters = design.shape
    df = n - parameters
    if df < 1:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the model of {where} needs at least {parameters + 1} complete rows, and {n} are left",
        )
    if np.linalg.matrix_rank(design) < parameters:
        raise ToolError(
            "COLLINEAR",
            f"the columns of the model of {where} are exactly collinear, so its coefficients "
            "cannot be estimated separately",
        )
    beta = np.linalg.lstsq(design, outcome, rcond=None)[0]
    residual = outcome - design @ beta
    variance = float(residual @ residual) / df
    if variance <= 0.0:
        return _Fit(
            beta=beta,
            se=np.zeros(parameters, dtype=np.float64),
            statistic=None,
            p_value=None,
            df=df,
        )
    covariance = variance * np.linalg.inv(design.T @ design)
    se = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    statistic = beta / se
    p_value = 2.0 * scipy_stats.t.sf(np.abs(statistic), df)
    return _Fit(beta=beta, se=se, statistic=statistic, p_value=p_value, df=df)


def _rank(design: FloatArray) -> int:
    """The numerical rank of ``design``, with its columns scaled to unit maximum magnitude."""
    maxima = np.max(np.abs(design), axis=0)
    scaled = np.where(maxima > 0.0, design / np.where(maxima > 0.0, maxima, 1.0), 0.0)
    return int(np.linalg.matrix_rank(scaled))


def _bootstrap(
    predictor: FloatArray, mediator: FloatArray, outcome: FloatArray, draws: int, seed: int
) -> tuple[FloatArray, int]:
    """The indirect effect of ``draws`` informative resamples, and how many were redrawn.

    The rows are drawn with replacement from a generator seeded with ``seed``, so the same
    seed gives the same resamples and the same interval. A resample whose predictor or
    mediator leaves either design rank-deficient is redrawn: the least-squares solution there
    is not unique, so its indirect effect carries no information and would only widen the
    interval.
    """
    rng = np.random.default_rng(seed)
    n = predictor.size
    first = np.column_stack([np.ones(n), predictor])
    second = np.column_stack([np.ones(n), predictor, mediator])
    values = np.empty(draws, dtype=np.float64)
    discarded = 0
    for index in range(draws):
        while True:
            chosen = rng.integers(0, n, size=n)
            if _rank(first[chosen]) < 2 or _rank(second[chosen]) < 3:
                discarded += 1
                continue
            break
        a = float(np.linalg.lstsq(first[chosen], mediator[chosen], rcond=None)[0][1])
        b = float(np.linalg.lstsq(second[chosen], outcome[chosen], rcond=None)[0][2])
        values[index] = a * b
    return values, discarded


def _interval(values: FloatArray, level: float) -> tuple[float, float]:
    """The percentile interval of ``values`` at ``level``."""
    bounds = np.quantile(values, [(1.0 - level) / 2.0, (1.0 + level) / 2.0])
    lower, upper = (float(value) for value in bounds)
    return lower, upper


def _path_row(label: str, fit: _Fit, index: int) -> tuple[Cell, ...]:
    """One row of the paths table: the coefficient, its standard error, t and p."""
    return (
        label,
        float(fit.beta[index]),
        float(fit.se[index]),
        None if fit.statistic is None else float(fit.statistic[index]),
        None if fit.p_value is None else float(fit.p_value[index]),
    )


def _paths_table(
    fits: Sequence[tuple[str, _Fit, int]],
) -> tuple[tuple[Cell, ...], ...]:
    """The rows of the paths table, in the order the paths were given."""
    return tuple(_path_row(label, fit, index) for label, fit, index in fits)


def _path_test(name: str, label: str, fit: _Fit, index: int, null: str) -> HypothesisTest:
    """One OLS coefficient's t test, as a test of a path."""
    statistic = None if fit.statistic is None else float(fit.statistic[index])
    p_value = None if fit.p_value is None else float(fit.p_value[index])
    return HypothesisTest(
        name=name,
        method="Ordinary least squares regression, t test",
        null_hypothesis=null,
        statistic=statistic,
        df=float(fit.df),
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=Estimate(label=label, value=float(fit.beta[index])),
        reason=None
        if p_value is not None
        else "the fit is exact, so the standard error is zero and the t statistic is undefined",
    )


def _linearity() -> AuditCheck:
    """The straight-line relations the models assume, which only a residual plot can show."""
    return assumption(
        "linearity",
        "Straight-line relations are what the two models assume",
        Verdict.NOT_APPLICABLE,
        "The linearity of each model cannot be read from one number; a curve in its residuals "
        "would show it.",
        next_step="Look at the residuals of each model against its predictor.",
    )


def _complete_rows(n_used: int, n_excluded: int) -> AuditCheck:
    """The complete-case fit: the rows used, and the rows the alignment left out."""
    if n_excluded == 0:
        return assumption(
            "complete_rows",
            "Every row is complete in all three columns",
            Verdict.PASS,
            f"All {n_used} rows hold a finite value in each of the three columns.",
        )
    return assumption(
        "complete_rows",
        "The fit reads only the rows complete in all three columns",
        Verdict.CAUTION,
        f"{n_excluded} rows were left out, and the fit reads the {n_used} rows complete in all "
        "three columns.",
        next_step="If the rows left out differ systematically from the rest, the complete-case "
        "fit may be biased; say so in the write-up.",
    )


def _warnings(
    n_used: int, total: float, predictor: FloatArray, outcome: FloatArray
) -> tuple[str, ...]:
    """The cautions a reader needs: few rows, and a total effect too near zero to divide by."""
    warnings: list[str] = []
    if n_used < SMALL_ROWS:
        warnings.append(
            f"The fit rests on {n_used} complete rows, which is few for a bootstrap interval; "
            "treat the interval as approximate."
        )
    outcome_scale = float(np.std(outcome, ddof=1))
    predictor_scale = float(np.std(predictor, ddof=1))
    standardised = 0.0 if outcome_scale == 0.0 else abs(total) * predictor_scale / outcome_scale
    if total == 0.0:
        warnings.append("The total effect is zero, so the proportion mediated is undefined.")
    elif standardised <= NEAR_ZERO_TOTAL:
        warnings.append(
            "The total effect is close to zero, so the proportion mediated is poorly "
            "determined; the indirect effect is the better summary."
        )
    return tuple(warnings)


def _interpretation(
    predictor_name: str,
    mediator_name: str,
    outcome_name: str,
    a: float,
    b: float,
    indirect: float,
    lower: float,
    upper: float,
    total: float,
    proportion: float | None,
    level: float,
) -> str:
    """One to three plain sentences on the paths and the bootstrap interval."""
    sentences = [
        f"Path a is {num(a)} and path b is {num(b)}, so the indirect effect of "
        f"{predictor_name} on {outcome_name} through {mediator_name} is {num(indirect)}, with "
        f"a {num(level * 100)} % bootstrap interval from {num(lower)} to {num(upper)}."
    ]
    if lower <= 0.0 <= upper:
        sentences.append(
            "The interval includes zero, so the data are also consistent with no indirect effect."
        )
    else:
        sentences.append(
            "The interval does not include zero, so the data are consistent with an indirect "
            "effect."
        )
    if proportion is None:
        sentences.append(
            f"The total effect of {predictor_name} on {outcome_name} is {num(total)}, so the "
            "proportion mediated is undefined."
        )
    else:
        sentences.append(
            f"The total effect is {num(total)}, and the indirect effect accounts for "
            f"{num(proportion * 100)} % of it."
        )
    return " ".join(sentences)


def _methods(draws: int, level: float) -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "Mediation follows Baron and Kenny's causal steps: path a is the coefficient of the "
        "predictor in the model of the mediator, path b and the direct effect c' are the "
        "coefficients of the mediator and the predictor in the model of the outcome, and the "
        "total effect c is the coefficient of the predictor alone. The indirect effect is a "
        "times b, and its interval is the percentile bootstrap of Preacher and Hayes: "
        f"{draws:,} resamples of the rows with replacement, both models refit in each, with "
        "any resample whose predictor or mediator leaves a model rank-deficient redrawn, and "
        f"the {num(level * 100)} % interval read from the ordered a times b of the resamples."
    )


def run_mediation(request: BaseModel) -> ToolResult:
    """Run the mediation tool on its own request."""
    if not isinstance(request, MediationRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"mediation takes a MediationRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: MediationRequest) -> ToolResult:
    """The analysis itself, once the request is known to be this tool's own."""
    check_level(request.level)
    _require_draws(request.draws)
    if request.seed < 0:
        raise ToolError(
            "INVALID_OPTION",
            f"the bootstrap seed cannot be negative, not {request.seed}",
        )
    pairing = pairs(request.predictor, request.mediator, request.outcome)
    predictor, mediator, outcome = pairing.columns
    x = np.asarray(predictor.values, dtype=np.float64)
    m = np.asarray(mediator.values, dtype=np.float64)
    y = np.asarray(outcome.values, dtype=np.float64)
    n = x.size
    excluded = len(pairing.excluded)
    if n < MIN_ROWS:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"mediation needs at least {MIN_ROWS} complete rows, and {n} are left",
        )
    names = (predictor.name, mediator.name, outcome.name)
    _require_varying(names, (x, m, y))

    intercept = np.ones(n, dtype=np.float64)
    simple = _ols(np.column_stack([intercept, x]), m, where=f"the mediator on {predictor.name}")
    full = _ols(
        np.column_stack([intercept, x, m]),
        y,
        where=f"the outcome on {predictor.name} and {mediator.name}",
    )
    total_fit = _ols(np.column_stack([intercept, x]), y, where=f"the outcome on {predictor.name}")
    a = float(simple.beta[1])
    b = float(full.beta[2])
    direct = float(full.beta[1])
    total = float(total_fit.beta[1])
    indirect = a * b

    resamples, discarded = _bootstrap(x, m, y, request.draws, request.seed)
    lower, upper = _interval(resamples, request.level)
    proportion = None if total == 0.0 else indirect / total

    estimates = [
        Estimate(label="Path a", value=a),
        Estimate(label="Path b", value=b),
        Estimate(label="Direct effect (c')", value=direct),
        Estimate(label="Total effect (c)", value=total),
        Estimate(label="Indirect effect (a*b)", value=indirect, lower=lower, upper=upper),
    ]
    if proportion is not None:
        estimates.append(Estimate(label="Proportion mediated", value=proportion))

    paths = (
        f"a: {predictor.name} -> {mediator.name}",
        f"b: {mediator.name} -> {outcome.name}",
        f"c': {predictor.name} -> {outcome.name} (direct)",
        f"c: {predictor.name} -> {outcome.name} (total)",
    )
    table_rows = _paths_table(
        (
            (paths[0], simple, 1),
            (paths[1], full, 2),
            (paths[2], full, 1),
            (paths[3], total_fit, 1),
        )
    )
    tests = (
        _path_test(
            "Path a",
            "Path a",
            simple,
            1,
            f"the coefficient of {predictor.name} in the model of {mediator.name} is zero",
        ),
        _path_test(
            "Path b",
            "Path b",
            full,
            2,
            f"the coefficient of {mediator.name} in the model of {outcome.name} is zero",
        ),
    )
    listed, unlisted = list_excluded(pairing.excluded)
    warnings = list(_warnings(n, total, x, y))
    if discarded:
        warnings.append(
            f"{discarded:,} bootstrap resamples were redrawn because the predictor or mediator "
            "left a model rank-deficient; the interval uses the informative resamples."
        )
    return ToolResult(
        tool="mediation",
        title=(f"Mediation of {predictor.name} on {outcome.name} through {mediator.name}"),
        level=request.level,
        estimates=tuple(estimates),
        tests=tests,
        assumptions=(_linearity(), _complete_rows(n, excluded)),
        warnings=tuple(warnings),
        interpretation=_interpretation(
            predictor.name,
            mediator.name,
            outcome.name,
            a,
            b,
            indirect,
            lower,
            upper,
            total,
            proportion,
            request.level,
        ),
        methods_fragment=_methods(request.draws, request.level),
        counts=Counts(n_offered=n + excluded, n_used=n, n_excluded=excluded),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(
            table(
                "Paths",
                _PATH_COLUMNS,
                table_rows,
                note=(
                    "Each path is a coefficient of an ordinary-least-squares fit on the same "
                    "complete rows, with its standard error and t statistic on the fit's "
                    "residual degrees of freedom. The interval of the indirect effect comes "
                    f"from {request.draws:,} bootstrap resamples of the rows at the "
                    f"{num(request.level * 100)} % level, not from these standard errors."
                ),
            ),
        ),
    )


TOOLS.register(
    ToolSpec(
        name="mediation",
        family="relationships",
        title="Mediation analysis",
        summary=(
            "Asks whether one column's effect on another runs through a third, with a "
            "bootstrap interval for the indirect effect."
        ),
        request=MediationRequest,
        run=run_mediation,
    )
)
