"""Linear and polynomial least-squares regression (OLS and WLS).

Polynomials are linear in their coefficients, so the optimum is found directly and the
result is exact to rounding, with no starting values or iteration. The numerics follow the
usual advice for ill-conditioned problems: a regular polynomial is solved on centred,
scaled coordinates ``u = (x - min(x)) / span(x)`` (see :mod:`._polynomial`), the weighted
design matrix has each column scaled to unit maximum, ``np.linalg.lstsq`` (SVD based) solves
it, and the covariance is built from the same SVD. Centring removes the common offset of x,
so coefficients, fitted values and band variances do not cancel terms of order ``x**(2d)``;
the normal equations ``X'WX`` are never formed.
"""

import math

import numpy as np
from numpy.typing import NDArray
from scipy import stats as scipy_stats

from curvestudio.data import XY
from curvestudio.fitting._polynomial import (
    build_scaled_design,
    shift_matrix,
    solve_scaled_design,
)
from curvestudio.fitting._uncertainty import correlation as _correlation
from curvestudio.fitting._uncertainty import finite_or_none as _finite_or_none
from curvestudio.fitting.metrics import FitStatistics, fit_statistics
from curvestudio.fitting.result import (
    FitResult,
    FitStatus,
    ParameterEstimate,
    collect_provenance,
)

FloatArray = NDArray[np.float64]

HIGH_ORDER_DEGREE = 6
"""Degree from which a polynomial is flagged as unstable outside the data range."""

ILL_CONDITIONED_LIMIT = 1e12
"""Condition-number limit above which digits are visibly at risk.

Applied to the column-scaled design *and* to the unscaled one. Column scaling lets the
solver cope, but it hides the case where the coefficients themselves span many orders of
magnitude (x from 1e-9 to 1e9 at degree 3): the scaled problem looks tame while the small
coefficients are lost to rounding, so the unscaled condition number is the honest alarm.
"""

_DIGITS = 12
"""Significant digits printed for fitted polynomial coefficients: enough to reproduce the
fitted curve (6 digits cannot reproduce a line through x around 1e6)."""

_RAW_TERM_RATIO_LIMIT = 1e3
"""Largest ratio of the raw-basis term magnitudes to the fitted values for which the
fitted equation is still printed in raw powers. Above it the equation is printed in the
centred form ``y = a0 + a1*(x - c) + ...`` so that evaluating it does not cancel."""


def _term(power: int) -> str:
    return "x" if power == 1 else f"x**{power}"


def _shifted_term(power: int, center: float) -> str:
    if center == 0.0:
        return _term(power)
    base = f"(x - {center!r})" if center > 0.0 else f"(x + {abs(center)!r})"
    return base if power == 1 else f"{base}**{power}"


def _equation(powers: range, values: list[float] | None, *, center: float | None = None) -> str:
    """Render ``y = b0 + b1*x + ...``; with ``values`` the numbers replace the names.

    With ``center`` the numbers are the coefficients in ``x - center`` and each term uses
    the shifted variable, e.g. ``y = 2 + 3*(x - 1000000.0)``.
    """
    parts: list[str] = []
    for i, power in enumerate(powers):
        if values is None:
            coef = f"b{power}"
        else:
            text = f"{values[i]:.{_DIGITS}g}"
            coef = f"({text})" if values[i] < 0 else text
        if power == 0:
            term = coef
        elif center is None:
            term = f"{coef}*{_term(power)}"
        else:
            term = f"{coef}*{_shifted_term(power, center)}"
        parts.append(term)
    return "y = " + " + ".join(parts)


def _raw_terms_dominate(
    coef: FloatArray,
    x_active: FloatArray,
    fitted_active: FloatArray,
    y_active: FloatArray,
) -> bool:
    """Whether evaluating the raw-basis equation would cancel away most of its digits."""
    reference = max(float(np.max(np.abs(fitted_active))), float(np.max(np.abs(y_active))))
    if reference == 0.0:
        return False
    x_max = float(np.max(np.abs(x_active)))
    with np.errstate(over="ignore", invalid="ignore"):
        terms = [abs(float(value)) * (x_max**power) for power, value in enumerate(coef)]
    largest = max(terms, default=0.0)
    return bool(largest > _RAW_TERM_RATIO_LIMIT * reference)


def fit_polynomial(
    data: XY,
    degree: int,
    *,
    through_origin: bool = False,
    confidence_level: float = 0.95,
) -> FitResult:
    """Fit ``y = b0 + b1*x + ... + b{degree}*x**degree`` by (weighted) least squares.

    ``degree=1`` is simple linear regression. Weights come from ``data.weights`` and
    multiply squared residuals (``sum(w * r**2)`` is minimised); points with weight 0
    contribute nothing, so statistics, degrees of freedom and the covariance are all
    computed on the active (``w > 0``) points, while ``fitted``/``residuals`` cover every
    input point. With ``through_origin=True`` the intercept is fixed at 0 and only
    ``b1..b{degree}`` are estimated; R2 is then the uncentred form.

    Standard errors are ``sqrt(diag(s2 * inv(X'WX)))`` with ``s2 = sse / df``; confidence
    intervals use the Student-t quantile with ``df`` degrees of freedom. Exact-fit data
    (``sse == 0``) gives zero covariance and zero-width intervals, never NaN, and an
    undefined (``None``) correlation.

    A problem that cannot be solved is reported through :attr:`FitResult.status`, not
    raised: ``INVALID_INPUT`` when there are no more active points than parameters, and
    ``FAILED`` when the design is rank deficient (for example fewer distinct x values than
    ``degree + 1``) or overflows. Warnings: ``HIGH_ORDER_POLYNOMIAL`` for ``degree >= 6``
    and ``ILL_CONDITIONED`` when the condition number of the column-scaled or of the unscaled
    weighted design exceeds 1e12.

    Raises:
        ValueError: ``degree`` is not an int >= 0 (>= 1 through the origin) or
            ``confidence_level`` is not strictly between 0 and 1 (programmer errors).
    """
    min_degree = 1 if through_origin else 0
    if not isinstance(degree, int) or isinstance(degree, bool) or degree < min_degree:
        raise ValueError(f"degree must be an int >= {min_degree}, got {degree!r}")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError(f"confidence_level must be in (0, 1), got {confidence_level!r}")

    powers = range(min_degree, degree + 1)
    k = len(powers)
    names = [f"b{p}" for p in powers]
    weighted = data.weights is not None
    provenance = collect_provenance(data.fingerprint, seed=0)
    equation = _equation(powers, None)
    model_id = f"poly{degree}_origin" if through_origin else f"poly{degree}"
    warnings: list[str] = []
    if degree >= HIGH_ORDER_DEGREE:
        warnings.append("HIGH_ORDER_POLYNOMIAL: unstable outside the data range")

    def build(
        status: FitStatus,
        reason: str,
        *,
        parameters: tuple[ParameterEstimate, ...] = (),
        covariance: list[list[float]] | None = None,
        correlation: list[list[float]] | None = None,
        stats: FitStatistics | None = None,
        fitted: list[float] | None = None,
        residuals: list[float] | None = None,
        equation_fitted: str | None = None,
    ) -> FitResult:
        return FitResult(
            model_id=model_id,
            equation=equation,
            equation_fitted=equation_fitted,
            parameters=parameters,
            covariance=covariance,
            correlation=correlation,
            stats=stats,
            fitted=fitted or [],
            residuals=residuals or [],
            status=status,
            termination_reason=reason,
            method="wls" if weighted else "ols",
            loss="linear",
            initial_params={},
            n_starts=1,
            warnings=tuple(warnings),
            provenance=provenance,
        )

    x = np.asarray(data.x, dtype=np.float64)
    y = np.asarray(data.y, dtype=np.float64)
    w = np.ones_like(x) if data.weights is None else np.asarray(data.weights, dtype=np.float64)
    active = w > 0.0
    n_active = int(np.count_nonzero(active))
    if weighted and n_active < w.size:
        warnings.append(f"ZERO_WEIGHT_POINTS: {w.size - n_active}")
    if n_active <= k:
        return build(
            FitStatus.INVALID_INPUT,
            f"{n_active} active observation(s) for {k} parameter(s): need more observations "
            "than parameters",
        )

    x_a, y_a, w_a = x[active], y[active], w[active]
    total_powers = tuple(powers)
    with np.errstate(over="ignore", invalid="ignore"):
        design = x_a[:, None] ** np.array(total_powers, dtype=np.float64)
    if not bool(np.all(np.isfinite(design))):
        return build(
            FitStatus.FAILED,
            "design matrix overflows (x**degree is not finite); rescale x or lower the degree",
        )

    root_w = np.sqrt(w_a)
    theta_u: FloatArray | None = None
    problem = None
    factor: FloatArray | None = None
    transform: FloatArray | None = None

    if through_origin:
        # Through the origin x = 0 is part of the model, so shifting x is not a symmetry;
        # solve the raw design as before.
        scaled = design * root_w[:, None]
        col_scale = np.max(np.abs(scaled), axis=0)
        col_scale[col_scale == 0.0] = 1.0  # an all-zero column stays zero and shows as rank loss
        scaled /= col_scale
        coef_s, _, rank_raw, sing = np.linalg.lstsq(scaled, y_a * root_w, rcond=None)
        rank = int(rank_raw)
        cond = float(sing[0] / sing[-1]) if sing[-1] > 0.0 else math.inf
        if cond > ILL_CONDITIONED_LIMIT or np.linalg.cond(design * root_w[:, None]) > (
            ILL_CONDITIONED_LIMIT
        ):
            warnings.append("ILL_CONDITIONED")
        coef = coef_s / col_scale
        full_coef = np.concatenate([np.zeros(1), coef])
        fitted_all = np.polynomial.polynomial.polyval(x, full_coef)
    else:
        problem = build_scaled_design(x_a, total_powers, root_w)
        theta_u, factor, rank_u, _ = solve_scaled_design(problem, y_a, root_w)
        rank = int(rank_u)
        transform = shift_matrix(problem.center, problem.scale, total_powers)
        coef = np.asarray(transform @ theta_u, dtype=np.float64)
        # The raw (unscaled and column-scaled) conditions still describe how safely the
        # raw-basis coefficients themselves can be reported, so warn on them as before.
        raw_weighted = design * root_w[:, None]
        raw_col = np.max(np.abs(raw_weighted), axis=0)
        raw_col[raw_col == 0.0] = 1.0
        raw_scaled = raw_weighted / raw_col
        raw_sing = np.linalg.svd(raw_scaled, compute_uv=False)
        cond_raw_scaled = float(raw_sing[0] / raw_sing[-1]) if raw_sing[-1] > 0.0 else math.inf
        if cond_raw_scaled > ILL_CONDITIONED_LIMIT or np.linalg.cond(raw_weighted) > (
            ILL_CONDITIONED_LIMIT
        ):
            warnings.append("ILL_CONDITIONED")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            u_all = (x - problem.center) / problem.scale
        fitted_all = np.polynomial.polynomial.polyval(u_all, theta_u)

    finite_fit = bool(np.all(np.isfinite(coef)) and np.all(np.isfinite(fitted_all)))
    fitted = fitted_all.tolist() if finite_fit else None
    residuals = (y - fitted_all).tolist() if finite_fit else None

    if int(rank) < k:
        reason = (
            f"design matrix is rank deficient (rank {int(rank)} < {k} parameters): "
            "too few distinct x values for this degree, or x is numerically degenerate"
        )
        params = (
            tuple(
                ParameterEstimate(name=n, value=float(v)) for n, v in zip(names, coef, strict=True)
            )
            if finite_fit
            else ()
        )
        return build(
            FitStatus.FAILED, reason, parameters=params, fitted=fitted, residuals=residuals
        )
    if not finite_fit:
        return build(FitStatus.FAILED, "solution is not finite (numerical overflow)")

    try:
        stats = fit_statistics(
            y_a,
            fitted_all[active],
            k,
            weights=w_a if weighted else None,
            through_origin=through_origin,
        )
    except ValueError as exc:  # e.g. sums of squares overflow on a huge data scale
        params = (
            tuple(
                ParameterEstimate(name=n, value=float(v)) for n, v in zip(names, coef, strict=True)
            )
            if finite_fit
            else ()
        )
        return build(
            FitStatus.FAILED,
            f"fit statistics could not be computed: {exc}",
            parameters=params,
            fitted=fitted,
            residuals=residuals,
        )

    if through_origin:
        # inv(A'A) = V diag(1/s^2) V' from the SVD of the scaled design, then undo scaling.
        _, svals, vt = np.linalg.svd(scaled, full_matrices=False)
        cov_unit = (vt.T / svals**2) @ vt / np.outer(col_scale, col_scale)
    else:
        assert problem is not None and factor is not None and transform is not None
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            factor_u = factor / problem.col_scale[:, None]
            factor_raw = transform @ factor_u
            cov_unit = factor_raw @ factor_raw.T

    if stats.sse == 0.0:
        covariance: list[list[float]] | None = [[0.0] * k for _ in range(k)]
        correlation: list[list[float]] | None = None
        std_err = np.zeros(k)
    else:
        cov = (stats.sse / stats.df) * cov_unit
        covariance = _finite_or_none(cov)
        std_err = np.sqrt(np.diag(cov)) if covariance is not None else np.full(k, np.nan)
        correlation = _correlation(cov, std_err) if covariance is not None else None

    estimates: list[ParameterEstimate] = []
    half_width = scipy_stats.t.ppf(1.0 - (1.0 - confidence_level) / 2.0, stats.df)
    for name, value, se in zip(names, coef.tolist(), std_err.tolist(), strict=True):
        if math.isfinite(se):
            margin = float(half_width) * se
            estimates.append(
                ParameterEstimate(
                    name=name,
                    value=value,
                    std_err=se,
                    ci_low=value - margin,
                    ci_high=value + margin,
                )
            )
        else:
            estimates.append(ParameterEstimate(name=name, value=value))

    if problem is None or theta_u is None:
        fitted_equation = _equation(powers, coef.tolist())
    elif _raw_terms_dominate(coef, x_a, fitted_all[active], y_a):
        shifted = [
            float(theta_u[i] / (problem.scale**power)) for i, power in enumerate(total_powers)
        ]
        fitted_equation = _equation(powers, shifted, center=problem.center)
    else:
        fitted_equation = _equation(powers, coef.tolist())

    return build(
        FitStatus.CONVERGED,
        "linear least squares (QR/SVD) solved",
        parameters=tuple(estimates),
        covariance=covariance,
        correlation=correlation,
        stats=stats,
        fitted=fitted,
        residuals=residuals,
        equation_fitted=fitted_equation,
    )
