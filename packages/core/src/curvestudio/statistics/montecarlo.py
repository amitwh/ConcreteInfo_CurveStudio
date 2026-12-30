"""Monte-Carlo propagation of parameter uncertainty.

The delta method (:mod:`curvestudio.statistics.bands`) describes the uncertainty of a
derived quantity ``g(theta)`` by a normal distribution built from the first-order Taylor
expansion of ``g`` at the estimates. That is exact for a quantity linear in the
parameters and only approximate for a nonlinear one, and it says nothing about the
*shape* of the distribution. Monte-Carlo propagation replaces the approximation with the
computation: the parameters are drawn from their asymptotic normal distribution
``N(theta-hat, C)``, the quantity is evaluated on every draw, and the spread of the
results is reported.

Every random number comes from ``numpy.random.default_rng(seed)`` and the seed is stored
in the result, so the same seed always reproduces the same numbers.

The intervals are calibrated for the fit's residual degrees of freedom: the central
percentiles of the normal draws are rescaled about their centre by ``t_df(z) / z``. A
quantity linear in its parameters therefore gets the Student-t interval, whose coverage is
the stated ``level`` even when ``df`` is small.
"""

import math
from collections.abc import Callable, Mapping

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from scipy import stats as sps

from curvestudio.fitting.metrics import FiniteFloat
from curvestudio.statistics._checks import check_level, check_x
from curvestudio.statistics.bands import Band
from curvestudio.statistics.errors import StatisticsError
from curvestudio.statistics.view import FitView

FloatArray = NDArray[np.float64]

_PSD_TOLERANCE = 1e-12
"""Relative size of a negative eigenvalue a covariance may carry before it is refused: an
eigenvalue below ``-1e-12 * max_eigenvalue`` is a real failure, not rounding."""


class Propagation(BaseModel):
    """The distribution of a derived quantity under the parameter uncertainty of a fit.

    ``n`` is the number of draws that were taken and ``n_nonfinite`` how many of them did
    not give a finite result (those are left out of every statistic and counted, never
    dropped silently). ``mean`` and ``std`` describe the finite results, ``ci_low`` and
    ``ci_high`` are the central ``level`` interval of them, rescaled by the Student-t
    quantile ``t_df(z) / z`` for the fit's residual degrees of freedom. ``note`` states
    that calibration.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int
    seed: int
    level: FiniteFloat
    mean: FiniteFloat
    std: FiniteFloat
    ci_low: FiniteFloat
    ci_high: FiniteFloat
    n_nonfinite: int
    note: str = ""


def _student_t_scale(df: int, level: float) -> float:
    """``t_df(1 - (1-level)/2) / z(1 - (1-level)/2)``: the small-sample interval multiplier."""
    alpha = (1.0 - level) / 2.0
    z = float(sps.norm.ppf(1.0 - alpha))
    if z == 0.0:  # pragma: no cover - level in (0, 1) makes the quantile positive
        return 1.0
    return float(sps.t.ppf(1.0 - alpha, df)) / z


def _check_n(n: int) -> None:
    if n <= 0:
        raise StatisticsError("INVALID_N", f"the number of draws must be positive, got {n}")


def _psd_factor(covariance: FloatArray) -> FloatArray:
    """A factor ``L`` with ``L L'`` equal to the positive semi-definite part of ``covariance``.

    The covariance is symmetrised first (a covariance is symmetric; one that is not is
    rounded) and its eigenvalues are clipped at zero. A clipping larger than
    ``1e-12 * max_eigenvalue`` means the covariance is not positive semi-definite: it is
    refused rather than quietly altered.
    """
    matrix = np.asarray(covariance, dtype=np.float64)
    if not np.all(np.isfinite(matrix)):
        raise StatisticsError("INVALID_COVARIANCE", "the covariance holds a non-finite value")
    symmetric = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    largest = float(eigenvalues[-1])
    smallest = float(eigenvalues[0])
    if smallest < -_PSD_TOLERANCE * max(largest, 0.0):
        raise StatisticsError(
            "COVARIANCE_NOT_PSD",
            f"the covariance is not positive semi-definite (smallest eigenvalue "
            f"{smallest:.6g}, largest {largest:.6g}); it is refused rather than altered",
        )
    # eigh returns the eigenvalues in ascending order, so the columns of eigenvectors are
    # scaled by the square roots of the (clipped) eigenvalues.
    return eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))


def sample_parameters(view: FitView, n: int = 10000, seed: int = 0) -> FloatArray:
    """Draw ``n`` parameter vectors from the asymptotic normal distribution of the fit.

    The draws are ``theta-hat + L z`` with ``z ~ N(0, I)`` and ``L L' = C``, so their
    sample covariance is the covariance of the fit. A regular polynomial is sampled in its
    centred, scaled basis and transformed back to the raw parameter basis, which keeps the
    draws accurate when x carries a large offset.

    Raises:
        StatisticsError: ``NO_DEGREES_OF_FREEDOM`` / ``NO_COVARIANCE`` (the fit gives no
            parameter uncertainty); ``INVALID_COVARIANCE`` (the covariance holds a
            non-finite value); ``COVARIANCE_NOT_PSD`` (the covariance is not positive
            semi-definite); ``INVALID_N`` (``n`` is not positive).
    """
    _check_n(n)
    cov = view.require_covariance()
    rng = np.random.default_rng(seed)
    basis = view.stable_polynomial_basis()
    if basis is not None and view.s2 is not None:
        factor = basis.covariance_factor(view.s2)
        noise = rng.standard_normal((n, basis.theta.size))
        samples_u = basis.theta + noise @ factor.T
        return basis.to_raw(samples_u)
    factor = _psd_factor(cov)
    noise = rng.standard_normal((n, factor.shape[0]))
    return np.asarray(view.theta + noise @ factor.T, dtype=np.float64)


def propagate(
    view: FitView,
    func: Callable[[Mapping[str, float]], float],
    n: int = 10000,
    level: float = 0.95,
    seed: int = 0,
) -> Propagation:
    """Propagate the parameter uncertainty of a fit through ``func``.

    ``func`` is called once per draw with a mapping of parameter name to value and
    returns the derived quantity. A draw that does not give a finite number -- because
    ``func`` returned NaN or infinity, or raised an arithmetic or domain error
    (``ArithmeticError`` such as division by zero or overflow, or ``ValueError`` such as
    ``math.sqrt`` of a negative number), the quantity being undefined for that parameter
    set -- is counted in ``n_nonfinite`` and left out of the statistics. Any other exception
    (``KeyError``, ``NameError``, ``TypeError`` ...) is a bug in ``func`` and propagates
    unchanged. When more than half of the draws fail the propagation is refused as
    unstable rather than reported from the few that survived.

    The reported interval starts as the central ``level`` interval of the propagated
    distribution (the percentiles of the finite results); its deviations from the mean are
    then scaled by the Student-t quantile for the fit's residual degrees of freedom divided
    by the normal quantile (``t_df(z) / z``). For a quantity linear in the parameters the
    interval therefore coincides with ``mean +- t_df * std`` (within Monte-Carlo error) and
    keeps the stated coverage when ``df`` is small; the draws themselves remain normal, so
    ``std`` stays the delta-method spread.

    Raises:
        StatisticsError: as :func:`sample_parameters`, plus ``INVALID_LEVEL`` (``level``
            not in (0, 1)) and ``PROPAGATION_UNSTABLE`` (too few draws gave a finite
            result).
    """
    check_level(level)
    samples = sample_parameters(view, n=n, seed=seed)
    values = np.empty(samples.shape[0], dtype=np.float64)
    n_nonfinite = 0
    first_failure: BaseException | None = None
    for index, row in enumerate(samples):
        try:
            value = float(func(dict(zip(view.names, row.tolist(), strict=True))))
        except (ArithmeticError, ValueError) as exc:  # undefined for this parameter set
            value = math.nan
            if first_failure is None:
                first_failure = exc
        if not math.isfinite(value):
            n_nonfinite += 1
        values[index] = value

    finite = values[np.isfinite(values)]
    detail = f"; the first failure was {first_failure!r}" if first_failure else ""
    if finite.size * 2 < samples.shape[0]:
        raise StatisticsError(
            "PROPAGATION_UNSTABLE",
            f"{n_nonfinite} of {samples.shape[0]} draws did not give a finite result"
            f"{detail}; more than half of the draws failed, so the propagation is not defined",
        )
    if finite.size < 2:
        raise StatisticsError(
            "PROPAGATION_UNSTABLE",
            f"only {finite.size} of {samples.shape[0]} draws gave a finite result; a spread "
            "cannot be reported from so few values",
        )

    alpha = (1.0 - level) / 2.0
    raw_low, raw_high = np.quantile(finite, [alpha, 1.0 - alpha])
    mean_value = float(finite.mean())
    scale = _student_t_scale(view.df, level)
    low = mean_value - scale * (mean_value - float(raw_low))
    high = mean_value + scale * (float(raw_high) - mean_value)
    note = (
        f"Central {level:.0%} interval of the propagated draws, with its half-width scaled by "
        f"the Student-t quantile for {view.df} degrees of freedom over the normal quantile "
        f"(t/z = {scale:.4g}); the draws are from the fit's normal parameter distribution."
    )
    return Propagation(
        n=int(samples.shape[0]),
        seed=seed,
        level=level,
        mean=mean_value,
        std=float(finite.std(ddof=1)),
        ci_low=float(low),
        ci_high=float(high),
        n_nonfinite=n_nonfinite,
        note=note,
    )


def _responses(view: FitView, points: FloatArray, samples: FloatArray) -> FloatArray:
    """The model values at ``points`` for every parameter draw, shape ``(points, draws)``."""
    if view.model is None:
        # A polynomial is linear in its coefficients, so its Jacobian is the design
        # matrix and the values follow from a single matrix product.
        return view.jacobian_at(points) @ samples.T
    columns = [
        view.model.evaluate(points, **dict(zip(view.names, row.tolist(), strict=True)))
        for row in samples
    ]
    return np.asarray(columns, dtype=np.float64).T


def monte_carlo_band(
    view: FitView,
    x: FloatArray,
    n: int = 5000,
    level: float = 0.95,
    seed: int = 0,
) -> Band:
    """Monte-Carlo percentile band for the mean response at ``x``.

    The parameters are drawn from ``N(theta-hat, C)`` and the model is evaluated on every
    draw, so the band follows the curvature of the model in its parameters, where the
    delta-method band of :func:`~curvestudio.statistics.confidence_band` only linearises
    it. The band carries parameter uncertainty only: no residual noise is added, so it
    is a band on the mean response and stays well inside the prediction band.

    The bounds are the central ``level`` percentiles of the normal draws, with their
    deviations from the fitted curve scaled by the Student-t quantile for the fit's residual
    degrees of freedom divided by the normal quantile (``t_df(z) / z``). A model linear in
    its parameters therefore matches the t-based delta-method confidence band of the same
    level within Monte-Carlo sampling error, so the stated ``level`` holds at small ``df``
    for such a model too. A regular polynomial's draws and responses are evaluated in its
    centred, scaled basis, so the band stays accurate when x carries a large offset.

    Raises:
        StatisticsError: as :func:`sample_parameters`, plus ``INVALID_LEVEL`` (``level``
            not in (0, 1)), ``INVALID_X`` (empty, non-1-D or non-finite ``x``, or a model
            that is not finite there) and ``PROPAGATION_UNSTABLE`` (more than half of the
            draws gave no finite model value at one of the requested ``x``).
    """
    check_level(level)
    points = check_x(x)
    _check_n(n)
    view.require_covariance()
    fitted = view.predict(points)
    if not np.all(np.isfinite(fitted)):
        raise StatisticsError(
            "INVALID_X",
            "the model is not finite (outside its domain) at one or more of the requested x",
        )

    basis = view.stable_polynomial_basis()
    if basis is not None and view.s2 is not None:
        rng = np.random.default_rng(seed)
        factor = basis.covariance_factor(view.s2)
        noise = rng.standard_normal((n, basis.theta.size))
        samples_u = basis.theta + noise @ factor.T
        responses = basis.design(points) @ samples_u.T
    else:
        samples = sample_parameters(view, n=n, seed=seed)
        responses = _responses(view, points, samples)

    usable = np.count_nonzero(np.isfinite(responses), axis=1)
    if np.any(usable * 2 < responses.shape[1]):
        worst = int(np.argmin(usable))
        raise StatisticsError(
            "PROPAGATION_UNSTABLE",
            f"at x = {points[worst]:g} only {usable[worst]} of {responses.shape[1]} draws gave "
            "a finite model value; more than half failed, so the band is not defined there",
        )

    values = np.where(np.isfinite(responses), responses, np.nan)
    alpha = (1.0 - level) / 2.0
    raw_lower = np.nanquantile(values, alpha, axis=1)
    raw_upper = np.nanquantile(values, 1.0 - alpha, axis=1)
    scale = _student_t_scale(view.df, level)
    lower = fitted - scale * (fitted - raw_lower)
    upper = fitted + scale * (raw_upper - fitted)

    dropped = int(responses.shape[1] - usable.min())
    extra = (
        f" Up to {dropped} of the {responses.shape[1]} draws were not finite at some x and "
        "were left out of the percentiles there."
        if dropped
        else ""
    )
    note = (
        f"Monte-Carlo {level:.0%} percentile band for the mean response, from {responses.shape[1]} "
        "parameter draws taken from N(theta-hat, C) and evaluated on the model: it follows the "
        "curvature of the model in its parameters and carries parameter uncertainty only (no "
        "residual noise). Its central percentiles are rescaled about the fitted curve by the "
        f"Student-t quantile for {view.df} degrees of freedom over the normal quantile "
        f"(t/z = {scale:.4g}), so the band carries the t correction of the delta-method band "
        "and is calibrated to the stated pointwise level even at small df (exact for a model "
        "linear in its parameters). The coverage is pointwise, not simultaneous over the "
        f"curve.{extra}"
    )
    return Band(
        kind="monte_carlo",
        level=level,
        x=points.tolist(),
        fit=fitted.tolist(),
        lower=np.asarray(lower, dtype=np.float64).tolist(),
        upper=np.asarray(upper, dtype=np.float64).tolist(),
        extrapolated=((points < view.x.min()) | (points > view.x.max())).tolist(),
        df=view.df,
        note=note,
    )
