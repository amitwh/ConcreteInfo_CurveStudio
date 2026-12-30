"""FitView: the validated, active-point view of a fit that every statistic is computed from.

A :class:`~curvestudio.fitting.FitResult` covers every input row (zero-weight points
included) and carries plain lists. Statistics need the opposite: numpy arrays holding only
the points that influenced the fit, plus the means to evaluate the model and its Jacobian
anywhere. :func:`build_view` produces that once, after checking that the result really is a
converged fit of the supplied data, so no downstream routine re-validates or silently works
on a mismatched pair. All arrays are read-only.
"""

import re
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from curvestudio.data import XY
from curvestudio.fitting import FitResult, FitStatus
from curvestudio.fitting._polynomial import (
    PolynomialBasis,
    build_scaled_design,
    shift_matrix,
    solve_scaled_design,
)
from curvestudio.models import ModelSpec, get_model
from curvestudio.statistics.errors import StatisticsError

FloatArray = NDArray[np.float64]

EXACT_FIT_RATIO = 1e-10
"""The fit counts as exact when the residuals are this small relative to the data scale."""

OFFSET_FLOOR_RATIO = 1e-4
"""Rounding in a large ``y`` offset reaches this fraction of ``max|y|``; it floors the scale."""

_POLYNOMIAL_ID = re.compile(r"poly(\d+)(_origin)?")
"""Model ids written by ``fit_polynomial``: ``poly2`` or ``poly2_origin``."""


def _frozen(values: object) -> FloatArray:
    array = np.array(values, dtype=np.float64)  # always a private copy
    array.flags.writeable = False
    return array


@dataclass(frozen=True, eq=False)
class FitView:
    """A converged fit seen through its active (weight > 0) points.

    ``x``, ``y``, ``w``, ``fitted`` and ``residuals`` hold the active points in input
    order (``w`` is all ones for an unweighted fit; ``residuals = y - fitted``, unweighted).
    ``theta`` and ``names`` are the estimates in parameter order, ``cov`` the covariance
    (``None`` when the fit could not provide one), ``df`` the residual degrees of freedom
    and ``s2 = SSE / df`` the residual variance (``None`` when ``df <= 0``). ``model`` is
    ``None`` for polynomials, which are evaluated from their powers (``0..d``, or ``1..d``
    for a fit through the origin, matching :func:`curvestudio.fitting.fit_polynomial`).
    """

    model: ModelSpec | None
    result: FitResult
    x: FloatArray
    y: FloatArray
    w: FloatArray
    fitted: FloatArray
    residuals: FloatArray
    names: tuple[str, ...]
    theta: FloatArray
    cov: FloatArray | None
    df: int
    s2: float | None
    poly_basis: PolynomialBasis | None = None

    @property
    def _powers(self) -> FloatArray:
        """Polynomial powers; the coefficient names are ``b<power>``."""
        return np.array([int(name[1:]) for name in self.names], dtype=np.float64)

    def stable_polynomial_basis(self) -> PolynomialBasis | None:
        """The centred polynomial basis when the covariance is still the fit's own.

        ``None`` for nonlinear fits, through-origin polynomials (whose model is not
        shift-invariant) and views whose ``cov`` was replaced after construction.
        """
        if self.poly_basis is None or self.cov is None or self.result.covariance is None:
            return None
        recorded = np.asarray(self.result.covariance, dtype=np.float64)
        if self.cov.shape != recorded.shape or not np.array_equal(self.cov, recorded):
            return None
        return self.poly_basis

    def jacobian_at(self, x: FloatArray) -> FloatArray:
        """Unweighted ``d f / d theta`` at ``x``, shape ``(len(x), k)``."""
        points = np.asarray(x, dtype=np.float64)
        if self.model is None:
            return np.asarray(points[:, None] ** self._powers, dtype=np.float64)
        return self.model.jacobian(
            points, **dict(zip(self.names, self.theta.tolist(), strict=True))
        )

    def predict(self, x: FloatArray) -> FloatArray:
        """Fitted curve ``f(x; theta)``."""
        points = np.asarray(x, dtype=np.float64)
        if self.model is None:
            if self.poly_basis is not None:
                return self.poly_basis.predict(points)
            powers = self._powers.astype(int)
            coefficients = np.zeros(int(powers.max()) + 1)
            coefficients[powers] = self.theta
            return np.asarray(np.polynomial.polynomial.polyval(points, coefficients))
        return self.model.evaluate(
            points, **dict(zip(self.names, self.theta.tolist(), strict=True))
        )

    def mean_variance(self, x: FloatArray) -> FloatArray:
        """Per-point variance ``g' C g`` of the mean response at ``x``.

        Polynomials are evaluated in their centred, scaled basis when the covariance is
        the fit's own, so the variance stays accurate when x carries an offset.
        """
        points = np.asarray(x, dtype=np.float64)
        basis = self.stable_polynomial_basis()
        if basis is not None and self.s2 is not None:
            return basis.variance_per_unit_s2(points) * self.s2
        cov = self.require_covariance()
        jac = self.jacobian_at(points)
        return np.asarray(
            np.maximum(np.einsum("ij,jk,ik->i", jac, cov, jac), 0.0), dtype=np.float64
        )

    @property
    def weighted_jacobian(self) -> FloatArray:
        """``sqrt(w)[:, None] * jacobian_at(x)`` on the active points (``J`` in ``s2 inv(J'J)``)."""
        return np.sqrt(self.w)[:, None] * self.jacobian_at(self.x)

    def require_covariance(self) -> FloatArray:
        """Return the covariance matrix, or raise why there is none.

        Raises:
            StatisticsError: ``NO_DEGREES_OF_FREEDOM`` when ``df <= 0`` (no residual variance
                can be estimated); ``NO_COVARIANCE`` when the fit withheld its covariance
                (singular or non-representable).
        """
        if self.df <= 0:
            raise StatisticsError(
                "NO_DEGREES_OF_FREEDOM",
                f"the fit has {self.df} residual degrees of freedom; this statistic needs at "
                "least one",
            )
        if self.cov is None:
            raise StatisticsError(
                "NO_COVARIANCE",
                "the fit has no covariance matrix (singular or non-representable); "
                "parameter uncertainty is not defined",
            )
        return self.cov


def is_exact_fit(view: FitView) -> bool:
    """Whether the residuals are zero to machine precision relative to the data scale.

    The scale is ``max(ptp(y), OFFSET_FLOOR_RATIO * max|y|)`` over the active points; a
    residual maximum at or below ``EXACT_FIT_RATIO`` of it is rounding noise, not scatter.
    """
    data_scale = max(float(np.ptp(view.y)), OFFSET_FLOOR_RATIO * float(np.max(np.abs(view.y))))
    residual_scale = float(np.max(np.abs(view.residuals)))
    return residual_scale <= EXACT_FIT_RATIO * data_scale


def _stable_polynomial_basis(
    model_id: str,
    names: tuple[str, ...],
    x: FloatArray,
    y: FloatArray,
    w: FloatArray,
    theta: FloatArray,
) -> PolynomialBasis | None:
    """Recompute the stable u basis for a regular polynomial, or return ``None``."""
    match = _POLYNOMIAL_ID.fullmatch(model_id)
    if match is None or match.group(2) is not None or not names:
        return None
    if not all(name.startswith("b") and name[1:].isdigit() for name in names):
        return None
    powers = tuple(int(name[1:]) for name in names)
    if powers != tuple(range(len(names))):
        return None
    root_w = np.sqrt(w)
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            design = build_scaled_design(x, powers, root_w)
            theta_u, factor, rank, _ = solve_scaled_design(design, y, root_w)
            if factor is None or rank != len(powers):
                return None
            transform = shift_matrix(design.center, design.scale, powers)
            raw_theta = transform @ theta_u
    except ValueError, np.linalg.LinAlgError:
        return None
    if not (
        np.all(np.isfinite(theta_u))
        and np.all(np.isfinite(factor))
        and np.all(np.isfinite(raw_theta))
    ):
        return None
    if not np.allclose(raw_theta, theta, rtol=1e-9, atol=1e-12):
        return None
    return PolynomialBasis(
        center=design.center,
        scale=design.scale,
        powers=powers,
        theta=_frozen(theta_u),
        factor=_frozen(factor),
        col_scale=_frozen(design.col_scale),
    )


def build_view(data: XY, result: FitResult, model: ModelSpec | str | None = None) -> FitView:
    """Check that ``result`` is a converged fit of ``data`` and build its :class:`FitView`.

    Polynomial results are recognised from ``result.model_id`` and ignore ``model``;
    for any other result the evaluator is ``model`` (a spec or registered id), else the
    registered model named by ``result.model_id``. A missing covariance does not raise
    here; use :meth:`FitView.require_covariance` where one is needed.

    Raises:
        StatisticsError: ``FIT_NOT_CONVERGED`` (status is not ``CONVERGED``);
            ``DATA_MISMATCH`` (fingerprint differs, row count differs from the fit, or the
            active-point count differs from ``result.stats.n``); ``MODEL_MISMATCH`` (the
            model's parameters are not the result's).
        KeyError: no ``model`` was given and ``result.model_id`` is not a registered id.
    """
    if result.status is not FitStatus.CONVERGED or result.stats is None:
        raise StatisticsError(
            "FIT_NOT_CONVERGED",
            f"statistics need a converged fit; status is {result.status.value!r} "
            f"({result.termination_reason})",
        )
    if data.fingerprint != result.provenance.dataset_fingerprint:
        raise StatisticsError(
            "DATA_MISMATCH", "the data are not the data this fit was computed from (fingerprint)"
        )
    n_rows = int(data.x.size)
    if len(result.fitted) != n_rows or len(result.residuals) != n_rows:
        raise StatisticsError(
            "DATA_MISMATCH",
            f"the data have {n_rows} rows but the fit covers {len(result.fitted)}",
        )
    w_all = np.ones(n_rows) if data.weights is None else np.asarray(data.weights)
    active = w_all > 0.0
    n_active = int(np.count_nonzero(active))
    if n_active != result.stats.n:
        raise StatisticsError(
            "DATA_MISMATCH",
            f"the data have {n_active} active points but the fit used {result.stats.n}",
        )

    names = tuple(p.name for p in result.parameters)
    spec: ModelSpec | None = None
    if _POLYNOMIAL_ID.fullmatch(result.model_id) is None:
        spec = get_model(model) if isinstance(model, str) else model
        spec = get_model(result.model_id) if spec is None else spec
        if names != tuple(p.name for p in spec.parameters):
            raise StatisticsError(
                "MODEL_MISMATCH",
                f"model {spec.id!r} has parameters {[p.name for p in spec.parameters]} but the "
                f"fit estimated {list(names)}",
            )

    df = result.stats.df
    theta = _frozen([p.value for p in result.parameters])
    x_active = data.x[active]
    y_active = data.y[active]
    w_active = w_all[active]
    poly_basis = _stable_polynomial_basis(
        result.model_id, names, x_active, y_active, w_active, theta
    )
    return FitView(
        model=spec,
        result=result,
        x=_frozen(x_active),
        y=_frozen(y_active),
        w=_frozen(w_active),
        fitted=_frozen(np.asarray(result.fitted)[active]),
        residuals=_frozen(np.asarray(result.residuals)[active]),
        names=names,
        theta=theta,
        cov=None if result.covariance is None else _frozen(result.covariance),
        df=df,
        s2=result.stats.sse / df if df > 0 else None,
        poly_basis=poly_basis,
    )
