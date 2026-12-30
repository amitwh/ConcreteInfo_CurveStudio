"""Centred and scaled polynomial basis shared by the solver and the statistics view.

A regular polynomial ``b0 + b1*x + ... + bd*x**d`` is solved on
``u = (x - center) / scale`` with ``center`` the smallest active x and ``scale`` the active
x span (1 when the span is zero). The u design is bounded and the subtraction removes any
common offset of x, so solving, evaluating and computing band variances do not cancel
terms of order ``x**(2d)`` against one another.

The scaled design is column-scaled again before the SVD solve. Its right singular vectors
give a factor ``R`` for the covariance in the u basis: the parameter covariance is
``s2 * diag(1/col_scale) R R' diag(1/col_scale)``. A gradient ``g`` in the u basis then
has variance ``s2 * || R' (g / col_scale) ||^2``, and a parameter draw is
``theta + sqrt(s2) * (R / col_scale) z``.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True, eq=False)
class ScaledDesign:
    """The weighted, column-scaled u design of a regular polynomial."""

    center: float
    scale: float
    powers: tuple[int, ...]
    design: FloatArray
    col_scale: FloatArray


@dataclass(frozen=True, eq=False)
class PolynomialBasis:
    """The stable basis a regular polynomial was fitted in (``u = (x - center)/scale``)."""

    center: float
    scale: float
    powers: tuple[int, ...]
    theta: FloatArray
    factor: FloatArray
    col_scale: FloatArray

    def coordinates(self, x: FloatArray) -> FloatArray:
        """The scaled coordinates ``u`` of ``x``."""
        points = np.asarray(x, dtype=np.float64)
        return np.asarray((points - self.center) / self.scale, dtype=np.float64)

    def design(self, x: FloatArray) -> FloatArray:
        """Unweighted u-basis design matrix ``u**power`` at ``x``."""
        powers = np.asarray(self.powers, dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            return np.asarray(self.coordinates(x)[:, None] ** powers, dtype=np.float64)

    def predict(self, x: FloatArray) -> FloatArray:
        """Evaluate the fitted polynomial at ``x`` from its u-basis coefficients."""
        return np.asarray(self.design(x) @ self.theta, dtype=np.float64)

    def variance_per_unit_s2(self, x: FloatArray) -> FloatArray:
        """``g' cov_unit g`` per point, where ``cov = s2 * cov_unit``."""
        scaled_gradient = self.design(x) / self.col_scale
        projected = scaled_gradient @ self.factor
        return np.asarray(np.sum(projected * projected, axis=1), dtype=np.float64)

    def covariance_factor(self, s2: float) -> FloatArray:
        """A factor ``L`` with ``L L'`` equal to ``s2`` times the u-basis covariance."""
        return np.asarray(
            math.sqrt(float(s2)) * (self.factor / self.col_scale[:, None]), dtype=np.float64
        )

    def to_raw(self, samples: FloatArray) -> FloatArray:
        """Transform parameter vectors from the u basis to the raw x basis."""
        transform = shift_matrix(self.center, self.scale, self.powers)
        return np.asarray(samples @ transform.T, dtype=np.float64)


def centre_and_scale(x: FloatArray) -> tuple[float, float]:
    """``(min(x), span)``, with a unit scale for a zero span."""
    low = float(np.min(x))
    high = float(np.max(x))
    span = high - low
    if not span > 0.0:
        return low, 1.0
    return low, span


def build_scaled_design(x: FloatArray, powers: tuple[int, ...], root_w: FloatArray) -> ScaledDesign:
    """Build the u design of ``x``, weighted by ``root_w`` and column-scaled to unit max."""
    center, scale = centre_and_scale(x)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        u = np.asarray((x - center) / scale, dtype=np.float64)
        raw = u[:, None] ** np.asarray(powers, dtype=np.float64)
        weighted = raw * root_w[:, None]
    col_scale = np.max(np.abs(weighted), axis=0)
    col_scale = np.where(col_scale == 0.0, 1.0, col_scale)
    scaled = weighted / col_scale
    return ScaledDesign(
        center=center,
        scale=scale,
        powers=powers,
        design=np.asarray(scaled, dtype=np.float64),
        col_scale=np.asarray(col_scale, dtype=np.float64),
    )


def solve_scaled_design(
    design: ScaledDesign, y: FloatArray, root_w: FloatArray
) -> tuple[FloatArray, FloatArray | None, int, FloatArray]:
    """Solve ``design`` for the u-basis coefficients and their covariance factor.

    Returns ``(theta, factor, rank, singular_values)``; ``factor`` is ``None`` when the
    design is rank deficient (or a singular value is zero).
    """
    coefficients, _, rank, _ = np.linalg.lstsq(design.design, y * root_w, rcond=None)
    theta = np.asarray(coefficients / design.col_scale, dtype=np.float64)
    _, singular_values, vt = np.linalg.svd(design.design, full_matrices=False)
    singular_values = np.asarray(singular_values, dtype=np.float64)
    if int(rank) < len(design.powers) or singular_values[-1] <= 0.0:
        return theta, None, min(int(rank), len(design.powers) - 1), singular_values
    factor = np.asarray(vt.T / singular_values[None, :], dtype=np.float64)
    return theta, factor, int(rank), singular_values


def shift_matrix(center: float, scale: float, powers: tuple[int, ...]) -> FloatArray:
    """``T`` with ``raw_coefficients = T @ u_coefficients`` for consecutive powers 0..d."""
    degree = len(powers) - 1
    if powers != tuple(range(degree + 1)):
        raise ValueError(f"powers must be consecutive from 0, got {powers}")
    transform = np.zeros((degree + 1, degree + 1), dtype=np.float64)
    inv_scale = 1.0 / scale
    with np.errstate(over="ignore", invalid="ignore"):
        for raw_power in range(degree + 1):
            for u_power in range(raw_power, degree + 1):
                transform[raw_power, u_power] = (
                    math.comb(u_power, raw_power)
                    * (-center * inv_scale) ** (u_power - raw_power)
                    * inv_scale**raw_power
                )
    return np.asarray(transform, dtype=np.float64)
