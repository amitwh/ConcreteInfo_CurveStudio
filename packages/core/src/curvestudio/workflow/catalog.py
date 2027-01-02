"""The model catalogue: registered models plus the polynomial family, as plain data."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from curvestudio.workflow import catalogue_cache
from curvestudio.workflow.errors import WorkflowError

if TYPE_CHECKING:
    from curvestudio.models import ModelSpec

POLYNOMIAL_ID = "polynomial"


class ParameterInfo(BaseModel):
    """A model parameter; ``None`` bounds mean unbounded on that side."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    unit: str
    lower: float | None
    upper: float | None


class ModelInfo(BaseModel):
    """What a UI needs to offer a model: identity, equation and parameters."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    category: str
    equation: str
    latex: str
    parameters: tuple[ParameterInfo, ...]
    variables: tuple[str, ...]
    references: tuple[str, ...]
    assumptions: str
    is_family: bool


_POLYNOMIAL_CACHE: ModelInfo | None = None


def _polynomial_info() -> ModelInfo:
    global _POLYNOMIAL_CACHE
    if _POLYNOMIAL_CACHE is None:
        from curvestudio.workflow.spec import MAX_POLYNOMIAL_DEGREE

        _POLYNOMIAL_CACHE = ModelInfo(
            id=POLYNOMIAL_ID,
            name="Polynomial",
            category="polynomial",
            equation="y = b0 + b1*x + ... + bn*x**n",
            latex=r"y = b_0 + b_1 x + \dots + b_n x^n",
            parameters=(
                ParameterInfo(
                    name="b0",
                    description="Intercept (constant term)",
                    unit="",
                    lower=None,
                    upper=None,
                ),
                ParameterInfo(
                    name="b1",
                    description="Coefficient of x",
                    unit="",
                    lower=None,
                    upper=None,
                ),
                ParameterInfo(
                    name="bn",
                    description="Coefficient of x**n, where n is the chosen degree",
                    unit="",
                    lower=None,
                    upper=None,
                ),
            ),
            variables=("x",),
            references=(),
            assumptions=(
                f"Degree n is chosen by the caller (1 to {MAX_POLYNOMIAL_DEGREE}); fitted by "
                "linear least squares. High degrees are ill-conditioned and extrapolate badly."
            ),
            is_family=True,
        )
    return _POLYNOMIAL_CACHE


def _finite_or_none(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _info(spec: ModelSpec, *, render_latex: bool = True) -> ModelInfo:
    return ModelInfo(
        id=spec.id,
        name=spec.name,
        category=spec.category,
        equation=f"y = {spec.expression}",
        # The LaTeX rendering is a SymPy compile per model (~1.9 s over the catalogue).
        # Surfaces that never show it (the desktop's pickers) ask for the plain variant.
        latex=spec.latex() if render_latex else "",
        parameters=tuple(
            ParameterInfo(
                name=p.name,
                description=p.description,
                unit=p.unit,
                lower=_finite_or_none(p.lower),
                upper=_finite_or_none(p.upper),
            )
            for p in spec.parameters
        ),
        variables=spec.variables,
        references=spec.references,
        assumptions=spec.assumptions,
        is_family=False,
    )


def list_models(*, render_latex: bool = True) -> list[ModelInfo]:
    """Every registered model and the polynomial family, sorted by category then name.

    Built on a miss, served from the per-user disk cache when the fingerprint matches:
    the catalogue depends on nothing but the contributing packages and their entry
    points (see :mod:`curvestudio.workflow.catalogue_cache`), so a repeat start-up skips
    the plugin registration and the per-model LaTeX work entirely. Any mismatch,
    corruption or failure rebuilds here and rewrites the cache.

    ``render_latex=False`` skips the per-model SymPy LaTeX compile and leaves ``latex``
    empty — for surfaces that never show it (the desktop's model pickers). The two
    variants have separate cache records and fingerprints, so a plain record can never be
    served to a caller that asked for the rendered one.
    """
    return catalogue_cache.catalogue(
        lambda: _build_catalogue(render_latex=render_latex), render_latex=render_latex
    )


def _build_catalogue(*, render_latex: bool = True) -> list[ModelInfo]:
    """The ordinary scan: load the plugins, describe every model, add the family."""
    from curvestudio.models import list_models as _registered_models

    infos = [_info(spec, render_latex=render_latex) for spec in _registered_models()]
    poly = _polynomial_info()
    infos.append(poly if render_latex else poly.model_copy(update={"latex": ""}))
    return sorted(infos, key=lambda m: (m.category, m.name, m.id))


def get_model(model_id: str) -> ModelInfo:
    """One catalogue entry by id (``"polynomial"`` for the family).

    Raises:
        WorkflowError: ``UNKNOWN_MODEL``, with near-miss suggestions when there are any.
    """
    if model_id == POLYNOMIAL_ID:
        return _polynomial_info()
    return _info(registered_spec(model_id))


def registered_spec(model_id: str) -> ModelSpec:
    """The registry's :class:`ModelSpec`, or ``WorkflowError("UNKNOWN_MODEL")``."""
    from curvestudio.models import get_model as _registered_model

    try:
        return _registered_model(model_id)
    except KeyError as exc:
        raise WorkflowError("UNKNOWN_MODEL", str(exc.args[0])) from exc
