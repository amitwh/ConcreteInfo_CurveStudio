"""No two models are secretly the same curve unless that is declared.

The check is global: every model against every other model with the same or one more/less
parameter (whatever the package or category), in both directions, because a reparametrisation
of one model may fit the curve of another only one way round. Each candidate pair first passes
a cheap example-curve screen; a surviving pair is then judged on three seeded *generic* curves
drawn from the source model's own parameters and example x-range, so a shipped example that
happens to sit at a special parameter value cannot certify a duplicate (F3M-02). Exact
reproduction means a fit leaving at most 1e-12 of the total variance unexplained.

A pair is *declared* when it is in ``KNOWN_EQUIVALENCES`` (an ``EQUIVALENT_PAIRS`` entry of a
library or engineering family module, or a cross-family pair) or one model lists the other as
an alias. Declared pairs naming a model that does not exist yet are ignored until it does.

To keep the slow test bounded, the candidate pairs share an expression *signature*: the set
of function families used after folding identities that can relate two forms (``erfc`` with
``erf``, ``ln``/``log10`` with ``log``, hyperbolic with ``exp``, ``sqrt`` and constant powers
into algebraic, ``Abs`` with ``min``/``max``, and a parameter raised to the variable as
``exp``). Two models whose signatures differ cannot be the same curve family here; every
declared equivalence is checked to share a signature, which keeps the screen honest.
"""

import ast
import hashlib
import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from curvestudio.data import XY
from curvestudio.fitting import FitConfig, FitStatus, fit
from curvestudio.models import ModelSpec
from curvestudio.models.starter import STARTER_MODELS
from curvestudio_engineering import catalogue as engineering_catalogue
from curvestudio_engineering import equivalent_pairs
from curvestudio_models import catalogue
from curvestudio_models.equivalence import KNOWN_EQUIVALENCES

pytestmark = [pytest.mark.slow, pytest.mark.real_plugins]

ALL_MODELS: tuple[ModelSpec, ...] = (
    *catalogue(),
    *STARTER_MODELS,
    *engineering_catalogue(),
)
BY_ID: dict[str, ModelSpec] = {m.id: m for m in ALL_MODELS}
DECLARED: frozenset[frozenset[str]] = KNOWN_EQUIVALENCES | {
    frozenset(pair) for pair in equivalent_pairs()
}

GENERIC_SETS = 3
"""Seeded generic curves drawn from each source model (3-5, F3M-02)."""
GENERIC_POINTS = 80
"""Points per generic curve."""
EXACT = 1e-12
"""A fit leaving at most this fraction of the total variance unexplained is exact."""
PROMISING = 1e-4
"""A first single-start fit below this fraction earns the multistart confirmation."""

SCREEN_POINTS = 6
"""Points of the cheap example-curve screen (a necessary condition for a duplicate)."""
SCREEN_MAX_NFEV = 20
"""Evaluation cap of the screen fit."""
SCREEN_EXACT = 1e-8
"""Relative SSE a screen fit must reach to send the pair on to the generic check."""

SCREEN_WORKERS = min(8, os.cpu_count() or 1)
"""Processes for the screen; the fitter is CPU-bound, so the test is parallel on POSIX."""


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_numeric(node: ast.AST, names: set[str]) -> bool:
    """True when ``node`` contains only numbers, never a variable or parameter."""
    return not (_names(node) & names)


def _expression_signature(spec: ModelSpec) -> frozenset[str]:
    """Function-family signature used to bound the candidate pairs (see module docstring)."""
    variables = set(spec.variables)
    names = variables | {p.name for p in spec.parameters}
    tree = ast.parse(spec.expression, mode="eval").body
    features: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = node.func.id
            if function == "exp":
                features.add("exp")
            elif function in {"log", "ln", "log10"}:
                features.add("power")
            elif function in {"tanh", "sinh", "cosh"}:
                features.add("exp")
            elif function in {"sin", "cos", "tan"}:
                features.add("trig")
            elif function in {"asin", "acos", "atan"}:
                features.add("atan")
            elif function in {"erf", "erfc"}:
                features.add("erf")
            elif function in {"abs", "Abs", "min", "max"}:
                features.add("minmax")
            elif function == "atan2":
                features.add("atan2")
            elif function == "voigt":
                features.add("voigt")
            elif function == "pow" and len(node.args) == 2:
                base, exponent = node.args
                if _is_numeric(exponent, names):
                    continue
                if _names(exponent) & variables:
                    features.add("power" if _names(base) & variables else "exp")
                else:
                    features.add("power")
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            base, exponent = node.left, node.right
            if _is_numeric(exponent, names):
                continue
            if _names(exponent) & variables:
                features.add("power" if _names(base) & variables else "exp")
            else:
                features.add("power")
    return frozenset(features)


def _moderate_params(spec: ModelSpec, rng: np.random.Generator) -> dict[str, float]:
    """Generic in-bounds parameters, within about half a decade of the example values."""
    out: dict[str, float] = {}
    for parameter in spec.parameters:
        example = float(spec.example.params.get(parameter.name, 1.0) or 1.0)
        low, high = float(parameter.lower), float(parameter.upper)
        if math.isfinite(low) and math.isfinite(high):
            value = low + (high - low) * rng.uniform(0.12, 0.88) if high > low else low
        elif math.isfinite(low):
            value = low + (abs(example) or 1.0) * 10.0 ** rng.uniform(-0.7, 0.7)
        elif math.isfinite(high):
            value = high - (abs(example) or 1.0) * 10.0 ** rng.uniform(-0.7, 0.7)
        else:
            sign = math.copysign(1.0, example) if example else rng.choice([-1.0, 1.0])
            value = sign * (abs(example) or 1.0) * 10.0 ** rng.uniform(-0.7, 0.7)
        out[parameter.name] = float(min(max(value, low), high))
    return out


def _sample_curve(
    source: ModelSpec,
    target: ModelSpec,
    rng: np.random.Generator,
    positive_only: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """A finite, non-constant, unit-scaled generic curve of ``source`` accepted by ``target``."""
    if source.example is None:
        return None
    low, high = (float(v) for v in source.example.x_range)
    if low > 0.0:
        x = np.geomspace(low * 1.02, high * 0.98, GENERIC_POINTS)
    elif positive_only or high <= 0.0:
        return None
    else:
        x = np.linspace(low, high, GENERIC_POINTS)[2:-2]
        if not (x > 0.0).any():
            return None
    for _ in range(60):
        params = _moderate_params(source, rng)
        with np.errstate(all="ignore"):
            y = np.asarray(source.evaluate(x, **params), dtype=np.float64)
        if not np.isfinite(y).all():
            continue
        scale = float(np.max(np.abs(y)))
        if scale == 0.0 or np.ptp(y) <= 1e-6 * max(1.0, scale):
            continue
        y = y / scale
        if target.applicability(x, y):
            continue
        return x, y
    return None


def _generic_data(
    source: ModelSpec, target: ModelSpec, rng: np.random.Generator
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    for positive_only in (False, True):
        data = _sample_curve(source, target, rng, positive_only)
        if data is not None:
            return data
    return None


def _seed(source_id: str, target_id: str, index: int) -> int:
    digest = hashlib.sha256(f"{source_id}|{target_id}|{index}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def _sse(result: Any, expected: int) -> float:
    residuals = np.asarray(result.residuals, dtype=np.float64)
    if residuals.shape != (expected,) or not np.isfinite(residuals).all():
        return math.inf
    return float(np.sum(np.square(residuals)))


def _fits_exactly(
    target: ModelSpec, x: NDArray[np.float64], y: NDArray[np.float64], seed: int
) -> bool:
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst == 0.0:
        return False
    if target.applicability(x, y):
        return False
    data = XY(
        x=x,
        y=y,
        weights=None,
        x_name="x",
        y_name="y",
        fingerprint=f"eq:{target.id}:{seed}",
    )
    first = fit(target, data, FitConfig(n_starts=1, seed=seed))
    sse = _sse(first, x.size)
    if sse <= EXACT * sst:
        return True
    if first.status is not FitStatus.CONVERGED or sse > PROMISING * sst:
        return False
    retry = fit(target, data, FitConfig(n_starts=6, seed=seed))
    return _sse(retry, x.size) <= EXACT * sst


def reproduces(source: ModelSpec, target: ModelSpec) -> bool:
    """True when ``target`` reproduces every one of three seeded generic curves of ``source``."""
    for index in range(GENERIC_SETS):
        rng = np.random.default_rng(_seed(source.id, target.id, index))
        data = _generic_data(source, target, rng)
        if data is None:
            return False
        x, y = data
        if not _fits_exactly(target, x, y, _seed(source.id, target.id, index + 1000)):
            return False
    return True


def _declared(a: ModelSpec, b: ModelSpec) -> bool:
    return (
        frozenset({a.id, b.id}) in DECLARED
        or b.id in a.aliases
        or a.id in b.aliases
        or bool(set(a.aliases) & set(b.aliases))
    )


def _screen_direction(source: ModelSpec, target: ModelSpec) -> bool | None:
    """Screen one direction: True (promising), False (converged but refused), None (unknown)."""
    if source.example is None:
        return None
    x_full, _ = source.example_data()
    indices = np.linspace(0, len(x_full) - 1, SCREEN_POINTS).astype(int)
    x = x_full[indices]
    y = source.evaluate(x, **source.example.params)
    if not np.isfinite(y).all():
        return None
    scale = float(np.max(np.abs(y))) or 1.0
    y = y / scale
    sst = float(np.sum((y - np.mean(y)) ** 2))
    if sst == 0.0 or target.applicability(x, y):
        return None
    data = XY(
        x=x,
        y=y,
        weights=None,
        x_name="x",
        y_name="y",
        fingerprint=f"screen:{source.id}:{target.id}",
    )
    result = fit(target, data, FitConfig(n_starts=1, seed=0, max_nfev=SCREEN_MAX_NFEV))
    if _sse(result, x.size) <= SCREEN_EXACT * sst:
        return True
    return None if result.status is not FitStatus.CONVERGED else False


def _screen_pair(pair: tuple[str, str]) -> bool:
    """Cheap necessary screen for a mutual duplicate (a converged refusal ends the pair)."""
    first = BY_ID[pair[0]]
    second = BY_ID[pair[1]]
    for source, target in ((first, second), (second, first)):
        verdict = _screen_direction(source, target)
        if verdict is True:
            return True
        if verdict is False:
            return False
    return False


def _candidate_pairs() -> list[tuple[str, str]]:
    """Unordered pairs with equal or one-off parameter counts and the same signature."""
    signatures = {m.id: _expression_signature(m) for m in ALL_MODELS}
    ordered = sorted(ALL_MODELS, key=lambda m: m.id)
    return [
        (a.id, b.id)
        for a, b in combinations(ordered, 2)
        if abs(len(a.parameters) - len(b.parameters)) <= 1 and signatures[a.id] == signatures[b.id]
    ]


def _screened(candidates: list[tuple[str, str]]) -> list[tuple[str, str, bool]]:
    if SCREEN_WORKERS > 1 and "fork" in multiprocessing.get_all_start_methods():
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=SCREEN_WORKERS, mp_context=context) as pool:
            passed = list(pool.map(_screen_pair, candidates, chunksize=40))
    else:
        passed = [_screen_pair(pair) for pair in candidates]
    return [(first, second, ok) for (first, second), ok in zip(candidates, passed, strict=True)]


def test_no_two_models_are_the_same_curve() -> None:
    candidates = _candidate_pairs()
    undeclared: set[str] = set()
    for first_id, second_id, promising in _screened(candidates):
        if not promising:
            continue
        first, second = BY_ID[first_id], BY_ID[second_id]
        if _declared(first, second):
            continue
        if reproduces(first, second) and reproduces(second, first):
            undeclared.add(" == ".join(sorted((first_id, second_id))))
    assert not undeclared, (
        "these pairs are the same curve; merge them with aliases or declare them in the "
        f"EQUIVALENT_PAIRS of a family module: {sorted(undeclared)}"
    )


def test_declared_equivalences_share_the_screen_signature() -> None:
    mismatched = sorted(
        f"{first} == {second}"
        for first, second in (tuple(sorted(pair)) for pair in DECLARED if pair <= BY_ID.keys())
        if _expression_signature(BY_ID[first]) != _expression_signature(BY_ID[second])
    )
    assert not mismatched, (
        "these declared equivalences are hidden by the expression-signature screen; extend "
        f"the signature normalisation: {mismatched}"
    )


def test_known_equivalences_that_name_existing_models_are_real() -> None:
    present = [tuple(sorted(pair)) for pair in DECLARED if pair <= BY_ID.keys()]
    assert ("michaelis_menten", "rational_x_over_linear") in present
    for first, second in present:
        assert reproduces(BY_ID[first], BY_ID[second]) or reproduces(BY_ID[second], BY_ID[first]), (
            f"{first} and {second} are declared equivalent but no generic fit reproduces one "
            "by the other"
        )


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("kinetics_bateman_product", "chapman_richards"),
        ("distribution_weibull", "tc3_exp_ln_sqr"),
        ("harmonic_sine_offset", "harmonic_fourier_first_free_frequency"),
        ("peak_gaussian_offset", "weibull_growth"),
    ],
)
def test_false_equivalence_pairs_are_not_declared(first: str, second: str) -> None:
    assert frozenset({first, second}) not in DECLARED
