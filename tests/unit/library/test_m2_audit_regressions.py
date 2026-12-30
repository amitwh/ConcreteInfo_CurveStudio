"""Regression checks for the M2 model-catalogue audit (2026-12-22).

Each test pins one finding from ``docs/audit/2026-12-22-maths/M2.md``: a curve's shape,
an example that must show the behaviour its description names, or a metadata statement
that a fitter reads as the meaning of a parameter. The catalogue machinery cannot catch
these because it only checks expressions against themselves and metadata for presence.
"""

import math

import numpy as np
import pytest

from curvestudio.models import ModelSpec
from curvestudio_models import catalogue
from curvestudio_models.equivalence import KNOWN_EQUIVALENCES

pytestmark = pytest.mark.real_plugins

BY_ID: dict[str, ModelSpec] = {m.id: m for m in catalogue()}


def _param(model_id: str, name: str) -> str:
    return next(p.description for p in BY_ID[model_id].parameters if p.name == name)


def _ranges(model_id: str) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    spec = BY_ID[model_id]
    assert spec.example is not None
    low, high = spec.example.x_range
    x = np.linspace(low, high, 4001)
    params = dict(spec.example.params)
    return x, spec.evaluate(x, **params), params


# -- M2-01: the power-law peak is smooth and b = 2 is a Lorentzian -------------------------


def test_power_law_peak_is_smooth_at_its_apex() -> None:
    spec = BY_ID["peak_power_tail"]
    params = {"a": 3.0, "mu": 0.5, "w": 1.2, "b": 2.5}
    h = 1e-5
    top = float(spec.evaluate(np.array([params["mu"]]), **params)[0])
    left = float(spec.evaluate(np.array([params["mu"] - h]), **params)[0])
    right = float(spec.evaluate(np.array([params["mu"] + h]), **params)[0])
    assert abs((top - left) / h) < 1e-3
    assert abs((right - top) / h) < 1e-3


def test_power_law_peak_at_b_two_is_a_lorentzian_and_its_width_is_documented() -> None:
    spec = BY_ID["peak_power_tail"]
    a, mu, w, b = 3.0, 0.5, 1.2, 2.0
    x = np.array([mu - 2.0, mu, mu + 1.7])
    lorentzian = a / (1.0 + ((x - mu) / w) ** 2)
    np.testing.assert_allclose(
        spec.evaluate(x, a=a, mu=mu, w=w, b=b), lorentzian, rtol=1e-12, atol=1e-12
    )
    hwhm = w * math.sqrt(2.0 ** (2.0 / b) - 1.0)
    at_hwhm = float(spec.evaluate(np.array([mu + hwhm]), a=a, mu=mu, w=w, b=b)[0])
    assert at_hwhm == pytest.approx(a / 2.0, rel=1e-12)
    text = _param("peak_power_tail", "w")
    assert "sqrt(2**(2/b)-1)" in text
    assumptions = spec.assumptions.lower()
    assert "lorentzian" in assumptions and "smooth" in assumptions


def test_power_law_peak_declares_its_equivalence_to_pearson_vii() -> None:
    # a*(1+u**2)**(-b/2) is Pearson VII with nu = b/2, g = w.
    x = np.linspace(-3.0, 4.0, 25)
    params = {"a": 3.0, "mu": 0.5, "w": 1.2, "b": 2.5}
    power_tail = BY_ID["peak_power_tail"].evaluate(x, **params)
    pearson = BY_ID["peak_pearson_vii"].evaluate(
        x, a=params["a"], mu=params["mu"], g=params["w"], nu=params["b"] / 2.0
    )
    np.testing.assert_allclose(power_tail, pearson, rtol=1e-12, atol=1e-12)
    assert frozenset({"peak_power_tail", "peak_pearson_vii"}) in KNOWN_EQUIVALENCES


# -- M2-02: 5PL `e` is not the EC50 --------------------------------------------------------


def test_5pl_ec50_and_inflection_follow_the_documented_formulae() -> None:
    spec = BY_ID["dose_response_5pl"]
    assert spec.example is not None
    p = dict(spec.example.params)
    ec50 = p["e"] * (2.0 ** (1.0 / p["f"]) - 1.0) ** (1.0 / p["b"])
    midpoint = (p["c"] + p["d"]) / 2.0
    value = float(spec.evaluate(np.array([ec50]), **p)[0])
    assert value == pytest.approx(midpoint, rel=1e-12)
    inflection = p["e"] * p["f"] ** (-1.0 / p["b"])
    # The inflection is where the slope in log x is steepest.
    grid = np.geomspace(inflection / 2.0, inflection * 2.0, 20001)
    slope = np.diff(spec.evaluate(grid, **p)) / np.diff(np.log(grid))
    assert float(grid[np.argmax(np.abs(slope))]) == pytest.approx(inflection, rel=1e-2)
    description = _param("dose_response_5pl", "e")
    assert "c + (d - c)/2**f" in description
    assert "e*(2**(1/f)-1)**(1/b)" in description
    assert "e*f**(-1/b)" in description
    assert "inflection point (ED50/EC50)" not in description


# -- M2-03: Langmuir-Hinshelwood is monotone two-site -------------------------------------


def test_langmuir_hinshelwood_is_monotone_with_the_two_site_plateau() -> None:
    _x, y, p = _ranges("kinetics_langmuir_hinshelwood_bimolecular")
    assert np.all(np.diff(y) > 0.0)
    plateau = p["a"] / (p["b"] * (p["b"] + p["d"]))
    far = float(
        BY_ID["kinetics_langmuir_hinshelwood_bimolecular"].evaluate(np.array([1e6]), **p)[0]
    )
    assert far == pytest.approx(plateau, rel=1e-4)
    spec = BY_ID["kinetics_langmuir_hinshelwood_bimolecular"]
    text = (spec.description + " " + spec.assumptions).lower()
    assert "different site types" in text
    assert "plateau" in text
    assert "maximum and falls" not in text
    assert "compete for the same sites" not in text


# -- M2-05: EMG closed form is finite in the left flank --------------------------------------


def _emg_old(x: np.ndarray, *, a: float, mu: float, sigma: float, tau: float) -> np.ndarray:
    """The ERF/ERFC closed form the model shipped before M2-05; its NaN regions are the bug."""
    import math

    import scipy.special as sps

    with np.errstate(all="ignore"):
        exponent = -(x - mu) / tau + sigma**2 / (2.0 * tau**2)
        u = (mu + sigma**2 / tau - x) / (math.sqrt(2.0) * sigma)
        return a / (2.0 * tau) * np.exp(exponent) * sps.erfc(u)


def _emg_reference(x: np.ndarray, *, a: float, mu: float, sigma: float, tau: float) -> np.ndarray:
    """Stable reference: reject the overflowing exponential in the left tail via erfcx."""
    import math

    import scipy.special as sps

    with np.errstate(all="ignore"):
        exponent = -(x - mu) / tau + sigma**2 / (2.0 * tau**2)
        u = (mu + sigma**2 / tau - x) / (math.sqrt(2.0) * sigma)
        return a / (2.0 * tau) * np.exp(exponent - u**2) * sps.erfcx(u)


def test_emg_uses_erfcx_and_documents_its_full_domain() -> None:
    spec = BY_ID["peak_emg"]
    assert "erfcx" in spec.expression
    text = spec.assumptions.lower()
    assert "above about 30" not in text
    assert "no longer finite" not in text
    assert "longer right-hand tail" in text


def test_emg_matches_the_old_form_where_it_was_finite() -> None:
    spec = BY_ID["peak_emg"]
    params = {"a": 2.0, "mu": 0.5, "sigma": 0.7, "tau": 0.6}
    x = np.linspace(-2.0, 4.0, 1201)
    old = _emg_old(x, **params)
    assert np.isfinite(old).all()
    np.testing.assert_allclose(spec.evaluate(x, **params), old, rtol=1e-12, atol=0.0)
    # A far right-flank point where the old form is still finite must stay finite.
    right = np.array([100.0])
    fresh = spec.evaluate(right, a=1.0, mu=0.0, sigma=1.0, tau=1.0)
    assert np.isfinite(fresh).all()
    np.testing.assert_allclose(
        fresh, _emg_old(right, a=1.0, mu=0.0, sigma=1.0, tau=1.0), rtol=1e-12
    )


@pytest.mark.parametrize(("ratio", "offset"), [(35.0, -3.0), (37.0, -1.0), (40.0, -5.0)])
def test_emg_is_finite_and_correct_where_the_old_form_returned_nan(
    ratio: float, offset: float
) -> None:
    spec = BY_ID["peak_emg"]
    sigma = 1.0
    params = {"a": 1.0, "mu": 0.0, "sigma": sigma, "tau": sigma / ratio}
    x = np.array([params["mu"] + offset * sigma])
    old = _emg_old(x, **params)
    assert not np.isfinite(old).all()  # the old closed form overflowed here
    got = spec.evaluate(x, **params)
    reference = _emg_reference(x, **params)
    assert np.isfinite(got).all() and np.isfinite(reference).all()
    assert float(got[0]) > 0.0
    np.testing.assert_allclose(got, reference, rtol=1e-12, atol=0.0)


# -- M2-06: Haldane km is not the half-maximum concentration ------------------------------


def test_haldane_km_description_and_rate_at_km() -> None:
    spec = BY_ID["kinetics_haldane_substrate_inhibition"]
    description = _param("kinetics_haldane_substrate_inhibition", "km")
    assert "vmax/(2 + km/ki)" in description
    assert "half-maximum rate" not in description
    p = {"vmax": 10.0, "km": 2.0, "ki": 50.0}
    at_km = float(spec.evaluate(np.array([p["km"]]), **p)[0])
    assert at_km == pytest.approx(p["vmax"] / (2.0 + p["km"] / p["ki"]), rel=1e-12)


# -- M2-07: parabolic constant is half the Deal-Grove constant ---------------------------


def test_parabolic_rate_constant_is_documented_as_half_the_deal_grove_constant() -> None:
    description = _param("kinetics_parabolic_oxidation", "b")
    assert "half" in description.lower()
    assert "Deal-Grove" in description
    x = np.array([0.0, 4.0, 10.0])
    parabolic = BY_ID["kinetics_parabolic_oxidation"].evaluate(x, b=0.02, tau=1.0)
    deal_grove = BY_ID["kinetics_deal_grove_oxidation"].evaluate(x, A=0.0, B=0.02, tau=1.0)
    np.testing.assert_allclose(parabolic, math.sqrt(2.0) * deal_grove, rtol=1e-12)


# -- M2-08: citations ----------------------------------------------------------------------


def test_corrected_citations_are_shipped() -> None:
    all_refs = " ".join(ref for spec in catalogue() for ref in spec.references)
    assert "Chemical Reaction Kinetics" not in all_refs
    assert "Chemical Reaction Engineering: An Introduction to the Design of Chemical Reactors" in (
        all_refs
    )
    assert "Naulaeva" not in all_refs
    assert "Nagaev I., Tikhonov P." in all_refs
    assert "(1913) A Course of Modern Analysis" not in all_refs
    assert "(1915) A Course of Modern Analysis" in all_refs
    assert "Theory of oxidation of metals" not in all_refs
    assert "Theory of the oxidation of metals" in all_refs


# -- M2-09: hormesis examples show the described stimulation ------------------------------


@pytest.mark.parametrize("model_id", ["dose_response_cedergreen", "dose_response_brain_cousens"])
def test_hormesis_example_shows_a_peak_above_the_zero_dose_response(model_id: str) -> None:
    x, y, p = _ranges(model_id)
    peak = float(y.max())
    assert peak > p["d"] * 1.02, (model_id, peak, p["d"])
    low, high = BY_ID[model_id].example.x_range
    assert low < float(x[np.argmax(y)]) < high


# -- M2-10: Gaussian sums have a zero baseline -------------------------------------------


@pytest.mark.parametrize("model_id", ["peak_two_gaussian", "peak_three_gaussian"])
def test_gaussian_sums_document_their_zero_baseline(model_id: str) -> None:
    spec = BY_ID[model_id]
    assert "zero baseline" in spec.description.lower()
    assert "no baseline parameter" in spec.description.lower()
    assert "common baseline" not in spec.description.lower()
    assert "same baseline" not in spec.assumptions.lower()


# -- M2-04: the two false equivalences are not declared ----------------------------------


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("kinetics_bateman_product", "chapman_richards"),
        ("peak_gaussian_offset", "weibull_growth"),
    ],
)
def test_false_equivalences_from_the_audit_are_absent(first: str, second: str) -> None:
    assert frozenset({first, second}) not in KNOWN_EQUIVALENCES
