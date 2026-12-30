"""The displayed/copied equation must evaluate the same way in a spreadsheet.

Excel (and the spreadsheet convention generally) binds unary minus tighter than ``^``:
``-x^2`` is ``(-x)^2`` there, while Python, SymPy and mathematical notation read it as
``-(x^2)``. ``format_equation`` must print a power under a unary minus unambiguously. This
module evaluates the formatted equations of all 199 registered models with an explicit
Excel-precedence parser and compares them with each model's own curve.
"""

import ast
import re
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.special as sp

from curvestudio.expressions.special import voigt_value
from curvestudio.models import ModelSpec, format_equation
from curvestudio.models.starter import STARTER_MODELS
from curvestudio_engineering import catalogue as engineering_catalogue
from curvestudio_models import catalogue

pytestmark = pytest.mark.real_plugins

_TOKENS = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<name>[A-Za-z_][A-Za-z0-9_]*)"
    r"|(?P<op>[+\-*/^(),]))"
)

_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "exp": np.exp,
    "log": np.log,
    "ln": np.log,
    "log10": np.log10,
    "sqrt": np.sqrt,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "erf": sp.erf,
    "erfc": sp.erfc,
    "erfcx": sp.erfcx,
    "Abs": np.abs,
    "abs": np.abs,
    "pow": np.power,
    "min": np.minimum,
    "max": np.maximum,
    "atan2": np.arctan2,
    "voigt": voigt_value,
}

_FLAGGED = {
    "distribution_lognormal",
    "distribution_weibull",
    "distribution_rayleigh",
    "distribution_maxwell_boltzmann",
    "distribution_normal",
    "dose_response_weibull1_3",
    "stretched_exponential",
    "stretched_exponential_offset",
    "weibull_growth",
    "peak_gaussian_offset",
    "peak_skew_normal",
    "peak_split_gaussian",
    "peak_two_gaussian",
    "peak_three_gaussian",
    "weibull_cdf3",
    "frechet_cdf",
    "gaussian",
    "engineering_cementitious_hydration_heat",
    "engineering_properties_slump_dosage",
}


def _tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    pos = 0
    while pos < len(text):
        match = _TOKENS.match(text, pos)
        if match is None:
            if text[pos:].strip() == "":
                break
            raise ValueError(f"cannot tokenise {text[pos:]!r}")
        tokens.append(match.group("number") or match.group("name") or match.group("op"))
        pos = match.end()
    return tokens


class _ExcelParser:
    """Recursive-descent evaluator with Excel operator precedence (unary minus > ^)."""

    def __init__(self, tokens: list[str], x: np.ndarray) -> None:
        self._tokens = tokens
        self._pos = 0
        self._x = x

    def parse(self) -> np.ndarray:
        value = self._expression()
        if self._peek() is not None:
            raise ValueError(f"unexpected token {self._peek()!r}")
        return np.asarray(value, dtype=np.float64)

    def _peek(self) -> str | None:
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise ValueError("unexpected end of expression")
        self._pos += 1
        return token

    def _expect(self, expected: str) -> None:
        token = self._take()
        if token != expected:
            raise ValueError(f"expected {expected!r}, got {token!r}")

    def _expression(self) -> Any:
        value = self._term()
        while self._peek() in ("+", "-"):
            operator = self._take()
            right = self._term()
            value = np.add(value, right) if operator == "+" else np.subtract(value, right)
        return value

    def _term(self) -> Any:
        value = self._power()
        while self._peek() in ("*", "/"):
            operator = self._take()
            right = self._power()
            value = np.multiply(value, right) if operator == "*" else np.divide(value, right)
        return value

    def _power(self) -> Any:
        value = self._unary()
        while self._peek() == "^":
            self._take()
            value = np.power(value, self._unary())
        return value

    def _unary(self) -> Any:
        token = self._peek()
        if token == "+":
            self._take()
            return self._unary()
        if token == "-":
            self._take()
            return np.negative(self._unary())
        return self._primary()

    def _primary(self) -> Any:
        token = self._take()
        if token == "(":
            value = self._expression()
            self._expect(")")
            return value
        if token[0].isdigit() or token.startswith("."):
            return float(token)
        if token == "x":
            return self._x
        if token == "pi":
            return np.pi
        if token == "E":
            return np.e
        if token in _FUNCTIONS:
            self._expect("(")
            arguments: list[Any] = []
            if self._peek() != ")":
                arguments.append(self._expression())
                while self._peek() == ",":
                    self._take()
                    arguments.append(self._expression())
            self._expect(")")
            return _FUNCTIONS[token](*arguments)
        raise ValueError(f"unknown name {token!r}")


def _excel_eval(text: str, x: np.ndarray) -> np.ndarray:
    return _ExcelParser(_tokenize(text), x).parse()


def _minus_on_power(text: str) -> bool:
    rhs = text.split("=", 1)[1].strip()
    tree = ast.parse(rhs, mode="eval")
    return any(
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.BinOp)
        and isinstance(node.operand.op, ast.Pow)
        for node in ast.walk(tree)
    )


def _all_models() -> tuple[ModelSpec, ...]:
    return (*catalogue(), *STARTER_MODELS, *engineering_catalogue())


def test_the_flagged_models_are_the_nineteen_with_a_minus_on_a_power() -> None:
    found = set()
    for spec in _all_models():
        if spec.example is None:
            continue
        params = {p.name: float(spec.example.params[p.name]) for p in spec.parameters}
        if _minus_on_power(spec.equation_text(params)):
            found.add(spec.id)
    assert found == _FLAGGED


def test_every_catalogue_equation_evaluates_identically_with_excel_precedence() -> None:
    models = _all_models()
    assert len(models) == 199
    checked = 0
    for spec in models:
        if spec.example is None:
            continue
        params = {p.name: float(spec.example.params[p.name]) for p in spec.parameters}
        shown = spec.equation_text(params)
        formatted = format_equation(shown)
        rhs = formatted.split("=", 1)[1].strip()
        x, want = spec.example_data()
        with np.errstate(all="ignore"):
            got = _excel_eval(rhs, x)
        finite = np.isfinite(got) & np.isfinite(want)
        assert finite.any(), spec.id
        scale = max(float(np.max(np.abs(want[finite]))), 1.0)
        np.testing.assert_allclose(
            got[finite],
            want[finite],
            rtol=1e-4,
            atol=1e-6 * scale,
            err_msg=f"{spec.id}: {formatted}",
        )
        checked += 1
    assert checked == 199
