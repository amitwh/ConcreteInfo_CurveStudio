"""Declarative model specification: one SymPy expression gives value, Jacobian and text.

Model authors write the right-hand side of ``y = f(x; parameters)`` as a string. The
string is untrusted input: :func:`curvestudio.expressions.validate_expression` checks it
against a strict grammar when the spec is built, and :func:`curvestudio.expressions.to_sympy`
builds the SymPy tree by walking the parsed syntax tree, so nothing is ever passed to ``eval``.
The (slow) SymPy compilation is deferred to first use; see :meth:`ModelSpec.compile`.
"""

import ast
import keyword
import math
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import sympy
from numpy.typing import NDArray

from curvestudio.expressions import RESERVED_NAMES, to_sympy, validate_expression
from curvestudio.expressions.special import NUMPY_CALLABLES

FloatArray = NDArray[np.float64]

_LAMBDIFY_MODULES: list[Any] = [NUMPY_CALLABLES, "scipy", "numpy"]
"""Namespaces for compiled expressions: our special functions, then SciPy, then NumPy."""

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_TOKEN = re.compile(rf"{_NUMBER}|[A-Za-z_][A-Za-z0-9_]*")
"""Numeric literals come first so the ``e`` of ``1e-3`` is never read as a name."""

_NATURAL_LOG = re.compile(r"(?<![A-Za-z0-9_])log(?=\s*\()")
"""``log(...)`` is the engine's natural logarithm; display it as ``ln(...)`` (not ``log10``)."""

_EQUATION_PREFIX = re.compile(r"^(\s*(?:y|f\(\s*x\s*\))\s*=\s*)")
_ARITHMETIC_ERRORS = (ZeroDivisionError, TypeError, OverflowError, FloatingPointError)


def _parenthesise_power_under_unary_minus(body: str) -> str:
    """Wrap every power that sits directly under a unary minus in parentheses.

    Python parses ``-(x-2)**2`` as ``-((x-2)**2)``, but Excel (and the spreadsheet
    convention) binds unary minus tighter than ``^`` and reads it as ``(-(x-2))**2``.
    Wrapping the power's own text — ``-((x-2)**2)`` — makes both readings agree.
    """
    try:
        tree = ast.parse(body, mode="eval")
    except SyntaxError, ValueError:
        return body
    spans: list[tuple[int, int]] = []
    stack: list[ast.AST] = [tree.body]
    while stack:
        node = stack.pop()
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.BinOp)
            and isinstance(node.operand.op, ast.Pow)
        ):
            start, end = node.operand.col_offset, node.operand.end_col_offset
            if start is not None and end is not None:
                spans.append((start, end))
        stack.extend(ast.iter_child_nodes(node))
    if not spans:
        return body
    events: list[tuple[int, int]] = []
    for start, end in spans:
        events.append((start, 1))  # open
        events.append((end, 0))  # close; closes sort before opens at the same offset
    events.sort()
    pieces: list[str] = []
    cursor = 0
    for position, opening in events:
        pieces.append(body[cursor:position])
        pieces.append("(" if opening else ")")
        cursor = position
    pieces.append(body[cursor:])
    return "".join(pieces)


def format_equation(text: str | None) -> str:
    """An equation as the reader should see it: a power is ``^``, not Python's ``**``.

    The engine keeps expressions in Python operator syntax, so a fitted polynomial reads
    ``x**2`` in storage. Display and copy use ``^``, and a power under a unary minus is
    parenthesised so the text evaluates the same in a spreadsheet as it does in Python
    (there unary minus binds tighter than ``^``). Scientific notation (``1e-05``) and a
    single ``*`` product are left untouched. ``None`` or an empty string renders as ``""``.
    """
    if not text:
        return ""
    match = _EQUATION_PREFIX.match(text)
    prefix = match.group(1) if match else ""
    body = text[len(prefix) :]
    formatted = _parenthesise_power_under_unary_minus(body)
    return prefix + formatted.replace("**", "^")


@dataclass(frozen=True)
class Parameter:
    """A fitted parameter: its name in the expression, documentation and bounds."""

    name: str
    description: str = ""
    unit: str = ""
    lower: float = -math.inf
    upper: float = math.inf


@dataclass(frozen=True)
class _Compiled:
    """SymPy expression plus its NumPy-callable value and per-parameter derivatives."""

    expr: Any
    value: Callable[..., Any]
    derivatives: tuple[Callable[..., Any], ...]


@dataclass(frozen=True)
class ModelExample:
    """A worked example: true parameter values and the x range to sample them on.

    The example drives noiseless parameter-recovery tests and gives documentation and the
    UI a realistic curve to show. ``n`` evenly spaced x values are used.

    The example is immutable and hashable (``params`` becomes a read-only mapping), so a
    ``ModelSpec`` holding one stays hashable.
    """

    params: Mapping[str, float]
    x_range: tuple[float, float]
    n: int = 60

    def __hash__(self) -> int:
        return hash((tuple(sorted(self.params.items())), self.x_range, self.n))

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", MappingProxyType(dict(sorted(self.params.items()))))
        low, high = self.x_range
        if not (math.isfinite(low) and math.isfinite(high) and low < high):
            raise ValueError(f"example x_range must be finite with low < high, got {self.x_range}")
        if self.n < 2:
            raise ValueError(f"example needs at least 2 points, got n={self.n}")
        if not all(math.isfinite(v) for v in self.params.values()):
            raise ValueError("example parameter values must be finite")


def _symbols_for(spec: ModelSpec) -> dict[str, sympy.Symbol]:
    """One real-valued symbol per variable and parameter name, keyed by name."""
    names = frozenset(spec.variables) | frozenset(p.name for p in spec.parameters)
    return {name: sympy.Symbol(name, real=True) for name in sorted(names)}


def _compile(spec: ModelSpec) -> _Compiled:
    symbols = _symbols_for(spec)
    expr = to_sympy(spec.expression, symbols)
    derivatives = tuple(sympy.diff(expr, symbols[p.name]) for p in spec.parameters)
    return _lambdified(spec, symbols, expr, derivatives)


def _lambdified(
    spec: ModelSpec,
    symbols: Mapping[str, sympy.Symbol],
    expr: sympy.Expr,
    derivatives: tuple[sympy.Expr, ...],
) -> _Compiled:
    """Compile a parsed expression and its parameter derivatives to NumPy callables.

    ``expr`` (and each derivative, one per parameter in order) is in terms of ``symbols``,
    the model's own names. lambdify compiles source that SymPy prints from the tree; that
    tree was built from the whitelist, so no user text is executed. Its namespace also
    contains one entry per argument name, which would shadow printed helper names (reduce,
    select, numpy, ...) if a user called a parameter that. The compiled copy therefore uses
    private argument names.
    """
    ordered = [*spec.variables, *(p.name for p in spec.parameters)]
    # Numbered in sorted-name order so SymPy orders terms exactly as it would for the user's
    # names (floating-point summation order, and so fitted digits, stay unchanged). The
    # numbering preserves the sorted order of the user's names, so renaming a derivative
    # tree gives exactly the tree differentiating the renamed expression would.
    private = {
        name: sympy.Symbol(f"_arg{i:04d}", real=True) for i, name in enumerate(sorted(ordered))
    }
    rename = {symbols[name]: private[name] for name in ordered}
    args = [private[name] for name in ordered]
    return _Compiled(
        expr=expr,
        value=sympy.lambdify(args, expr.xreplace(rename), modules=_LAMBDIFY_MODULES),
        derivatives=tuple(
            sympy.lambdify(args, derivative.xreplace(rename), modules=_LAMBDIFY_MODULES)
            for derivative in derivatives
        ),
    )


def _format_number(value: float, digits: int) -> str:
    text = f"{value:.{digits}g}"
    return f"({text})" if value < 0 else text


def _parameter_as_float(value: float) -> np.float64:
    """A parameter as NumPy's float64 (whose power gives NaN on an undefined real base)."""
    try:
        return np.float64(value)
    except OverflowError, TypeError, FloatingPointError:
        return np.float64(np.nan)


def _real_float_array(out: Any) -> FloatArray:
    """The output as float64, with any genuinely complex entry replaced by NaN."""
    array = np.asarray(out)
    if np.iscomplexobj(array):
        array = np.where(np.imag(array) == 0.0, np.real(array), np.nan)
    return np.asarray(array, dtype=np.float64)


@dataclass(frozen=True)
class ModelSpec:
    """A named, documented model ``y = expression(variables; parameters)``.

    The expression is checked against the grammar at construction (invalid or unsafe
    expressions raise ``ValueError`` there). Building the SymPy tree, the Jacobian and the
    NumPy callables is the expensive part, so it happens on first use (``evaluate``,
    ``jacobian``, ``latex``) or when :meth:`compile` is called; a catalogue of hundreds of
    specs therefore costs nothing at import. ``initial_guess`` is stored but never called
    here. For a single variable ``x`` is a 1-D array; with several variables it is a 2-D
    array whose columns follow ``variables``.

    ``aliases`` are other names of the same equation (for search), ``description`` is a
    one-sentence summary and ``example`` holds true parameters for a noiseless demo curve.
    """

    id: str
    name: str
    category: str
    expression: str
    parameters: tuple[Parameter, ...]
    initial_guess: Callable[[FloatArray, FloatArray], dict[str, float]]
    variables: tuple[str, ...] = ("x",)
    domain_check: Callable[[FloatArray, FloatArray], list[str]] | None = None
    references: tuple[str, ...] = ()
    assumptions: str = ""
    aliases: tuple[str, ...] = ()
    description: str = ""
    example: ModelExample | None = None
    _compiled: _Compiled | None = field(init=False, default=None, repr=False, compare=False)
    _compile_lock: Any = field(
        init=False, default_factory=threading.Lock, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise ValueError("model id must not be empty")
        if not self.parameters:
            raise ValueError(f"model {self.id!r} needs at least one parameter")
        if not self.variables:
            raise ValueError(f"model {self.id!r} needs at least one variable")
        names = [*self.variables, *(p.name for p in self.parameters)]
        for name in names:
            if not name.isidentifier() or keyword.iskeyword(name) or name.startswith("_"):
                raise ValueError(f"{name!r} is not a usable variable/parameter name")
            if name in RESERVED_NAMES:
                raise ValueError(f"{name!r} is reserved for a function or constant")
        if len(set(names)) != len(names):
            raise ValueError(f"variable and parameter names must be unique: {names}")
        for p in self.parameters:
            if not p.lower <= p.upper:
                raise ValueError(f"parameter {p.name!r} has lower bound above upper bound")
        validate_expression(self.expression, frozenset(names))
        self._validate_aliases()
        if self.example is not None:
            self._validate_example(self.example)

    def _validate_aliases(self) -> None:
        for alias in self.aliases:
            if not alias.strip():
                raise ValueError(f"model {self.id!r} has an empty alias")
        if len(set(self.aliases)) != len(self.aliases) or self.id in self.aliases:
            raise ValueError(f"model {self.id!r} has duplicate aliases: {list(self.aliases)}")

    def _validate_example(self, example: ModelExample) -> None:
        expected = {p.name for p in self.parameters}
        if set(example.params) != expected:
            raise ValueError(
                f"example of {self.id!r} must give exactly the parameters {sorted(expected)}; "
                f"got {sorted(example.params)}"
            )
        if len(self.variables) != 1:
            raise ValueError(f"example of {self.id!r}: only one-variable models can have one")

    # -- compilation ------------------------------------------------------------------

    def compile(self) -> None:
        """Build the SymPy expression, Jacobian and NumPy callables now (idempotent).

        Normally this happens on first use. Call it to surface an expression that passes the
        grammar but cannot be turned into a usable real-valued SymPy expression early.

        Raises:
            ValueError: the expression cannot be compiled (for example it is undefined for
                every real input, or SymPy cannot differentiate it).
        """
        self._ready()

    def _ready(self) -> _Compiled:
        compiled = self._compiled
        if compiled is not None:
            return compiled
        return self._install(lambda: _compile(self))

    def _install(self, build: Callable[[], _Compiled]) -> _Compiled:
        """Fill the compilation cache exactly once, thread-safely, with uniform errors."""
        with self._compile_lock:  # concurrent first uses compile exactly once
            if self._compiled is not None:
                return self._compiled
            try:
                compiled = build()
            except ValueError:
                raise
            except Exception as exc:  # SymPy raises many types; report them uniformly
                raise ValueError(
                    f"model {self.id!r}: expression {self.expression!r} cannot be compiled: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            object.__setattr__(self, "_compiled", compiled)
            return compiled

    def _adopt_compilation(
        self,
        symbols: Mapping[str, sympy.Symbol],
        expr: sympy.Expr,
        derivatives: tuple[sympy.Expr, ...],
    ) -> None:
        """Install a compilation the caller already paid for; lazy compile reuses it.

        The custom-equation builder differentiates the expression once for its derivative
        complexity cap and hands the trees over here (one derivative per parameter, in
        ``parameters`` order, in terms of ``symbols``), so the lazy path never recomputes
        them — differentiating the largest admissible expressions is the slowest step of
        a build.
        """
        self._install(lambda: _lambdified(self, symbols, expr, derivatives))

    # -- evaluation -------------------------------------------------------------------

    def _arguments(self, x: FloatArray, params: Mapping[str, float]) -> tuple[list[Any], int]:
        expected = {p.name for p in self.parameters}
        missing = sorted(expected - params.keys())
        unknown = sorted(params.keys() - expected)
        if missing or unknown:
            raise ValueError(
                f"parameters mismatch for {self.id!r}: missing {missing}, unexpected {unknown}"
            )
        data = np.asarray(x, dtype=np.float64)
        if len(self.variables) == 1:
            columns = [data]
        else:
            if data.ndim != 2 or data.shape[1] != len(self.variables):
                raise ValueError(
                    f"model {self.id!r} needs a 2-D array with one column per variable "
                    f"{self.variables}; got shape {data.shape}"
                )
            columns = [data[:, i] for i in range(len(self.variables))]
        values = [_parameter_as_float(params[p.name]) for p in self.parameters]
        return [*columns, *values], data.shape[0]

    def evaluate(self, x: FloatArray, **params: float) -> FloatArray:
        """Model values at ``x``; non-finite entries mark points outside the domain."""
        args, n = self._arguments(x, params)
        compiled = self._ready()
        with np.errstate(all="ignore"):
            try:
                out = _real_float_array(compiled.value(*args))
            except _ARITHMETIC_ERRORS:
                return np.full(n, np.nan)
        return np.array(np.broadcast_to(out, (n,)))

    def jacobian(self, x: FloatArray, **params: float) -> FloatArray:
        """Analytic ``d value / d parameter``, shape ``(n, k)``, columns in ``parameters`` order."""
        args, n = self._arguments(x, params)
        compiled = self._ready()
        jac = np.empty((n, len(self.parameters)), dtype=np.float64)
        with np.errstate(all="ignore"):
            for j, derivative in enumerate(compiled.derivatives):
                try:
                    column = _real_float_array(derivative(*args))
                    jac[:, j] = np.broadcast_to(column, (n,))
                except _ARITHMETIC_ERRORS:
                    jac[:, j] = np.nan
        return jac

    def example_data(self) -> tuple[FloatArray, FloatArray]:
        """Noiseless ``(x, y)`` of the model at its example parameters.

        Raises:
            ValueError: the model has no ``example``.
        """
        if self.example is None:
            raise ValueError(f"model {self.id!r} has no example")
        x = np.linspace(self.example.x_range[0], self.example.x_range[1], self.example.n)
        return x, self.evaluate(x, **self.example.params)

    # -- presentation -----------------------------------------------------------------

    def latex(self) -> str:
        """LaTeX for the model equation, e.g. ``y = a e^{b x}``."""
        return f"y = {sympy.latex(self._ready().expr).replace('\\log', '\\ln')}"

    def equation_text(self, params: Mapping[str, float], digits: int = 6) -> str:
        """The original expression with fitted values substituted, e.g. ``y = 2*exp(0.5*x)``.

        Substitution is textual (whole-word, single pass) so the author's layout survives
        and a substituted number such as ``1e-07`` is never re-scanned for names. Numbers
        carry up to ``digits`` significant digits; negative values are parenthesised.
        """
        if digits < 1:
            raise ValueError("digits must be at least 1")
        missing = [p.name for p in self.parameters if p.name not in params]
        if missing:
            raise ValueError(f"equation_text is missing values for parameters {missing}")

        known = {p.name for p in self.parameters}

        def substitute(match: re.Match[str]) -> str:
            name = match.group(0)
            if name in known:
                return _format_number(float(params[name]), digits)
            return name  # numeric literal, variable, function or constant: keep verbatim

        text = _TOKEN.sub(substitute, self.expression.strip())
        return f"y = {_NATURAL_LOG.sub('ln', text)}"

    def applicability(self, x: FloatArray, y: FloatArray) -> list[str]:
        """Reasons this model does not suit the data; an empty list means it applies."""
        return [] if self.domain_check is None else list(self.domain_check(x, y))
