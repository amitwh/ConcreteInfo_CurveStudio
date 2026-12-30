"""Intraclass correlation (ICC(2,1)): agreement among raters on the same subjects.

The tool reads two to twenty numeric rater columns, each holding one rater's scores for the
same subjects in the same row order, and keeps the rows complete in every rater. It splits
their variation with a two-way analysis of variance into the part between subjects (MSR), the
part between raters (MSC) and the residual (MSE), and reports the two-way random-effects,
absolute-agreement, single-rater coefficient::

    ICC(2,1) = (MSR - MSE) / (MSR + (k - 1) MSE + k (MSC - MSE) / n)

with ``n`` subjects and ``k`` raters. The F ratio ``MSR / MSE``, on ``n - 1`` and
``(n - 1)(k - 1)`` degrees of freedom, tests the coefficient against zero. The confidence
interval is the closed form of Shrout and Fleiss with the degrees of freedom of McGraw and
Wong (1996) for absolute agreement: its two F quantiles are taken on ``n - 1`` and ``v``
degrees of freedom, and on ``v`` and ``n - 1`` in reverse, where ``v`` depends on ``n``,
``k``, the coefficient and ``MSC / MSE``.

The coefficient is the share of a single rater's score variance that is due to the subjects,
so a value near one means the raters order the subjects alike and agree on their absolute
scores. It describes agreement among these raters on these subjects; it does not establish
that any one rater is correct, and a two-way random-effects model treats the raters at hand
as a sample from a population of raters.

Fewer than two raters or three subjects, a rater that holds one value repeated, and an exact
additivity that leaves no residual variance are refused with a named error. A blank or
non-numeric cell is NaN in the column and the row is left out and listed, never dropped
without a word.
"""

import math
from typing import NamedTuple

import numpy as np
import scipy.stats as scipy_stats
from pydantic import BaseModel, ConfigDict, Field

from curvestudio.data import Column
from curvestudio.tools._errors import ToolError
from curvestudio.tools._types import ExcludedRow
from curvestudio.tools._wording import listing, num
from curvestudio.tools.stats._base import (
    Counts,
    Estimate,
    HypothesisTest,
    ToolResult,
    check_level,
    list_excluded,
    p_text,
    pairs,
)
from curvestudio.tools.stats._display import Cell, ColumnKind, FloatArray, Table
from curvestudio.tools.stats._tables import table
from curvestudio.tools.stats.registry import TOOLS, ToolSpec

MIN_RATERS = 2
"""The fewest raters an intraclass correlation is defined for."""

MAX_RATERS = 20
"""The most raters the tool takes."""

MIN_SUBJECTS = 3
"""The fewest subjects complete in every rater that the tool takes."""

_MS_COLUMNS: tuple[tuple[str, str, ColumnKind], ...] = (
    ("source", "Source", "text"),
    ("sum_of_squares", "Sum of squares", "number"),
    ("df", "df", "int"),
    ("mean_square", "Mean square", "number"),
)


class IccRequest(BaseModel):
    """The raters' scores, and the confidence level the result carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    raters: tuple[Column, ...] = Field(
        description=(
            "The two to twenty numeric raters, each a set of scores for the same subjects in "
            "the same row order. ICC(2,1) measures their agreement."
        ),
    )
    level: float = Field(
        default=0.95,
        description="The confidence level of the interval for the intraclass correlation.",
    )


class _Squares(NamedTuple):
    """The two-way analysis of variance: sums of squares, degrees of freedom, mean squares."""

    ss_subjects: float
    ss_raters: float
    ss_residual: float
    df_subjects: int
    df_raters: int
    df_residual: int
    ms_subjects: float
    ms_raters: float
    ms_residual: float


def _names(request: IccRequest) -> tuple[str, ...]:
    """The raters' names, once the rater count is inside the tool's range.

    Raises:
        ToolError: ``INVALID_OPTION`` for a rater count outside two to twenty.
    """
    size = len(request.raters)
    if not MIN_RATERS <= size <= MAX_RATERS:
        raise ToolError(
            "INVALID_OPTION",
            f"the intraclass correlation takes between {MIN_RATERS} and {MAX_RATERS} raters, "
            f"not {size}",
        )
    return tuple(rater.name for rater in request.raters)


def _cases(request: IccRequest) -> tuple[FloatArray, tuple[ExcludedRow, ...], int]:
    """The scores complete across every rater, the rows left out, and the rows offered."""
    pairing = pairs(*request.raters)
    matrix = np.column_stack([column.values for column in pairing.columns])
    offered = int(matrix.shape[0]) + len(pairing.excluded)
    return np.asarray(matrix, dtype=np.float64), pairing.excluded, offered


def _require_varying(matrix: FloatArray, names: tuple[str, ...]) -> None:
    """Refuse a rater whose scores hold one value repeated across the subjects.

    Raises:
        ToolError: ``CONSTANT_COLUMN`` naming the first such rater.
    """
    constant = [
        names[index]
        for index in range(matrix.shape[1])
        if float(np.min(matrix[:, index])) == float(np.max(matrix[:, index]))
    ]
    if constant:
        pronoun = "its" if len(constant) == 1 else "their"
        raise ToolError(
            "CONSTANT_COLUMN",
            f"the {listing(constant, 'rater')} hold{'s' if len(constant) == 1 else ''} one value "
            f"repeated across the subjects, so {pronoun} variance is zero; a constant rater "
            "carries no information to compare, and the tool refuses it",
        )


def _mean_squares(matrix: FloatArray) -> _Squares:
    """The two-way analysis of variance of the subjects by the raters.

    Raises:
        ToolError: ``CONSTANT_COLUMN`` when the residual mean square is zero, so the F ratio
            and the interval are undefined.
    """
    subjects_count, raters_count = matrix.shape
    grand = float(np.mean(matrix))
    subject_means = np.mean(matrix, axis=1)
    rater_means = np.mean(matrix, axis=0)
    ss_subjects = float(raters_count * np.sum((subject_means - grand) ** 2))
    ss_raters = float(subjects_count * np.sum((rater_means - grand) ** 2))
    residuals = matrix - subject_means[:, None] - rater_means[None, :] + grand
    ss_residual = float(np.sum(residuals**2))
    df_subjects = subjects_count - 1
    df_raters = raters_count - 1
    df_residual = df_subjects * df_raters
    ms_subjects = ss_subjects / df_subjects
    ms_raters = ss_raters / df_raters
    ms_residual = ss_residual / df_residual
    if ms_residual <= 0.0 or not math.isfinite(ms_residual):
        raise ToolError(
            "CONSTANT_COLUMN",
            "the residual mean square is zero because the raters agree exactly once each "
            "rater's mean is removed, so the F ratio and the interval are undefined",
        )
    return _Squares(
        ss_subjects=ss_subjects,
        ss_raters=ss_raters,
        ss_residual=ss_residual,
        df_subjects=df_subjects,
        df_raters=df_raters,
        df_residual=df_residual,
        ms_subjects=ms_subjects,
        ms_raters=ms_raters,
        ms_residual=ms_residual,
    )


def _coefficient(squares: _Squares, subjects: int, raters: int) -> float:
    """ICC(2,1) from the mean squares, the subject count and the rater count."""
    correction = (raters - 1) * squares.ms_residual + (raters / subjects) * (
        squares.ms_raters - squares.ms_residual
    )
    value = (squares.ms_subjects - squares.ms_residual) / (squares.ms_subjects + correction)
    if not math.isfinite(value):
        raise ToolError(
            "CONSTANT_COLUMN",
            "the intraclass correlation is undefined because its denominator is zero",
        )
    return float(value)


def _degrees_of_freedom(squares: _Squares, subjects: int, raters: int, coefficient: float) -> float:
    """The denominator degrees of freedom ``v`` of the ICC(2,1) interval.

    McGraw and Wong (1996), as implemented by ``irr::icc`` and ``psych::ICC``::

        v = (n - 1)(k - 1) [k kappa F_j + n (1 + (k - 1) kappa) - k kappa]^2
            / {(n - 1) k^2 kappa^2 F_j^2 + [n (1 + (k - 1) kappa) - k kappa]^2}

    with ``kappa`` the ICC(2,1) coefficient and ``F_j = MSC / MSE``.
    """
    rater_ratio = squares.ms_raters / squares.ms_residual
    scale = raters * coefficient
    shifted = subjects * (1.0 + (raters - 1.0) * coefficient) - scale
    combined = scale * rater_ratio + shifted
    numerator = (subjects - 1) * (raters - 1) * combined**2
    denominator = (subjects - 1) * scale**2 * rater_ratio**2 + shifted**2
    return numerator / denominator


def _interval(
    squares: _Squares, subjects: int, raters: int, coefficient: float, level: float
) -> tuple[float, float]:
    """The McGraw and Wong (1996) interval for ICC(2,1) absolute agreement.

    The bounds keep the Shrout and Fleiss closed form and take their two F quantiles on
    ``(n - 1, v)`` and ``(v, n - 1)``, where ``v`` is the Satterthwaite-type denominator
    degrees of freedom computed from the coefficient, ``n``, ``k`` and ``MSC / MSE``.
    """
    tail = (1.0 - level) / 2.0
    df_denominator = _degrees_of_freedom(squares, subjects, raters, coefficient)
    lower_f = float(scipy_stats.f.ppf(1.0 - tail, subjects - 1, df_denominator))
    upper_f = float(scipy_stats.f.ppf(1.0 - tail, df_denominator, subjects - 1))
    correction = (raters - 1) * squares.ms_residual + (raters / subjects) * (
        squares.ms_raters - squares.ms_residual
    )
    lower = (squares.ms_subjects - lower_f * squares.ms_residual) / (
        squares.ms_subjects + lower_f * correction
    )
    upper = (upper_f * squares.ms_subjects - squares.ms_residual) / (
        upper_f * squares.ms_subjects + correction
    )
    return float(lower), float(upper)


def _mean_squares_table(squares: _Squares) -> Table:
    """One row per source: its sum of squares, degrees of freedom and mean square."""
    rows: list[tuple[Cell, ...]] = [
        ("Subjects (between)", squares.ss_subjects, squares.df_subjects, squares.ms_subjects),
        ("Raters (between)", squares.ss_raters, squares.df_raters, squares.ms_raters),
        ("Residual", squares.ss_residual, squares.df_residual, squares.ms_residual),
    ]
    return table(
        "Mean squares",
        _MS_COLUMNS,
        rows,
        note=(
            "The two-way analysis of variance of the scores by subject and by rater. The "
            "subjects' mean square measures how far the subjects differ; the raters' mean "
            "square how far the raters' levels differ; the residual is what neither explains."
        ),
    )


def _interpretation(coefficient: Estimate, subjects: int, raters: int, level: float) -> str:
    """Three sentences: the coefficient, what it measures, and its limit."""
    assert coefficient.lower is not None and coefficient.upper is not None
    first = (
        f"The intraclass correlation ICC(2,1) is {num(coefficient.value)}, with a "
        f"{num(level * 100)} % interval from {num(coefficient.lower)} to "
        f"{num(coefficient.upper)}, over {subjects} subjects and {raters} raters."
    )
    second = (
        "It is the share of a single rater's score variance that is due to the subjects, "
        "under a two-way random-effects model with absolute agreement."
    )
    third = (
        "The coefficient describes agreement among these raters on these subjects; it does "
        "not establish that any one rater is correct."
    )
    return " ".join((first, second, third))


def _methods() -> str:
    """One fragment a methods paragraph can carry as it stands."""
    return (
        "ICC(2,1) was computed from a two-way random-effects analysis of variance with "
        "absolute agreement and a single rater. With MSR, MSC and MSE the mean squares for "
        "subjects, raters and the residual, n subjects and k raters, the coefficient is "
        "(MSR - MSE) / (MSR + (k - 1) MSE + k (MSC - MSE) / n). The F ratio MSR / MSE, on "
        "n - 1 and (n - 1)(k - 1) degrees of freedom, tests it against zero, and the interval "
        "is the Shrout and Fleiss closed form with the McGraw and Wong (1996) degrees of "
        "freedom for absolute agreement, from the F quantiles on n - 1 and v degrees of "
        "freedom (and v and n - 1 in reverse), where v is computed from n, k, the coefficient "
        "and MSC / MSE."
    )


def run_icc(request: BaseModel) -> ToolResult:
    """Run the intraclass correlation tool on its own request."""
    if not isinstance(request, IccRequest):
        raise ToolError(
            "INVALID_OPTION",
            f"icc takes an IccRequest, not a request of {type(request).__name__}",
        )
    return _analyse(request)


def _analyse(request: IccRequest) -> ToolResult:
    """The analysis itself, once the request is known to be this tool's own."""
    check_level(request.level)
    names = _names(request)
    matrix, excluded, offered = _cases(request)
    subjects = int(matrix.shape[0])
    raters = int(matrix.shape[1])
    if subjects < MIN_SUBJECTS:
        raise ToolError(
            "TOO_FEW_ROWS",
            f"the intraclass correlation needs at least {MIN_SUBJECTS} subjects complete in "
            f"every rater, and {subjects} {'is' if subjects == 1 else 'are'} left",
        )
    _require_varying(matrix, names)
    squares = _mean_squares(matrix)
    value = _coefficient(squares, subjects, raters)
    lower, upper = _interval(squares, subjects, raters, value, request.level)
    statistic = squares.ms_subjects / squares.ms_residual
    p_value = float(
        scipy_stats.f.sf(statistic, float(squares.df_subjects), float(squares.df_residual))
    )
    coefficient = Estimate(
        label="Intraclass correlation (ICC(2,1))",
        value=value,
        lower=lower,
        upper=upper,
    )
    test = HypothesisTest(
        name="F test of the intraclass correlation",
        method=(
            "the two-way random-effects analysis of variance, F = MSR / MSE on n - 1 and "
            "(n - 1)(k - 1) degrees of freedom"
        ),
        null_hypothesis=(
            "the intraclass correlation is zero, so the raters agree no more than chance"
        ),
        statistic=statistic,
        df=float(squares.df_subjects),
        df_denominator=float(squares.df_residual),
        p_value=p_value,
        p_value_text=p_text(p_value),
        effect=coefficient,
    )
    listed, unlisted = list_excluded(excluded)
    return ToolResult(
        tool="icc",
        title="Intraclass correlation (ICC)",
        level=request.level,
        estimates=(coefficient,),
        tests=(test,),
        interpretation=_interpretation(coefficient, subjects, raters, request.level),
        methods_fragment=_methods(),
        counts=Counts(n_offered=offered, n_used=subjects, n_excluded=len(excluded)),
        excluded=listed,
        excluded_unlisted=unlisted,
        tables=(_mean_squares_table(squares),),
    )


TOOLS.register(
    ToolSpec(
        name="icc",
        family="measurement",
        title="Intraclass correlation (ICC)",
        summary=("Measures agreement among two or more raters on the same subjects with ICC(2,1)."),
        request=IccRequest,
        run=run_icc,
    )
)
