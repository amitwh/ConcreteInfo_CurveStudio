"""``stats_to_pdf``: one tool result in the standard CurveStudio report chrome.

Text is read with ``pdftotext`` (poppler) where it is installed; the tests skip without
it. The PDF's own structure is checked without any external tool.
"""

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from curvestudio.tools import AuditCheck, Verdict
from curvestudio.tools.stats import (
    Counts,
    Estimate,
    HypothesisTest,
    Table,
    TableColumn,
    ToolResult,
)
from curvestudio_reporting import stats_to_pdf
from curvestudio_reporting.stats_pdf import DISCLAIMER_PARAGRAPH

needs_poppler = pytest.mark.skipif(
    shutil.which("pdftotext") is None, reason="pdftotext (poppler) is not installed"
)


def _result(**overrides: Any) -> ToolResult:
    blocks: dict[str, Any] = {
        "tool": "descriptives",
        "title": "Descriptive statistics of strength",
        "level": 0.95,
        "counts": Counts(n_offered=30, n_used=28, n_excluded=2),
        "estimates": (
            Estimate(label="mean", value=32.5, se=0.8, lower=30.9, upper=34.1),
            Estimate(label="sd", value=4.2),
        ),
        "tests": (
            HypothesisTest(
                name="Shapiro-Wilk",
                method="Shapiro-Wilk normality test",
                null_hypothesis="the data are normal",
                statistic=0.98,
                df=None,
                p_value=0.42,
                p_value_text="p = 0.42",
            ),
        ),
        "assumptions": (
            AuditCheck(
                id="normality",
                title="Normality",
                verdict=Verdict.PASS,
                statistic="0.98",
                threshold="p >= 0.05",
                evidence="p = 0.42, so normality is not contradicted.",
                explanation="The test has low power on small samples.",
                next_step=None,
            ),
        ),
        "warnings": ("Two rows were dropped.",),
        "tables": (
            Table(
                title="Quartiles",
                note="The five-number summary.",
                columns=(
                    TableColumn(key="q", label="Quantile", kind="text"),
                    TableColumn(key="v", label="Value", kind="number"),
                ),
                rows=(("min", 24.0), ("max", 41.5)),
            ),
        ),
        "interpretation": "Strength averages 32.5 with a standard deviation of 4.2.",
        "methods_fragment": "Descriptive statistics were computed on 28 observations.",
        "excluded": (),
        "excluded_unlisted": 0,
        "plots": (),
    }
    blocks.update(overrides)
    return ToolResult(**blocks)


def _pdf_text(path: Path) -> str:
    completed = subprocess.run(
        ["pdftotext", "-layout", str(path), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return " ".join(completed.stdout.split())


def _make(tmp_path: Path, **options: Any) -> tuple[Path, str]:
    target = tmp_path / "stats.pdf"
    stats_to_pdf(_result(), target, **options)
    return target, _pdf_text(target)


def test_the_pdf_is_written_and_numbered(tmp_path: Path) -> None:
    target = tmp_path / "stats.pdf"
    stats_to_pdf(_result(), target)
    data = target.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"CurveStudio statistics report CS-" in data, "the document title carries the number"


@needs_poppler
def test_every_page_carries_the_standard_footer(tmp_path: Path) -> None:
    target, text = _make(tmp_path)
    pages = len(re.findall(rb"/Type\s*/Page\b", target.read_bytes()))
    assert text.count("ConcreteInfo · CS-") == pages
    for number in range(1, pages + 1):
        assert f"Page {number} of {pages}" in text


@needs_poppler
def test_the_recorded_request_is_printed_with_the_result(tmp_path: Path) -> None:
    _, text = _make(
        tmp_path,
        dataset_name="strength.csv",
        request={"values": "strength", "groups": "batch"},
    )
    assert "Inputs" in text
    assert "values" in text and "strength" in text
    assert "groups" in text and "batch" in text
    assert "strength.csv" in text


@needs_poppler
def test_the_result_blocks_are_printed(tmp_path: Path) -> None:
    _, text = _make(tmp_path, request={"values": "strength"})
    for section in [
        "Estimates",
        "Hypothesis tests",
        "Assumption checks",
        "Warnings",
        "Quartiles",
        "Interpretation",
        "Methods fragment",
        "Disclaimer",
    ]:
        assert section in text, section
    assert "Descriptive statistics of strength" in text
    assert "Rows offered 30, used 28, excluded 2." in text
    assert "Shapiro-Wilk normality test" in text
    assert "p = 0.42" in text
    assert "Two rows were dropped." in text
    assert "Strength averages 32.5" in text
    assert DISCLAIMER_PARAGRAPH.split(".")[0] in text


@needs_poppler
def test_excluded_rows_are_listed(tmp_path: Path) -> None:
    from curvestudio.tools._types import ExcludedRow

    _, text = _make(
        tmp_path,
        **{
            "request": None,
        },
    )
    target = tmp_path / "excluded.pdf"
    stats_to_pdf(
        _result(excluded=(ExcludedRow(index=4, reason="missing value"),), excluded_unlisted=3),
        target,
    )
    text = _pdf_text(target)
    assert "Excluded rows" in text
    assert "missing value" in text
    assert "3 more excluded row(s) are not listed." in text


@needs_poppler
def test_a_missing_number_is_an_em_dash_never_a_zero(tmp_path: Path) -> None:
    _, text = _make(tmp_path)
    # The sd estimate has no standard error or interval: three dashes on its row.
    assert text.count("—") >= 3
