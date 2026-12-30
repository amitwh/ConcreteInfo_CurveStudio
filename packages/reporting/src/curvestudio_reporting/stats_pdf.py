"""``stats_to_pdf``: one statistical tool result as the standard CurveStudio PDF report.

The same chrome as the fit report — the header rule, the standard footer on every page
with the report number and the page count, and the closing disclaimer — around the
result exactly as the tool recorded it: the request it was given, its estimates, tests,
assumption checks, warnings, tables, interpretation, methods fragment and excluded rows.
Nothing is recomputed here; a number the tool did not give reads as an em dash.
"""

from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO
from xml.sax.saxutils import escape

from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Flowable, Paragraph, SimpleDocTemplate, Spacer

from curvestudio.tools._wording import num
from curvestudio.tools.stats import AuditCheck, ToolResult, p_text
from curvestudio_reporting.meta import TOOL_NAME, generated_at
from curvestudio_reporting.pdf_report import (
    _BODY_FONT,
    _BOLD_FONT,
    _MARGIN,
    _WIDTH,
    _data_table,
    _decorate_page,
    _ist_display,
    _report_number,
    _ReportCanvas,
)

DISCLAIMER_PARAGRAPH = (
    "This report records the output of one statistical tool in CurveStudio on the data "
    "supplied to it. It describes the sample analysed; it does not certify compliance with "
    "any code, standard, specification or contract, and it is not engineering, scientific, "
    "medical, regulatory or financial advice. Every test carries its own assumptions, and "
    "the checks printed here evaluate those assumptions on this sample only. The report "
    "does not re-run or re-verify the computation: every number is carried over from the "
    "recorded result. Verify results independently before they are relied on in a design, "
    "test report, publication or decision."
)

_DASH = "—"
_RED = colors.HexColor("#B2182B")
_MUTED = colors.HexColor("#666666")


def _number(value: float | None) -> str:
    return _DASH if value is None else num(value)


def _df_text(test: Any) -> str:
    if test.df is not None and test.df_denominator is not None:
        return f"{num(test.df)} / {num(test.df_denominator)}"
    if test.df is not None:
        return num(test.df)
    if test.df_denominator is not None:
        return num(test.df_denominator)
    return _DASH


def _request_rows(request: Mapping[str, object]) -> list[list[str]]:
    rows: list[list[str]] = [["field", "value"]]
    for key, value in request.items():
        if value is None or value == "":
            continue
        if isinstance(value, (list, tuple)):
            shown = ", ".join(str(item) for item in value)
        else:
            shown = str(value)
        rows.append([key.replace("_", " "), shown])
    return rows if len(rows) > 1 else []


def _table_section(title: str, rows: list[list[str]], widths: Sequence[float]) -> list[Flowable]:
    return [
        Paragraph(escape(title), _heading_style()),
        Spacer(1, 3),
        _data_table(rows, [fraction * _WIDTH for fraction in widths]),
        Spacer(1, 10),
    ]


def _heading_style() -> ParagraphStyle:
    style = ParagraphStyle("StatsHeading", parent=getSampleStyleSheet()["Heading2"])
    style.fontName = _BOLD_FONT
    return style


def _body_style() -> ParagraphStyle:
    style = ParagraphStyle("StatsBody", parent=getSampleStyleSheet()["BodyText"])
    style.fontName = _BODY_FONT
    return style


def _italic_style() -> ParagraphStyle:
    style = ParagraphStyle("StatsHint", parent=_body_style(), textColor=_MUTED, fontSize=8.5)
    return style


class _StatsCanvas(_ReportCanvas):
    """The shared report canvas; named here so the canvasmaker reads at the call site."""


def stats_to_pdf(
    result: ToolResult,
    target: Path | BinaryIO,
    *,
    dataset_name: str | None = None,
    request: Mapping[str, object] | None = None,
    byline: str | None = None,
) -> None:
    """Write the PDF report for ``result`` to ``target`` (a path or binary stream).

    ``dataset_name`` names the data the tool ran on; ``request`` is the recorded request
    (the columns and options the run was given); ``byline`` is printed as "Prepared by".
    """
    generated = generated_at()
    report_no = _report_number(generated)
    styles = getSampleStyleSheet()
    body, hint, heading = _body_style(), _italic_style(), _heading_style()

    story: list[Flowable] = [
        Paragraph(escape("CurveStudio statistics report"), styles["Title"]),
    ]
    if byline:
        story.append(Paragraph(escape(f"Prepared by {byline}"), hint))
    story.append(Spacer(1, 8))
    story.append(Paragraph(escape(result.title), heading))
    subtitle_parts = []
    if dataset_name:
        subtitle_parts.append(dataset_name)
    if result.level is not None:
        subtitle_parts.append(f"confidence level {num(result.level * 100)}%")
    subtitle_parts.append(result.tool)
    subtitle = " · ".join(subtitle_parts)
    story.append(Paragraph(escape(subtitle), hint))
    story.append(
        Paragraph(
            escape(
                f"Rows offered {result.counts.n_offered}, used {result.counts.n_used}, "
                f"excluded {result.counts.n_excluded}."
            ),
            body,
        )
    )
    story.append(Spacer(1, 12))

    if request:
        rows = _request_rows(request)
        if rows:
            story += _table_section("Inputs", rows, (0.35, 0.65))

    if result.estimates:
        rows = [["label", "value", "std_err", "lower", "upper"]]
        rows += [
            [
                estimate.label,
                num(estimate.value),
                _number(estimate.se),
                _number(estimate.lower),
                _number(estimate.upper),
            ]
            for estimate in result.estimates
        ]
        story += _table_section("Estimates", rows, (0.28, 0.18, 0.18, 0.18, 0.18))

    if result.tests:
        rows = [["test", "method / null hypothesis", "statistic", "df", "p", "adjusted p"]]
        for test in result.tests:
            rows.append(
                [
                    test.name,
                    f"{test.method}; H0: {test.null_hypothesis}",
                    _number(test.statistic),
                    _df_text(test),
                    test.p_value_text,
                    _DASH
                    if test.adjusted_p is None
                    else p_text(test.adjusted_p)
                    + (f" ({test.adjustment})" if test.adjustment else ""),
                ]
            )
        story += _table_section("Hypothesis tests", rows, (0.16, 0.40, 0.12, 0.10, 0.11, 0.11))

    if result.assumptions:
        story.append(Paragraph("Assumption checks", heading))
        story.append(Spacer(1, 3))
        for check in result.assumptions:
            story += _check_flowables(check, body, hint)
        story.append(Spacer(1, 10))

    if result.warnings:
        story.append(Paragraph("Warnings", heading))
        story.append(Spacer(1, 3))
        for warning in result.warnings:
            style = ParagraphStyle("Warning", parent=body, textColor=_RED)
            story.append(Paragraph(escape(warning), style))
        story.append(Spacer(1, 10))

    for table in result.tables:
        rows = [[table.columns[i].label for i in range(len(table.columns))]]
        rows += [
            [_cell_value(row[index]) for index in range(len(table.columns))] for row in table.rows
        ]
        story.append(Paragraph(escape(table.title), heading))
        if table.note:
            story.append(Paragraph(escape(table.note), hint))
        story.append(Spacer(1, 3))
        story.append(_data_table(rows, [_WIDTH / max(len(rows[0]), 1)] * len(rows[0])))
        story.append(Spacer(1, 10))

    if result.interpretation:
        story.append(Paragraph("Interpretation", heading))
        story.append(Paragraph(escape(result.interpretation), body))
        story.append(Spacer(1, 10))

    if result.methods_fragment:
        story.append(Paragraph("Methods fragment", heading))
        story.append(Paragraph(escape(result.methods_fragment), body))
        story.append(Spacer(1, 10))

    if result.excluded:
        rows = [["row (1-based)", "reason"]]
        rows += [[str(row.index + 1), row.reason] for row in result.excluded]
        story.append(Paragraph("Excluded rows", heading))
        if result.excluded_unlisted:
            story.append(
                Paragraph(
                    escape(f"{result.excluded_unlisted} more excluded row(s) are not listed."),
                    hint,
                )
            )
        story.append(Spacer(1, 3))
        story.append(_data_table(rows, [0.25 * _WIDTH, 0.75 * _WIDTH]))
        story.append(Spacer(1, 10))

    story += [
        Paragraph("Disclaimer", heading),
        Paragraph(escape(DISCLAIMER_PARAGRAPH), body),
    ]

    filename: str | BinaryIO = str(target) if isinstance(target, Path) else target
    document = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN,
        title=f"CurveStudio statistics report {report_no}",
        author=byline if byline else TOOL_NAME,
        pageCompression=rl_config.pageCompression,
    )
    document.build(
        story,
        onFirstPage=_decorate_page,
        onLaterPages=_decorate_page,
        canvasmaker=partial(_StatsCanvas, footer=(report_no, _ist_display(generated))),
    )


def _check_flowables(
    check: AuditCheck, body: ParagraphStyle, hint: ParagraphStyle
) -> list[Flowable]:
    verdict = str(check.verdict.value).replace("_", " ").capitalize()
    title = ParagraphStyle(
        "CheckTitle",
        parent=body,
        fontName=_BOLD_FONT,
        textColor=_RED if check.verdict.value == "fail" else colors.black,
    )
    parts: list[Flowable] = [Paragraph(escape(f"{check.title} — {verdict}"), title)]
    parts.append(Paragraph(escape(check.evidence), hint))
    if check.explanation != check.evidence:
        parts.append(Paragraph(escape(check.explanation), hint))
    if check.next_step:
        parts.append(Paragraph(escape(f"Next step: {check.next_step}"), hint))
    parts.append(Spacer(1, 6))
    return parts


def _cell_value(value: object) -> str:
    if value is None:
        return _DASH
    if isinstance(value, float):
        return num(value)
    return str(value)
