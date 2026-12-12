"""``fit_to_pdf``: the human-readable report, built with reportlab platypus.

Layout: title, the optional "Prepared by" byline, identification block (fingerprint,
seed, versions, IST date), equation, parameter table with SE and CI, statistics table,
the fit and residual figures, and an "Assumptions and limitations" section that
includes the exact information-criteria convention. A caller that gives the fit's methods
text and audit (``curvestudio.tools``) gets two more sections:
**Methods** (before the parameter table: the paragraph, the audit's methods fragment, the
equation with its standard errors) and, after the statistics table,
**Fit audit** (the audit's summary, then one paragraph per check that reads
caution or fail: its title, its evidence and, after an arrow, its next step). A fit that
did not converge gets a red first-page warning and **no** figures of the fit — nothing
that could pass for a result — and prints no methods or audit either: the warning says
it. User-controlled strings that reach reportlab's *paragraph parser* (which
reads XML-ish markup) are XML-escaped there — names and equations can contain
``<`` and ``&``. Table cells are escaped ``Paragraph`` objects too: long cell
text wraps at the column width instead of overflowing, and display strings are
truncated past a sane maximum. The body font is the DejaVu Sans TTF that ships
with matplotlib (registered for reportlab and embedded as a subset), so Greek
and other non-Latin names render as real glyphs rather than black boxes; if no
TTF is present the report falls back to Helvetica and non-WinAnsi text degrades.

Known limitation: DejaVu covers Latin/Greek/Cyrillic and common symbols, but not
CJK, and reportlab does no complex-script shaping, so RTL scripts are not
covered either.
"""

import io
from collections.abc import Callable, Sequence
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, BinaryIO
from xml.sax.saxutils import escape

import matplotlib
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, StyleSheet1, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import (
    Flowable,
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from curvestudio.fitting import FitStatus
from curvestudio.tools import FitAudit, MethodsText
from curvestudio.workflow import FitBundle, format_equation
from curvestudio_plotting import (
    FIT_FIGURE_SIZE,
    RESIDUAL_FIGURE_SIZE,
    Figure,
    fit_figure,
    residual_figure,
    save_figure,
)
from curvestudio_reporting.csv_report import (
    PREPARED_BY,
    byline_text,
    sanitise,
    statistics_rows,
    subsampled_note,
)
from curvestudio_reporting.meta import (
    TOOL_NAME,
    assumptions_text,
    convention_of,
    flagged_checks,
    generated_at,
    methods_paragraph,
    tool_versions,
)

_MARGIN = 0.7 * inch
_WIDTH = A4[0] - 2 * _MARGIN
_MAX_CELL_CHARS = 200
"""Display maximum for one table cell; longer text is cut and ends in an ellipsis."""
_MAX_DATA_ROWS = 200
"""Data rows printed in full; beyond this the first and last halves are shown."""
_DATA_HEAD_ROWS = 100
_DATA_TAIL_ROWS = 100

#: The report's closing disclaimer. It stands at the end of the document, after every
#: number, and is the app's own wording (the footer carries the one-line version). The
#: web report duplicates this text by design, like the watermark: the two bundles never
#: import one another.
DISCLAIMER_PARAGRAPH = (
    "This report records a curve fit performed on the data supplied to CurveStudio. It "
    "describes how well the fitted equation agrees with that sample; it does not certify "
    "compliance with any code, standard, specification or contract, and it is not "
    "engineering, scientific, medical, regulatory or financial advice. Parameters and their "
    "uncertainties are estimates under the stated assumptions, and every test carries its own "
    "limitations. Results depend on the data, the model form chosen and the range fitted; "
    "predictions outside the observed range are extrapolation and rest on the model alone. "
    "The report does not re-fit or re-verify anything — every number is carried over from the "
    "recorded fit result. Verify results independently before they are relied on in a design, "
    "test report, publication or decision."
)

#: The faint diagonal brand watermark on every page. ``curvestudio_plotting`` carries the
#: same literal separately: the import contracts forbid plotting importing reporting, so
#: the two packages duplicate the text by design rather than sharing it.
WATERMARK_TEXT = "ConcreteInfo CurveStudio"
DISCLAIMER_TEXT = (
    "Results describe agreement with the sample, not compliance or engineering advice"
    " — verify before use."
)
WATERMARK_ALPHA = 0.06
_BRAND_GREY = (0.275, 0.275, 0.275)  # #464646
_WATERMARK_ANGLE = 35
_WATERMARK_FONT_SIZE = 34
_FOOTER_FONT_SIZE = 6.5
_FOOTER_ALPHA = 0.75
_FOOTER_GREY = colors.HexColor("#666666")
_BYLINE_FONT_SIZE = 8.5
_BYLINE_LEADING = 10.5
#: The standard footer's three baselines, in points above the page bottom: the identity
#: and page count sit on one line under a brand rule, the disclaimer under both. All are
#: below the content's 0.7 in bottom margin, so nothing can collide with body text.
_FOOTER_RULE_Y = 33.0
_FOOTER_LINE_Y = 24.5
_FOOTER_Y = 15.0
_FOOTER_RULE_WIDTH = 1.2


def _register_unicode_fonts() -> tuple[str, str]:
    """Register DejaVu Sans (shipped by matplotlib) as the PDF body font.

    Returns ``(normal, bold)`` font names — the DejaVu pair when the TTFs are
    present, Helvetica otherwise (a degraded fallback for stripped installs).
    """
    fonts_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    regular, bold = fonts_dir / "DejaVuSans.ttf", fonts_dir / "DejaVuSans-Bold.ttf"
    if not regular.is_file() or not bold.is_file():
        return "Helvetica", "Helvetica-Bold"
    pdfmetrics.registerFont(TTFont("DejaVuSans", str(regular)))
    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold)))
    registerFontFamily(
        "DejaVuSans",
        normal="DejaVuSans",
        bold="DejaVuSans-Bold",
        italic="DejaVuSans",
        boldItalic="DejaVuSans-Bold",
    )
    return "DejaVuSans", "DejaVuSans-Bold"


_BODY_FONT, _BOLD_FONT = _register_unicode_fonts()


def _decorate_page(canvas: Canvas, _doc: SimpleDocTemplate) -> None:
    """Paint one page's faint diagonal watermark.

    ReportLab calls this at page start (``onFirstPage``/``onLaterPages``), so the
    watermark is painted underneath the flowables rather than over the text. The footer
    is not painted here: it needs the total page count, which only exists once the
    document has finished (see :class:`_ReportCanvas`).
    """
    canvas.saveState()
    # the big diagonal brand mark, centred on the page, behind the content
    canvas.setFillAlpha(WATERMARK_ALPHA)
    canvas.setFillColorRGB(*_BRAND_GREY)
    canvas.translate(A4[0] / 2, A4[1] / 2)
    canvas.rotate(_WATERMARK_ANGLE)
    canvas.setFont(_BOLD_FONT, _WATERMARK_FONT_SIZE)
    canvas.drawCentredString(0, 0, WATERMARK_TEXT)
    canvas.restoreState()


#: The brand rule over the footer, matching the product's primary colour.
_BRAND_RED = colors.HexColor("#e5461f")


class _ReportCanvas(Canvas):  # type: ignore[misc]  # reportlab ships no type information
    """The document canvas that paints the standard footer on every page.

    ``Page X of Y`` cannot be drawn while a page is being laid out: the total is only
    known at ``save``. The states of the finished pages are kept, and each one is
    replayed with its footer before the page is written — the standard ReportLab recipe.
    """

    def __init__(self, *args: Any, footer: tuple[str, str], **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._footer_identity, self._footer_generated = footer
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self) -> None:
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self) -> None:
        total = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total)
            super().showPage()
        super().save()

    def _draw_footer(self, total: int) -> None:
        self.saveState()
        self.setStrokeColor(_BRAND_RED)
        self.setLineWidth(_FOOTER_RULE_WIDTH)
        self.line(_MARGIN, _FOOTER_RULE_Y, A4[0] - _MARGIN, _FOOTER_RULE_Y)
        self.setFillColor(_FOOTER_GREY)
        self.setFont(_BODY_FONT, _FOOTER_FONT_SIZE)
        self.drawString(
            _MARGIN,
            _FOOTER_LINE_Y,
            f"ConcreteInfo · {self._footer_identity} · Generated {self._footer_generated} IST",
        )
        page = int(getattr(self, "_pageNumber", 0))
        self.drawRightString(A4[0] - _MARGIN, _FOOTER_LINE_Y, f"Page {page} of {total}")
        self.setFillAlpha(_FOOTER_ALPHA)
        self.setFont(_BODY_FONT, _FOOTER_FONT_SIZE - 0.5)
        self.drawCentredString(A4[0] / 2, _FOOTER_Y, DISCLAIMER_TEXT)
        self.restoreState()


def _ist_display(iso_timestamp: str) -> str:
    """An ISO 8601 IST timestamp as ``DD/MM/YYYY HH:MM`` — the report's display form."""
    return datetime.fromisoformat(iso_timestamp).strftime("%d/%m/%Y %H:%M")


def _report_number(iso_timestamp: str) -> str:
    """The document number every page's footer carries: ``CS-YYYYMMDD-HHMMSS`` in IST."""
    return f"CS-{datetime.fromisoformat(iso_timestamp).strftime('%Y%m%d-%H%M%S')}"


def fit_to_pdf(
    bundle: FitBundle,
    target: Path | BinaryIO,
    *,
    byline: str | None = None,
    audit: FitAudit | None = None,
    methods: MethodsText | None = None,
) -> None:
    """Write the PDF report for ``bundle`` to ``target`` (a path or binary stream).

    ``byline`` is the identity text alone (a name, an organisation, or both). When it is
    set, the report prints "Prepared by <byline>" in a small muted style directly under
    the title and the identity alone becomes the document's author. Without one the title
    is followed by the report as it has always been, with the tool as the author.

    ``methods`` and ``audit`` are the tools layer's methods text and fit audit of the same
    fit (:func:`curvestudio.tools.methods_text` in the ``"text"`` style, and
    :func:`curvestudio.tools.audit_fit`). Given, a converged fit's report carries two more
    sections: **Methods** before the parameter table (its paragraph speaks of "the equation
    and table below"): the paragraph, then the audit's methods fragment, then the equation
    with its estimates and standard errors; and, after the statistics table, **Fit audit**,
    the audit's summary, then one paragraph for each check that reads caution or
    fail (its title, its evidence and, after an arrow, its next step). A check that passed
    or could not run prints nothing there. Given neither, the report is the one it has
    always been. A fit that did not converge prints neither section, whatever is given:
    its red banner already says it.
    """
    shown = byline_text(byline)
    generated = generated_at()
    report_no = _report_number(generated)
    filename: str | BinaryIO = str(target) if isinstance(target, Path) else target
    document = SimpleDocTemplate(
        filename,
        pagesize=A4,
        leftMargin=_MARGIN,
        rightMargin=_MARGIN,
        topMargin=_MARGIN,
        bottomMargin=_MARGIN,
        title=f"CurveStudio fit report {report_no}",
        author=TOOL_NAME if shown is None else shown,
        # read at call time so a caller can flip rl_config.pageCompression
        pageCompression=rl_config.pageCompression,
    )
    # reportlab 5 builds one page template per callback; passing them to build() is the
    # supported hook (the constructor ignores unknown keyword arguments such as these)
    document.build(
        _flowables(bundle, shown, generated=generated, audit=audit, methods=methods),
        onFirstPage=_decorate_page,
        onLaterPages=_decorate_page,
        canvasmaker=partial(_ReportCanvas, footer=(report_no, _ist_display(generated))),
    )


def _flowables(
    bundle: FitBundle,
    byline: str | None = None,
    *,
    generated: str | None = None,
    audit: FitAudit | None = None,
    methods: MethodsText | None = None,
) -> list[Flowable]:
    styles = getSampleStyleSheet()
    for style in styles.byName.values():  # DejaVu everywhere, not just the tables
        style.fontName = _BODY_FONT
    warning_style = ParagraphStyle(
        "NotConverged",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#B2182B"),
    )
    byline_style = ParagraphStyle(  # after the loop: it copies the body style as it now is
        "Byline",
        parent=styles["BodyText"],
        fontSize=_BYLINE_FONT_SIZE,
        leading=_BYLINE_LEADING,
        textColor=_FOOTER_GREY,
    )
    result = bundle.result
    converged = result.status is FitStatus.CONVERGED
    story: list[Flowable] = [Paragraph(escape("CurveStudio fit report"), styles["Title"])]
    if byline is not None:
        story.append(Paragraph(escape(f"{PREPARED_BY}{byline}"), byline_style))
    story.append(Spacer(1, 10))

    if not converged:
        banner = escape(
            sanitise(
                f"FIT DID NOT CONVERGE: {result.termination_reason} "
                f"(status: {result.status.value}). No fitted curve, band or figure of "
                "this fit is shown; the numbers below are the recorded outcome, not a fit."
            )
        )
        story += [Paragraph(banner, warning_style), Spacer(1, 12)]

    provenance = result.provenance
    versions = "; ".join(f"{name} {version}" for name, version in tool_versions().items())
    observations = str(bundle.data.n_total)
    if (note := subsampled_note(bundle.data)) is not None:
        observations = f"{observations} — {note}"
    identification = [
        ["generated_at", generated if generated is not None else generated_at()],
        ["tool", f"{TOOL_NAME} ({versions})"],
        ["x column", bundle.data.x_name],
        ["y column", bundle.data.y_name],
        ["observations", observations],
        ["dataset fingerprint", provenance.dataset_fingerprint],
        ["seed", str(provenance.seed)],
        ["model id", result.model_id],
        ["method", result.method],
        ["loss", result.loss],
        ["status", result.status.value],
        ["termination reason", result.termination_reason],
    ]
    story += [
        _kv_table(identification),
        Spacer(1, 14),
        Paragraph("Model equation", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(sanitise(format_equation(bundle.equation_text))), styles["BodyText"]),
        Spacer(1, 14),
    ]
    for warning in bundle.warnings:
        story.append(Paragraph(escape(sanitise(f"Warning: {warning}")), styles["BodyText"]))
    if bundle.warnings:
        story.append(Spacer(1, 14))

    if converged:
        # a fit that did not converge has no methods to state and nothing to audit, and its
        # banner stands in for its figures. The methods come before the parameter table:
        # their paragraph speaks of "the equation and table below".
        story += _methods_section(styles, methods, audit)
    story += [
        Paragraph("Parameters", styles["Heading2"]),
        Spacer(1, 4),
        _parameter_table(bundle),
        Spacer(1, 14),
        Paragraph("Statistics", styles["Heading2"]),
        Spacer(1, 4),
        _statistics_table(bundle),
    ]
    if converged:
        story += _audit_section(styles, audit)
        story += [
            PageBreak(),
            Paragraph("Figures", styles["Heading2"]),
            Spacer(1, 4),
            _figure_paragraph(bundle, fit_figure),
            Spacer(1, 10),
            _figure_paragraph(bundle, residual_figure),
        ]

    story += _data_points_section(styles, bundle)

    convention = convention_of(bundle)
    if convention is not None:
        convention_text = convention
    else:
        convention_text = (
            f"not defined: the fit is {result.status.value}, "
            "so no information criterion was computed"
        )
    diagnostics_notes = _diagnostics_notes(bundle)
    story += [
        Spacer(1, 14),
        Paragraph("Assumptions and limitations", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(assumptions_text()), styles["BodyText"]),
        Spacer(1, 8),
        Paragraph(
            escape(f"Information-criteria convention: {convention_text}"), styles["BodyText"]
        ),
    ]
    if diagnostics_notes:
        story.append(Spacer(1, 8))
        story.append(Paragraph(escape(diagnostics_notes), styles["BodyText"]))
    story += [
        Spacer(1, 14),
        Paragraph("Disclaimer", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(DISCLAIMER_PARAGRAPH), styles["BodyText"]),
    ]
    return story


def _short_name(name: str) -> str:
    """A column name for prose: at most 60 characters, ending in an ellipsis if cut."""
    return name if len(name) <= 60 else f"{name[:59]}…"


def _data_points_section(styles: StyleSheet1, bundle: FitBundle) -> list[Flowable]:
    """The data appendix: the rows the fit was given, in fitting order.

    A long dataset prints its first and last hundred rows with a count of those omitted;
    the full set is what the report's CSV export carries.
    """
    data = bundle.data
    total = len(data.x)
    header = [data.x_name, data.y_name]
    if data.weights is not None:
        header.append("weight")

    def row(index: int) -> list[str]:
        values = [repr(data.x[index]), repr(data.y[index])]
        if data.weights is not None:
            values.append(repr(data.weights[index]))
        return values

    rows = [header]
    omitted = 0
    if total <= _MAX_DATA_ROWS:
        rows += [row(index) for index in range(total)]
    else:
        omitted = total - _DATA_HEAD_ROWS - _DATA_TAIL_ROWS
        rows += [row(index) for index in range(_DATA_HEAD_ROWS)]
        rows.append(["…", f"{omitted} rows omitted …"] + ([] if len(header) == 2 else ["…"]))
        rows += [row(index) for index in range(total - _DATA_TAIL_ROWS, total)]

    intro = (
        f"The {total} input row(s) for {_short_name(data.x_name)} → "
        f"{_short_name(data.y_name)}, in the order fitted."
    )
    if (note := subsampled_note(data)) is not None:
        intro += f" {note} The stored sample is for plotting; {data.n_total} rows were fitted."
    if omitted:
        intro += (
            f" {omitted} row(s) are not printed here; export the report's CSV for the full set."
        )
    widths = [
        fraction * _WIDTH for fraction in ((0.40, 0.40, 0.20) if len(header) == 3 else (0.5, 0.5))
    ]
    return [
        PageBreak(),
        Paragraph("Data points", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(intro), styles["BodyText"]),
        Spacer(1, 6),
        _data_table(rows, widths),
    ]


def _methods_section(
    styles: StyleSheet1, methods: MethodsText | None, audit: FitAudit | None
) -> list[Flowable]:
    """The Methods section: the methods paragraph with the audit's fragment, then the equation.

    Empty when neither is given: the report then has no such section, as it never had.
    """
    paragraph = methods_paragraph(methods, audit)
    if not paragraph:
        return []
    story: list[Flowable] = [
        Spacer(1, 14),
        Paragraph("Methods", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(sanitise(paragraph)), styles["BodyText"]),
    ]
    if methods is not None:
        # the equation keeps its lines: one paragraph, broken where the text breaks it
        equation = "<br/>".join(escape(sanitise(line)) for line in methods.equation.split("\n"))
        story += [Spacer(1, 8), Paragraph(equation, styles["BodyText"])]
    return story


def _audit_section(styles: StyleSheet1, audit: FitAudit | None) -> list[Flowable]:
    """The Fit audit section: the audit's summary, then every check that reads caution or fail.

    Each is one paragraph — its title, its evidence and, after an arrow, its next step —
    with a gap before it, so two checks never read as one. When no check is flagged the
    summary is the whole section: it says that every check that could run passed.
    """
    if audit is None:
        return []
    story: list[Flowable] = [
        Spacer(1, 14),
        Paragraph("Fit audit", styles["Heading2"]),
        Spacer(1, 4),
        Paragraph(escape(sanitise(audit.summary)), styles["BodyText"]),
    ]
    for check in flagged_checks(audit):
        line = f"{check.title}. {check.evidence}"
        if check.next_step is not None:  # the tool leaves it unset where it has no advice
            line = f"{line} → {check.next_step}"
        story += [Spacer(1, 6), Paragraph(escape(sanitise(line)), styles["BodyText"])]
    return story


def _diagnostics_notes(bundle: FitBundle) -> str:
    """Per-test assumptions and limitations, joined into one honest paragraph."""
    if bundle.summary is None:
        return ""
    parts = []
    for test in bundle.summary.diagnostics.tests:
        assumptions = " ".join(test.assumptions)
        limitations = " ".join(test.limitations).rstrip(".")  # each entry ends in one already
        parts.append(
            f"{test.name} (null hypothesis: {test.null_hypothesis}) assumes {assumptions}; "
            f"it cannot show that: {limitations}."
        )
    return " ".join(parts)


def _kv_table(rows: list[list[str]]) -> Table:
    """Identification table: key column bold, values wrapped and truncated."""
    styles = _table_styles()
    cells = [
        [
            _cell(text, styles["cell_key"] if column == 0 else styles["cell"])
            for column, text in enumerate(row)
        ]
        for row in rows
    ]
    table = Table(cells, colWidths=[1.6 * inch, _WIDTH - 1.6 * inch])
    table.setStyle(
        TableStyle(
            [
                ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor("#444444")),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def _parameter_table(bundle: FitBundle) -> Table:
    header = ["parameter", "value", "std_err", "95% CI low", "95% CI high"]
    rows = [header]
    for estimate in bundle.result.parameters:
        rows.append(
            [
                estimate.name,
                repr(estimate.value),
                "" if estimate.std_err is None else repr(estimate.std_err),
                "" if estimate.ci_low is None else repr(estimate.ci_low),
                "" if estimate.ci_high is None else repr(estimate.ci_high),
            ]
        )
    if len(bundle.result.parameters) == 0:
        rows.append(["(no parameters were estimated)", "", "", "", ""])
    # one explicit width per column, summing to the frame width (never wider)
    widths = [fraction * _WIDTH for fraction in (0.30, 0.20, 0.16, 0.17, 0.17)]
    return _data_table(rows, widths)


def _statistics_table(bundle: FitBundle) -> Table:
    rows = [["statistic", "value", "note"]]
    for name, value, note in statistics_rows(bundle):
        cell = "" if value is None else str(value)
        rows.append([name, cell, note])
    widths = [fraction * _WIDTH for fraction in (0.16, 0.20, 0.64)]
    return _data_table(rows, widths)


def _data_table(rows: list[list[str]], widths: Sequence[float]) -> Table:
    assert len(widths) == len(rows[0]), "one width per column"
    assert sum(widths) <= _WIDTH + 1e-6, "a table must never exceed the frame width"
    styles = _table_styles()
    cells = [
        [_cell(text, styles["cell_header"] if row == 0 else styles["cell"]) for text in row_cells]
        for row, row_cells in enumerate(rows)
    ]
    table = Table(cells, colWidths=list(widths), repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EFEFEF")),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
            ]
        )
    )
    return table


def _table_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "cell": ParagraphStyle(
            "TableCell", parent=base["BodyText"], fontName=_BODY_FONT, fontSize=8, leading=9.6
        ),
        "cell_header": ParagraphStyle(
            "TableHeaderCell", parent=base["BodyText"], fontName=_BOLD_FONT, fontSize=8, leading=9.6
        ),
        "cell_key": ParagraphStyle(
            "TableKeyCell", parent=base["BodyText"], fontName=_BOLD_FONT, fontSize=8, leading=9.6
        ),
    }


def _cell(text: str, style: ParagraphStyle) -> Paragraph:
    """One table cell: control characters stripped, display-truncated, XML-escaped.

    A ``Paragraph`` cell wraps at the column width (a 3000-character name cannot
    overflow the page) and escapes markup, so ``<b>`` stays literal text.
    """
    shown = sanitise(text)
    if len(shown) > _MAX_CELL_CHARS:
        shown = shown[:_MAX_CELL_CHARS] + "…"
    return Paragraph(escape(shown), style)


def _figure_paragraph(bundle: FitBundle, builder: Callable[[FitBundle], Figure]) -> Image:
    """Render one figure to PNG in memory and place it at document width."""
    figure = builder(bundle)
    height_inches = RESIDUAL_FIGURE_SIZE[1] if builder is residual_figure else FIT_FIGURE_SIZE[1]
    scale = (_WIDTH / inch) / FIT_FIGURE_SIZE[0]
    buffer = io.BytesIO()
    save_figure(figure, buffer, "png")
    buffer.seek(0)
    return Image(
        buffer,
        width=_WIDTH,
        height=height_inches * inch * scale,
        lazy=0,
    )
