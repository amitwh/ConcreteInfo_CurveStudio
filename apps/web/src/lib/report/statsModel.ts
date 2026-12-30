/**
 * Statistics-report data mapping. Pure, like `reportModel` for fits: every displayed
 * value is decided here, so the PDF's content is unit-testable without react-pdf.
 *
 * The rules the app already holds apply unchanged — a missing number is an em dash,
 * a p-value reads through `pText`, a verdict states evidence — so the PDF and the
 * on-screen result never disagree.
 */

import type { ToolResult } from "../../api/client";
import { fmtInt, fmtNumber } from "../../format";
import { pText } from "../../workspace/stats/pText";
import { istTimestamp, reportNumber } from "./export";

const DASH = "—";

export interface StatsReportMeta {
  /** One timestamp for the footer, the file name and the tests (fixed in tests). */
  generatedAt?: Date;
  /** App version shown in the report header. */
  version: string;
  /** The dataset's display name; omitted when the tool ran without one. */
  datasetName?: string | null;
  /** The plots captured from the rendered figures (PNG data URLs), in plot order. */
  plotImages?: { title: string; note: string | null; image: string }[];
  /** The tool's recorded request: the columns and options the run was given. */
  request?: Record<string, unknown> | null;
}

export interface StatsReportRow {
  cells: string[];
  /** True for a row whose cells are numeric and read right-aligned. */
  numeric?: boolean[];
}

export interface StatsReportTable {
  title: string;
  note: string | null;
  columns: string[];
  rows: string[][];
}

export interface StatsReportModel {
  title: string;
  tool: string;
  level: string | null;
  counts: { offered: number; used: number; excluded: number };
  datasetName: string | null;
  generatedAt: string;
  reportNo: string;
  version: string;
  /** The request the run was given, as labelled rows (never the raw JSON). */
  inputs: { label: string; value: string }[];
  estimates: { label: string; value: string; se: string; lower: string; upper: string }[];
  tests: {
    name: string;
    method: string;
    nullHypothesis: string;
    statistic: string;
    df: string;
    p: string;
    adjusted: string;
  }[];
  checks: {
    title: string;
    verdict: string;
    evidence: string;
    explanation: string;
    nextStep: string | null;
  }[];
  warnings: string[];
  tables: StatsReportTable[];
  plots: { title: string; note: string | null; image: string }[];
  interpretation: string;
  methodsFragment: string;
  excluded: { index: number; reason: string }[];
  excludedUnlisted: number;
}

export const STATS_DISCLAIMER_PARAGRAPH =
  "This report records the output of one statistical tool in CurveStudio on the data " +
  "supplied to it. It describes the sample analysed; it does not certify compliance with any " +
  "code, standard, specification or contract, and it is not engineering, scientific, medical, " +
  "regulatory or financial advice. Every test carries its own assumptions, and the checks and " +
  "verdicts printed here evaluate those assumptions on this sample only — they do not confirm " +
  "the analysis is valid for any other use. The report does not re-run or re-verify the " +
  "computation: every number is carried over from the recorded result. Verify results " +
  "independently before they are relied on in a design, test report, publication or decision.";

function number(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) ? fmtNumber(value) : DASH;
}

function degreesOfFreedom(test: ToolResult["tests"][number]): string {
  const { df, df_denominator: denominator } = test;
  if (df != null && denominator != null) return `${fmtNumber(df)} / ${fmtNumber(denominator)}`;
  if (df != null) return fmtNumber(df);
  if (denominator != null) return fmtNumber(denominator);
  return DASH;
}

const VERDICT_LABEL: Record<ToolResult["assumptions"][number]["verdict"], string> = {
  pass: "Pass",
  caution: "Caution",
  fail: "Fail",
  not_applicable: "Not applicable",
};

/** Every value the statistics report prints, derived from the result alone. */
export function statsReportModel(
  result: ToolResult,
  meta: StatsReportMeta,
): StatsReportModel {
  const generatedAt = meta.generatedAt ?? new Date();
  return {
    title: result.title,
    tool: result.tool,
    level: result.level == null ? null : `${fmtNumber(result.level * 100, { digits: 2 })}%`,
    counts: {
      offered: result.counts.n_offered,
      used: result.counts.n_used,
      excluded: result.counts.n_excluded,
    },
    datasetName: meta.datasetName?.trim() || null,
    generatedAt: istTimestamp(generatedAt),
    reportNo: reportNumber(generatedAt),
    version: meta.version,
    inputs: Object.entries(meta.request ?? {})
      .filter(([, value]) => value !== null && value !== undefined && value !== "")
      .map(([key, value]) => ({
        label: key.replaceAll("_", " "),
        value: Array.isArray(value) ? value.map(String).join(", ") : String(value),
      })),
    estimates: result.estimates.map((estimate) => ({
      label: estimate.label,
      value: number(estimate.value),
      se: number(estimate.se),
      lower: number(estimate.lower),
      upper: number(estimate.upper),
    })),
    tests: result.tests.map((test) => ({
      name: test.name,
      method: test.method,
      nullHypothesis: test.null_hypothesis,
      statistic: number(test.statistic),
      df: degreesOfFreedom(test),
      p: pText(test.p_value ?? null),
      adjusted:
        test.adjusted_p == null
          ? DASH
          : `${pText(test.adjusted_p)}${test.adjustment ? ` (${test.adjustment})` : ""}`,
    })),
    checks: result.assumptions.map((check) => ({
      title: check.title,
      verdict: VERDICT_LABEL[check.verdict],
      evidence: check.evidence,
      explanation: check.explanation,
      nextStep: check.next_step,
    })),
    warnings: [...result.warnings],
    tables: result.tables.map((table) => ({
      title: table.title,
      note: table.note ?? null,
      columns: table.columns.map((column) => column.label),
      rows: table.rows.map((row) =>
        table.columns.map((column, index) => tableCell(row[index], column.kind)),
      ),
    })),
    plots: meta.plotImages ?? [],
    interpretation: result.interpretation,
    methodsFragment: result.methods_fragment,
    excluded: result.excluded.map((row) => ({ index: row.index, reason: row.reason })),
    excludedUnlisted: result.excluded_unlisted,
  };
}

/** One table cell as its column reads — the same rules as the on-screen table. */
function tableCell(value: string | number | null | undefined, kind: string): string {
  if (kind === "text") return value == null ? "" : String(value);
  if (kind === "p_value") {
    if (value == null) return pText(null);
    return typeof value === "number" ? pText(value) : String(value);
  }
  if (value == null) return DASH;
  if (typeof value !== "number") return String(value);
  return kind === "int" ? fmtInt(value) : fmtNumber(value);
}
