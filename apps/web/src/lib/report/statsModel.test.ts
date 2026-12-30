/** The statistics report's value mapping — pure, so every printed rule is checked here. */

import { describe, expect, it } from "vitest";
import type { ToolResult } from "../../api/client";
import { statsReportModel } from "./statsModel";

const META = {
  version: "0.13.0",
  generatedAt: new Date("2026-12-13T02:30:05Z"),
  datasetName: "strength.csv",
};

function result(overrides: Partial<ToolResult> = {}): ToolResult {
  return {
    tool: "pearson",
    title: "Pearson correlation",
    level: 0.95,
    counts: { n_offered: 30, n_used: 28, n_excluded: 2 },
    estimates: [
      { label: "r", value: 0.87654321, se: 0.05, lower: 0.75, upper: 0.94 },
      { label: "slope", value: 1.25, se: null, lower: null, upper: null },
    ],
    tests: [
      {
        name: "Correlation",
        method: "Pearson",
        null_hypothesis: "rho = 0",
        statistic: 8.42,
        df: 26,
        p_value: 1.2e-9,
        p_value_text: "p < 0.001",
        adjusted_p: 3.6e-9,
        adjustment: "holm",
        df_denominator: null,
        reason: null,
      },
    ],
    assumptions: [
      {
        id: "linearity",
        title: "Linearity",
        verdict: "caution",
        evidence: "Curvature remains in the residuals.",
        explanation: "A curved trend can weaken r.",
        statistic: "0.4",
        threshold: "0.2",
        next_step: "Inspect the scatter plot.",
      },
    ],
    warnings: ["Two rows were dropped."],
    tables: [
      {
        title: "Paired values",
        note: "The first ten pairs.",
        columns: [
          { key: "x", label: "x", kind: "number" },
          { key: "p", label: "p", kind: "p_value" },
        ],
        rows: [
          [1.5, 0.00004],
          [2, null],
        ],
      },
    ],
    plots: [],
    interpretation: "A strong positive association.",
    methods_fragment: "Pearson's r was computed.",
    excluded: [{ index: 4, reason: "missing value" }],
    excluded_unlisted: 1,
    ...overrides,
  } as ToolResult;
}

describe("statsReportModel", () => {
  it("carries the tool, confidence level, counts and IST timestamp", () => {
    const report = statsReportModel(result(), META);
    expect(report.title).toBe("Pearson correlation");
    expect(report.tool).toBe("pearson");
    expect(report.level).toBe("95%");
    expect(report.counts).toEqual({ offered: 30, used: 28, excluded: 2 });
    expect(report.datasetName).toBe("strength.csv");
    expect(report.generatedAt).toBe("13/12/2026 08:00");
    expect(report.reportNo).toBe("CS-20261213-080005");
  });

  it("leaves the confidence level absent when the tool builds no interval", () => {
    const report = statsReportModel(result({ level: null }), META);
    expect(report.level).toBeNull();
  });

  it("formats a missing number as an em dash, never a zero", () => {
    const report = statsReportModel(result(), META);
    expect(report.estimates[1]).toEqual({
      label: "slope",
      value: "1.25",
      se: "—",
      lower: "—",
      upper: "—",
    });
  });

  it("reads p-values through pText and keeps the adjustment", () => {
    const test = statsReportModel(result(), META).tests[0];
    expect(test?.p).toBe("p < 0.0001");
    expect(test?.adjusted).toBe("p < 0.0001 (holm)");
    expect(test?.df).toBe("26");
  });

  it("maps a table's cells by the column's kind", () => {
    const table = statsReportModel(result(), META).tables[0];
    expect(table?.columns).toEqual(["x", "p"]);
    expect(table?.rows[0]).toEqual(["1.5", "p < 0.0001"]);
    expect(table?.rows[1]?.[1]).not.toBe("0");
  });

  it("lists the request's fields as labelled inputs", () => {
    const report = statsReportModel(result(), {
      ...META,
      request: { x: "strength", y: "age", groups: ["a", "b"], empty: null },
    });
    expect(report.inputs).toEqual([
      { label: "x", value: "strength" },
      { label: "y", value: "age" },
      { label: "groups", value: "a, b" },
    ]);
  });

  it("lists excluded rows and counts those not listed", () => {
    const report = statsReportModel(result(), META);
    expect(report.excluded).toEqual([{ index: 4, reason: "missing value" }]);
    expect(report.excludedUnlisted).toBe(1);
  });
});
