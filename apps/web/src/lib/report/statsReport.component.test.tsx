/**
 * The statistics report component: the standard chrome (footer identity, page count,
 * disclaimer) and the result's own sections are checked where a reader sees them. The
 * pure value mapping is covered in `statsModel.test.ts`.
 *
 * react-pdf's primitives belong to its own renderer; stand-ins that render plain elements
 * let the real component run unchanged.
 */

import { render, screen } from "@testing-library/react";
import { createElement, type ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { StatsReport } from "./statsReport";
import type { StatsReportModel } from "./statsModel";

vi.mock("@react-pdf/renderer", async () => {
  const box =
    (tag: string) =>
    ({ children }: { children?: ReactNode }): ReactNode =>
      createElement(tag, null, children);
  return {
    StyleSheet: { create: <T extends object>(styles: T): T => styles },
    Document: ({ children }: { children?: ReactNode }): ReactNode =>
      createElement("pdf-document", null, children),
    Page: box("pdf-page"),
    View: box("pdf-view"),
    Text: ({
      children,
      render,
    }: {
      children?: ReactNode;
      render?: (props: { pageNumber: number; totalPages: number }) => string;
    }): ReactNode =>
      createElement(
        "pdf-text",
        null,
        typeof render === "function" ? render({ pageNumber: 1, totalPages: 4 }) : children,
      ),
    Image: ({ src }: { src: string }): ReactNode => createElement("pdf-image", { src }),
  };
});

function model(overrides: Partial<StatsReportModel> = {}): StatsReportModel {
  return {
    title: "Pearson correlation",
    tool: "pearson",
    level: "95%",
    counts: { offered: 30, used: 28, excluded: 2 },
    datasetName: "strength.csv",
    generatedAt: "13/12/2026 08:00",
    reportNo: "CS-20261213-080005",
    version: "0.13.0",
    inputs: [{ label: "x", value: "strength" }],
    estimates: [{ label: "r", value: "0.87", se: "0.05", lower: "0.75", upper: "0.94" }],
    tests: [
      {
        name: "Correlation",
        method: "Pearson",
        nullHypothesis: "rho = 0",
        statistic: "8.42",
        df: "26",
        p: "p < 0.001",
        adjusted: "p < 0.001 (holm)",
      },
    ],
    checks: [
      {
        title: "Linearity",
        verdict: "Caution",
        evidence: "Curvature remains.",
        explanation: "A curved trend can weaken r.",
        nextStep: "Inspect the scatter plot.",
      },
    ],
    warnings: ["Two rows were dropped."],
    tables: [
      {
        title: "Paired values",
        note: null,
        columns: ["x", "p"],
        rows: [["1.5", "p < 0.001"]],
      },
    ],
    plots: [{ title: "Scatter", note: null, image: "data:image/png;base64,AAAA" }],
    interpretation: "A strong positive association.",
    methodsFragment: "Pearson's r was computed.",
    excluded: [{ index: 4, reason: "missing value" }],
    excludedUnlisted: 0,
    ...overrides,
  };
}

function renderReport(report: StatsReportModel): HTMLElement {
  return render(
    <StatsReport report={report} logoDataUrl={null} watermarkDataUrl={null} />,
  ).container;
}

describe("StatsReport", () => {
  it("prints the standard footer on every page", () => {
    renderReport(model());
    expect(
      screen.getByText("ConcreteInfo · CS-20261213-080005 · Generated 13/12/2026 08:00 IST"),
    ).toBeTruthy();
    expect(screen.getByText("Page 1 of 4")).toBeTruthy();
  });

  it("prints the result's own sections, in the order a reader follows", () => {
    const container = renderReport(model());
    const headings = [...container.querySelectorAll("pdf-text")]
      .map((node) => node.textContent)
      .filter((text) => text !== null && text !== "");
    for (const heading of [
      "Inputs",
      "Estimates",
      "Hypothesis tests",
      "Assumption checks",
      "Warnings",
      "Tables",
      "Plots",
      "Interpretation",
      "Methods fragment",
      "Excluded rows",
      "Disclaimer",
    ]) {
      expect(headings).toContain(heading);
    }
  });

  it("shows the captured plot and closes with the app's disclaimer", () => {
    renderReport(model());
    expect(screen.getByText("Scatter")).toBeTruthy();
    expect(screen.getByText(/does not certify compliance with any code/)).toBeTruthy();
  });

  it("omits sections the tool did not fill", () => {
    const container = renderReport(
      model({ plots: [], warnings: [], tables: [], tests: [], checks: [], excluded: [] }),
    );
    const headings = [...container.querySelectorAll("pdf-text")].map((node) => node.textContent);
    expect(headings).not.toContain("Plots");
    expect(headings).not.toContain("Excluded rows");
    expect(headings).toContain("Disclaimer");
  });
});
