import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { components } from "../api/schema";
import { ChartPanel } from "./ChartPanel";
import { modelColor } from "./traces";

type FitBundle = components["schemas"]["FitBundle"];
type RankedFit = components["schemas"]["RankedFit"];
type RowCurve = components["schemas"]["RowCurve"];
type Trace = { mode?: string; fill?: string; name?: string; line?: { color?: string } };

const captured = vi.hoisted(() => ({
  traces: [] as Trace[],
  layout: {} as Record<string, unknown>,
  pngCalls: [] as Array<[unknown, string]>,
  svgCalls: [] as Array<[unknown, string]>,
}));

// jsdom cannot host a real Plotly graph; capture the traces the panel builds.
vi.mock("../components/PlotChart", () => ({
  PlotChart: ({ traces, layout }: { traces: Trace[]; layout: Record<string, unknown> }) => {
    captured.traces = traces;
    captured.layout = layout;
    return <div data-testid="plot" />;
  },
  downloadPlotPng: (...args: [unknown, string]) => {
    captured.pngCalls.push(args);
  },
  downloadPlotSvg: (...args: [unknown, string]) => {
    captured.svgCalls.push(args);
  },
}));

const dataset = {
  id: "ds-1",
  name: "growth.csv",
  n_rows: 2,
  columns: ["x", "y"],
  x_column: "x",
  y_column: "y",
  weight_column: null,
  issues: [],
  created_at: "2026-11-17T05:00:00Z",
  points: { n_total: 2, x: [1, 2], y: [2, 4], w: null },
  table_stored: true,
  table_columns: [
    { name: "x", kind: "number" as const, n_missing: 0 },
    { name: "y", kind: "number" as const, n_missing: 0 },
  ],
};

const RANKED = [1, 2, 3].map(
  (rank) =>
    ({
      rank,
      model_id: `m${rank}`,
      name: `Model ${rank}`,
      status: "converged",
      metrics: { k: 2, n: 10 },
    }) as unknown as RankedFit,
);

function storedCurves(): Record<string, RowCurve> {
  const curves: Record<string, RowCurve> = {};
  for (const row of RANKED) {
    curves[row.model_id] = { x: [0, 1], y: [2, row.rank] } as unknown as RowCurve;
  }
  return curves;
}

describe("ChartPanel show top 3", () => {
  it("enables the toggle only when at least two stored curves can be overlaid", () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    const { unmount } = render(
      <ChartPanel dataset={dataset} bundle={bundle} dark={false} />,
    );
    expect(
      (screen.getByRole("checkbox", { name: /three best-ranked/i }) as HTMLInputElement).disabled,
    ).toBe(true);
    unmount();
    render(
      <ChartPanel
        dataset={dataset}
        bundle={bundle}
        dark={false}
        rankingRows={RANKED}
        storedCurves={storedCurves()}
        selectedRowId="m1"
      />,
    );
    expect(
      (screen.getByRole("checkbox", { name: /three best-ranked/i }) as HTMLInputElement).disabled,
    ).toBe(false);
  });

  it("gives tied ranks (1, 2, 2) three distinct overlay colours by position", async () => {
    const tied = [
      { rank: 1, model_id: "a", name: "Model a", status: "converged", metrics: { k: 2, n: 10 } },
      { rank: 2, model_id: "b", name: "Model b", status: "converged", metrics: { k: 2, n: 10 } },
      { rank: 2, model_id: "c", name: "Model c", status: "converged", metrics: { k: 2, n: 10 } },
    ] as unknown as RankedFit[];
    const curves: Record<string, RowCurve> = {};
    for (const row of tied) {
      curves[row.model_id] = { x: [0, 1], y: [2, 1] } as unknown as RowCurve;
    }
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(
      <ChartPanel
        dataset={dataset}
        bundle={bundle}
        dark={false}
        rankingRows={tied}
        storedCurves={curves}
        selectedRowId="a"
      />,
    );
    const user = userEvent.setup();
    await user.click(screen.getByRole("checkbox", { name: /three best-ranked/i }));
    const curvesShown = captured.traces.filter(
      (trace) => trace.mode === "lines" && trace.fill === undefined,
    );
    expect(curvesShown).toHaveLength(3);
    expect(curvesShown.map((trace) => trace.line?.color)).toEqual([
      modelColor(1),
      modelColor(2),
      modelColor(3),
    ]);
    expect(new Set(curvesShown.map((trace) => trace.line?.color)).size).toBe(3);
    expect(curvesShown.map((trace) => trace.name)).toEqual(["Model a", "Model b", "Model c"]);
  });

  it("colours the single curve by the selected row's position, not its tied rank", () => {
    const tied = [
      { rank: 1, model_id: "a", name: "Model a", status: "converged", metrics: { k: 2, n: 10 } },
      { rank: 2, model_id: "b", name: "Model b", status: "converged", metrics: { k: 2, n: 10 } },
      { rank: 2, model_id: "c", name: "Model c", status: "converged", metrics: { k: 2, n: 10 } },
    ] as unknown as RankedFit[];
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(
      <ChartPanel dataset={dataset} bundle={bundle} dark={false} rankingRows={tied} selectedRowId="c" />,
    );
    const curve = captured.traces.find((trace) => trace.name === "Fitted curve");
    expect(curve?.line?.color).toBe(modelColor(3)); // position 3, though its rank is 2
  });

  it("toggles on and off without losing the chart", async () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(
      <ChartPanel
        dataset={dataset}
        bundle={bundle}
        dark={false}
        rankingRows={RANKED}
        storedCurves={storedCurves()}
        selectedRowId="m1"
      />,
    );
    const toggle = screen.getByRole("checkbox", { name: /three best-ranked/i });
    const user = userEvent.setup();
    await user.click(toggle);
    expect((toggle as HTMLInputElement).checked).toBe(true);
    expect(screen.getByTestId("plot")).toBeTruthy();
  });
});

describe("ChartPanel Monte Carlo band toggle", () => {
  const band = {
    kind: "monte_carlo",
    level: 0.95,
    x: [0, 1],
    fit: [2, 1],
    lower: [1.8, 0.8],
    upper: [2.2, 1.2],
    extrapolated: [false, false],
    df: 38,
    note: "monte carlo",
    pointwise: true,
  };

  it("is disabled without a Monte-Carlo band", () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
      monte_carlo_band: null,
    } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    expect(
      (screen.getByRole("checkbox", { name: /Monte Carlo band/i }) as HTMLInputElement).disabled,
    ).toBe(true);
  });

  it("starts off and adds the band trace to the chart when checked", async () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
      monte_carlo_band: band,
    } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    const toggle = screen.getByRole("checkbox", {
      name: /Monte Carlo band/i,
    }) as HTMLInputElement;
    expect(toggle.disabled).toBe(false);
    expect(toggle.checked).toBe(false);
    expect(captured.traces.map((t) => t.name)).not.toContain("95% Monte Carlo band");
    const user = userEvent.setup();
    await user.click(toggle);
    expect(toggle.checked).toBe(true);
    expect(captured.traces.map((t) => t.name)).toContain("95% Monte Carlo band");
  });
});

describe("ChartPanel banners for problem fits", () => {
  it("renders NO duplicate banner for a non-converged fit (ResultsTabs owns the one banner)", () => {
    const bundle = { result: { status: "not_converged" } } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByTestId("plot")).toBeTruthy();
  });

  it("keeps the warning when a fit converged but no curve could be sampled", () => {
    const bundle = {
      result: { status: "converged" },
      curve: null,
      curve_reason: "the fit range lies outside the data",
    } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    const warning = screen.getByText(/no curve could be sampled/);
    expect(warning.textContent).toContain("the fit range lies outside the data");
  });
});

describe("ChartPanel export menu", () => {
  beforeEach(() => {
    captured.pngCalls = [];
    captured.svgCalls = [];
  });

  it("lists SVG beside PNG and hands the chart root and dataset name to the SVG export", async () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    expect(screen.getByRole("button", { name: "Download PNG" })).toBeTruthy();
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Download SVG" }));
    expect(captured.svgCalls).toHaveLength(1);
    expect(captured.svgCalls[0]?.[1]).toBe("growth.csv");
    expect(captured.pngCalls).toEqual([]);
  });

  it("leaves the PNG export working as before", async () => {
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(<ChartPanel dataset={dataset} bundle={bundle} dark={false} />);
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Download PNG" }));
    expect(captured.pngCalls).toHaveLength(1);
    expect(captured.pngCalls[0]?.[1]).toBe("growth.csv");
    expect(captured.svgCalls).toEqual([]);
  });
});

describe("ChartPanel equation caption", () => {
  it("shows the selected row's fitted equation on the chart", () => {
    const rows = [
      {
        rank: 1,
        model_id: "power",
        name: "Power",
        status: "converged",
        equation_fitted: "y = 2.35*x**0.89",
        metrics: { k: 2, n: 10 },
      },
    ] as unknown as RankedFit[];
    const bundle = {
      result: { status: "converged" },
      curve: { x: [0, 1], y: [2, 1] },
      confidence_band: null,
      prediction_band: null,
    } as unknown as FitBundle;
    render(
      <ChartPanel dataset={dataset} bundle={bundle} dark={false} rankingRows={rows} selectedRowId="power" />,
    );
    const annotations = captured.layout.annotations as Array<{ text?: string }>;
    expect(annotations).toHaveLength(1);
    expect(annotations[0]?.text).toContain("Power");
    expect(annotations[0]?.text).toContain("y = 2.35*x^0.89");
  });
});
