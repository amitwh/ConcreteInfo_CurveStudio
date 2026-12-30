import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi, type MockInstance } from "vitest";
import { AuthProvider } from "../api/auth";
import { ApiError, api } from "../api/client";
import type { components } from "../api/schema";
import { ThemeProvider } from "../components/ThemeToggle";
import { setWebglSupportedForTests } from "../workspace/traces";
import {
  clear as clearWorkspaceCache,
  getDatasets,
  getDetail,
  getFits,
  getModels,
  METADATA_TTL_MS,
} from "../workspace/workspaceCache";
import { WorkspacePage } from "./WorkspacePage";

// jsdom cannot host a real Plotly graph; this test is about the workspace's UI state.
const plotMocks = vi.hoisted(() => ({
  exportPlotPngDataUrl: vi.fn(async (_root: HTMLElement | null) => "data:image/png;base64,AAAA"),
  exportStatsPdf: vi.fn(async (..._args: unknown[]) => {}),
}));

vi.mock("../components/PlotChart", () => ({
  PlotChart: ({
    outerRef,
    ariaLabel,
  }: {
    outerRef?: { current: HTMLDivElement | null };
    ariaLabel: string;
  }) => (
    <div
      ref={(element) => {
        if (outerRef !== undefined) outerRef.current = element;
      }}
      data-testid="plot"
      data-aria-label={ariaLabel}
    />
  ),
  downloadPlotPng: () => {},
  downloadPlotSvg: () => {},
  exportPlotPngDataUrl: plotMocks.exportPlotPngDataUrl,
}));

vi.mock("../lib/report/statsExport", () => ({
  exportStatsPdf: plotMocks.exportStatsPdf,
}));

type DatasetOut = components["schemas"]["DatasetOut"];
type DatasetDetailOut = components["schemas"]["DatasetDetailOut"];
type FitSummaryOut = components["schemas"]["FitSummaryOut"];
type FitBundle = components["schemas"]["FitBundle"];
type AutofitSummaryOut = components["schemas"]["AutofitSummaryOut"];
type AutofitOut = components["schemas"]["AutofitOut"];
type RankedFit = components["schemas"]["RankedFit"];
type JobOut = components["schemas"]["JobOut"];
type StatsToolsOut = components["schemas"]["StatsToolsOut"];
type StatResultOut = components["schemas"]["StatResultOut"];
type StatResultSummaryOut = components["schemas"]["StatResultSummaryOut"];

/** The page under its providers: theme, auth, and the query client the app has at its root. */
function renderPage(initialMode: "manual" | "stats" | null = null) {
  return render(
    <QueryClientProvider client={new QueryClient()}>
      <ThemeProvider>
        <AuthProvider>
          <MemoryRouter>
            <WorkspacePage initialMode={initialMode} />
          </MemoryRouter>
        </AuthProvider>
      </ThemeProvider>
    </QueryClientProvider>,
  );
}

const DATASET: DatasetOut = {
  id: "ds-1",
  name: "growth.csv",
  n_rows: 2,
  columns: ["x", "y"],
  x_column: "x",
  y_column: "y",
  weight_column: null,
  issues: [],
  created_at: "2026-11-17T05:00:00Z",
};

const DETAIL: DatasetDetailOut = {
  ...DATASET,
  points: { n_total: 2, x: [1, 2], y: [2, 4], w: null },
  table_stored: true,
  table_columns: [
    { name: "x", kind: "number", n_missing: 0 },
    { name: "y", kind: "number", n_missing: 0 },
  ],
};

/** A dataset far above the chart's large-dataset threshold (traces.ts): its selection is
 *  where the WebGL path's larger sample request shows. */
const DATASET_BIG: DatasetOut = {
  ...DATASET,
  id: "ds-2",
  name: "gen-1m.csv",
  n_rows: 1_000_000,
  created_at: "2026-11-17T06:00:00Z",
};

const DETAIL_BIG: DatasetDetailOut = {
  ...DATASET_BIG,
  points: { n_total: 1_000_000, x: [1, 2], y: [2, 4], w: null },
  table_stored: true,
  table_columns: [],
};

const SUMMARY: AutofitSummaryOut = {
  id: "af-1",
  dataset_id: "ds-1",
  created_at: "2026-11-17T09:00:00Z",
  best_model_id: "exp_decay",
  n_candidates: 1,
  rank_by: "best_overall",
};

const ROW = {
  rank: 1,
  model_id: "exp_decay",
  name: "Exponential decay",
  category: "Exponential",
  equation_fitted: "y = 2 * exp(-0.3 * x)",
  metrics: { k: 2, n: 40, r2: 0.99, adj_r2: 0.98, rmse: 0.05, aicc: -120, bic: -117, cv_rmse: 0.06 },
  status: "converged",
} as RankedFit;

const STORED: AutofitOut = {
  id: "af-1",
  dataset_id: "ds-1",
  created_at: "2026-11-17T09:00:00Z",
  best_model_id: "exp_decay",
  n_candidates: 1,
  rank_by: "best_overall",
  partial: false,
  result: {
    config: { rank_by: "best_overall" } as unknown as AutofitOut["result"]["config"],
    dataset_fingerprint: "fp",
    n_active: 40,
    ranked: [ROW],
    outcomes: [],
    skipped: {},
    unconverged: {},
    exact_fits: [],
    warnings: [],
    cancelled: false,
    elapsed_seconds: 1.2,
    curves: {},
    overfitting_note: null,
  },
} as unknown as AutofitOut;

const FIT_SUMMARY: FitSummaryOut = {
  id: "fit-1",
  dataset_id: "ds-1",
  created_at: "2026-11-17T08:00:00Z",
  status: "converged",
  spec: { model: { kind: "registered", id: "exp_decay" } },
};

/** Only the fields the chart, the opened-result modal's reused tabs (the equation tab
 *  reads the method/provenance block) and History tab touch. */
const FIT_BUNDLE = {
  result: {
    status: "converged",
    termination_reason: "converged",
    model_id: "quadratic",
    equation: "y = a + b * x",
    equation_fitted: null,
    method: "trf",
    loss: "linear",
    n_starts: 1,
    provenance: { seed: 7 },
    parameters: [],
  },
  equation_text: "y = a + b * x",
  curve: null,
  confidence_band: null,
  prediction_band: null,
} as unknown as FitBundle;

/** A bundle whose statistics and parameters the modal's reused tabs can render. */
const RICH_BUNDLE = {
  ...FIT_BUNDLE,
  result: {
    ...FIT_BUNDLE.result,
    model_id: "exp_decay",
    equation_fitted: "y = 2.05 * exp(-0.32 * x)",
    parameters: [{ name: "a", value: 2.05, std_err: 0.01, ci_low: 2.03, ci_high: 2.07 }],
    stats: {
      n: 40,
      k: 2,
      df: 38,
      r2: 0.99,
      adj_r2: 0.98,
      rmse: 0.05,
      sse: 0.1,
      mae: 0.04,
      residual_se: 0.05,
    },
  },
  summary: {
    criteria: { aic: -120, aicc: -119.8, bic: -117, convention: "as printed in reports" },
    cv: null,
    result_summary: {},
    diagnostics: { tests: [] },
    warnings: [],
  },
} as unknown as FitBundle;

/** The bundle GET /fits/fit-1 answers with; the modal test swaps in the richer one. */
let fitBundle: FitBundle = FIT_BUNDLE;

/** When true the bundle GET rejects, so the opened result never arrives. */
let fitBundleFails = false;

const FAILED_JOB: JobOut = {
  id: "job-1",
  kind: "fit",
  status: "failed",
  dataset_id: "ds-1",
  spec: {},
  result_ref: null,
  error_code: "FIT_ERROR",
  error_message: "the fit failed",
  created_at: "2026-11-17T10:00:00Z",
  started_at: null,
  finished_at: null,
} as JobOut;

/** The statistics catalogue the page fetches once. */
const STAT_TOOLS: StatsToolsOut = {
  families: [
    ["summarise", "Summarise"],
    ["power", "Sample size and power"],
  ],
  tools: [
    {
      name: "descriptives",
      family: "summarise",
      title: "Descriptive statistics",
      summary: "Summarises one numeric column: centre, spread and shape.",
      needs_data: true,
      max_rows: null,
      fields: [
        {
          name: "values",
          label: "Values",
          kind: "column",
          required: true,
          description: "The numeric column to summarise.",
          option_schema: null,
        },
        {
          name: "groups",
          label: "Groups",
          kind: "group",
          required: false,
          description: null,
          option_schema: null,
        },
        {
          name: "level",
          label: "Level",
          kind: "option",
          required: false,
          description: "The confidence level.",
          option_schema: { type: "number", default: 0.95 },
        },
      ],
    },
    {
      name: "power",
      family: "power",
      title: "Sample size and power",
      summary: "Finds the sample size a target power needs, or the power a given size reaches.",
      needs_data: false,
      max_rows: null,
      fields: [],
    },
  ],
};

/** One stored result with a plot, as a run answers. */
const STAT_RESULT: StatResultOut = {
  id: "stat-1",
  tool: "descriptives",
  title: "Descriptive statistics",
  dataset_id: "ds-1",
  request: { values: "x" },
  created_at: "2026-11-17T10:00:00Z",
  result: {
    tool: "descriptives",
    title: "Descriptive statistics",
    level: 0.95,
    estimates: [],
    tests: [],
    assumptions: [],
    warnings: [],
    tables: [],
    plots: [
      {
        kind: "scatter",
        title: "Values against row",
        x_label: "Row",
        y_label: "Value",
        x: [1, 2],
        y: [2, 4],
        lines: [],
        band: null,
        note: null,
      },
      {
        kind: "scatter",
        title: "Second plot",
        x_label: "Row",
        y_label: "Value",
        x: [3, 4],
        y: [6, 8],
        lines: [],
        band: null,
        note: null,
      },
    ],
    interpretation: "The column was summarised.",
    methods_fragment: "Means were summarised.",
    counts: { n_offered: 2, n_used: 2, n_excluded: 0 },
    excluded: [],
    excluded_unlisted: 0,
  },
};

/** A run refusal the next statistics POST rejects with; null means a normal answer. */
let statRunFails: ApiError | null = null;

const STAT_SUMMARY: StatResultSummaryOut = {
  id: "stat-1",
  tool: "descriptives",
  title: "Descriptive statistics",
  dataset_id: "ds-1",
  created_at: "2026-11-17T10:00:00Z",
};

let storedStatistics: StatResultSummaryOut[] = [];

/** When true the open-row call answers with an existing fit instead of a polled job. */
let openAsExistingFit = false;

/** When true the dataset list also holds the 1M-row dataset (newest first). */
let bigListed = false;

/** When true the account has no datasets at all — the whole-workspace empty state. */
let noDatasets = false;

/** Every route WorkspacePage hits on mount, on selection and while opening a row. */
function route(path: string, options?: RequestInit): Promise<unknown> {
  if (path === "/datasets") {
    if (noDatasets) return Promise.resolve([]);
    return Promise.resolve(bigListed ? [DATASET_BIG, DATASET] : [DATASET]);
  }
  if (path === "/models") return Promise.resolve([]);
  if (path === "/datasets/ds-1?points=20000") return Promise.resolve(DETAIL);
  if (path === "/datasets/ds-2?points=20000" || path === "/datasets/ds-2?points=1000000") {
    return Promise.resolve(DETAIL_BIG);
  }
  if (path === "/datasets/ds-2/fits") return Promise.resolve([]);
  if ((path === "/datasets/ds-1" || path === "/datasets/ds-2") && options?.method === "DELETE") {
    return Promise.resolve(null);
  }
  if (path === "/datasets/ds-1/autofits") return Promise.resolve([SUMMARY]);
  if (path === "/autofits/af-1") return Promise.resolve(STORED);
  if (path === "/datasets/ds-1/fits") return Promise.resolve([FIT_SUMMARY]);
  if (path === "/fits/fit-1") {
    // The GET loads an opened row's bundle; the DELETE fails to surface a fit error.
    if (options?.method === "DELETE") {
      return Promise.reject(new ApiError(404, "NOT_FOUND", "the fit does not exist", null));
    }
    if (fitBundleFails) {
      return Promise.reject(new ApiError(500, "INTERNAL_ERROR", "the fit could not be read", null));
    }
    return Promise.resolve(fitBundle);
  }
  if (path === "/autofits/af-1/rows/exp_decay/open") {
    return Promise.resolve(
      openAsExistingFit
        ? { fit_id: "fit-1", job_id: null }
        : { fit_id: null, job_id: "job-1" },
    );
  }
  if (path === "/jobs/job-1") return Promise.resolve(FAILED_JOB);
  if (path === "/stats/tools") return Promise.resolve(STAT_TOOLS);
  if (path === "/stats/results") return Promise.resolve(storedStatistics);
  if (path === "/stats/results?dataset_id=ds-1") return Promise.resolve(storedStatistics);
  if (path === "/stats/results/stat-1") return Promise.resolve(STAT_RESULT);
  if (path === "/datasets/ds-1/stats/descriptives" || path === "/stats/power") {
    return statRunFails === null ? Promise.resolve(STAT_RESULT) : Promise.reject(statRunFails);
  }
  return Promise.reject(new Error(`unexpected request: ${path}`));
}

let request: MockInstance;

beforeEach(() => {
  openAsExistingFit = false;
  bigListed = false;
  noDatasets = false;
  statRunFails = null;
  storedStatistics = [];
  fitBundle = FIT_BUNDLE;
  fitBundleFails = false;
  // The workspace's fetch cache is module-level: a test must not meet another's data.
  clearWorkspaceCache();
  window.sessionStorage.clear();
  plotMocks.exportPlotPngDataUrl.mockClear();
  plotMocks.exportStatsPdf.mockClear();
  request = vi.spyOn(api, "request").mockImplementation(
    (async (path: string, options?: RequestInit) =>
      route(String(path), options)) as unknown as typeof api.request,
  );
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
  setWebglSupportedForTests(null);
  window.sessionStorage.clear();
});

/** Let the mocked promises resolve and React apply the resulting state. */
async function flush(): Promise<void> {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0);
  });
}

describe("WorkspacePage — opened Auto-fit rows", () => {
  it("re-enables the ranking table's Open buttons when the opened-row job fails", async () => {
    renderPage();
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    const open = screen.getByRole("button", { name: "Row actions for Exponential decay" }) as HTMLButtonElement;
    expect(open.disabled).toBe(false);
    fireEvent.click(open);
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    const busy = screen.getByRole("button", { name: "Row actions for Exponential decay" }) as HTMLButtonElement;
    expect(busy.disabled).toBe(true);
    expect(busy.textContent).toBe("Opening…");
    expect(request).toHaveBeenCalledWith("/autofits/af-1/rows/exp_decay/open", {
      method: "POST",
    });

    // The poller sees the job fail; the table must not stay locked on "Opening…".
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    const reopened = screen.getByRole("button", { name: "Row actions for Exponential decay" }) as HTMLButtonElement;
    expect(reopened.disabled).toBe(false);
    expect(reopened.textContent).toBe("Actions");
  });
});

describe("WorkspacePage — opened results open in a modal", () => {
  async function selectDataset(): Promise<void> {
    renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
  }

  it("opens the result in the house modal with the tabs' own rendering", async () => {
    openAsExistingFit = true;
    fitBundle = RICH_BUNDLE;
    await selectDataset();

    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    await flush();

    const dialog = screen.getByRole("dialog", { name: "Opened result — Exponential decay" });
    expect(within(dialog).getByText("Model equation")).toBeTruthy();
    expect(within(dialog).getByRole("columnheader", { name: "Parameter" })).toBeTruthy();
    expect(within(dialog).getByText("Adjusted R²")).toBeTruthy();

    // Escape closes it again.
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByRole("dialog", { name: /Opened result/ })).toBeNull();
  });

  it("says the fit is in flight in the modal while the opened-row job runs", async () => {
    await selectDataset();

    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();

    expect(
      screen.getByText(/Fitting this model — the result opens here when it is ready/),
    ).toBeTruthy();
  });

  it("shows the fit's load failure in the modal instead of waiting forever", async () => {
    openAsExistingFit = true;
    fitBundleFails = true;
    await selectDataset();

    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    await flush();

    const dialog = screen.getByRole("dialog", { name: "Opened result — Exponential decay" });
    expect(within(dialog).getByRole("alert").textContent).toContain("the fit could not be read");
    expect(within(dialog).queryByText("Model equation")).toBeNull();
  });

  it("shows the server's failure reason in the modal when the opened-row job fails", async () => {
    await selectDataset();

    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    await flush();

    const dialog = screen.getByRole("dialog", { name: "Opened result — Exponential decay" });
    expect(within(dialog).getByRole("alert").textContent).toContain("the fit failed");
    expect(within(dialog).queryByText(/not available right now/)).toBeNull();
  });
});

describe("WorkspacePage — layout and errors", () => {
  async function selectDataset(): Promise<void> {
    renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
  }

  it("renders the results in the full-width results row, not the middle column", async () => {
    await selectDataset();
    const results = document.querySelector(".workspace__results");
    const main = document.querySelector(".workspace__main");
    expect(results).not.toBeNull();
    expect(results?.querySelector('[aria-label="Auto-fit"]')).not.toBeNull();
    expect(main?.querySelector('[aria-label="Auto-fit"]')).toBeNull();
  });

  it("shows a fit error (e.g. a failed delete) above the results in opened-row mode", async () => {
    openAsExistingFit = true;
    await selectDataset();

    // Open the row: the route answers with an existing fit, so no job is polled.
    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    await flush();

    // Delete the opened fit from History; the route rejects.
    fireEvent.click(screen.getByRole("tab", { name: "History" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete fit fit-1" }));
    fireEvent.click(screen.getByRole("button", { name: "Delete" }));
    await flush();

    const results = document.querySelector(".workspace__results");
    expect(results?.textContent).toContain("the fit does not exist");
    expect(screen.getByRole("tab", { name: "History" })).toBeTruthy();
  });
});

describe("WorkspacePage — opening a row selects it", () => {
  it("moves the selection to the opened row so the chart, colour and ranking agree", async () => {
    const second = {
      ...ROW,
      rank: 2,
      model_id: "quadratic",
      name: "Quadratic",
      category: "Polynomial",
      equation_fitted: "y = 1 + 0.5*x + 0.1*x^2",
    } as RankedFit;
    const twoRows = {
      ...STORED,
      n_candidates: 2,
      result: { ...STORED.result, ranked: [ROW, second] },
    } as AutofitOut;
    request.mockImplementation((async (path: string, options?: RequestInit) =>
      String(path) === "/autofits/af-1" ? twoRows : route(String(path), options)) as unknown as typeof api.request);

    const { container } = renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    const rows = Array.from(container.querySelectorAll("tr.ranking-row"));
    expect(rows).toHaveLength(2);
    expect(rows[0]?.getAttribute("aria-selected")).toBe("true");
    expect(rows[1]?.getAttribute("aria-selected")).toBe("false");

    // Open the second row: the selection must follow it, otherwise the chart draws the
    // opened fit in the first row's colour and nothing looks like it changed.
    const kebabs = screen.getAllByRole("button", { name: /Row actions for / });
    fireEvent.click(kebabs[1] as HTMLButtonElement);
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();

    const after = Array.from(container.querySelectorAll("tr.ranking-row"));
    expect(after[1]?.getAttribute("aria-selected")).toBe("true");
    expect(after[0]?.getAttribute("aria-selected")).toBe("false");
  });
});

describe("WorkspacePage — selecting a row after opening it", () => {
  it("keeps the opened result when its own row is clicked, and drops it for another row", async () => {
    const second = {
      ...ROW,
      rank: 2,
      model_id: "quadratic",
      name: "Quadratic",
      category: "Polynomial",
      equation_fitted: "y = 1 + 0.5*x + 0.1*x^2",
    } as RankedFit;
    const twoRows = {
      ...STORED,
      n_candidates: 2,
      result: { ...STORED.result, ranked: [ROW, second] },
    } as AutofitOut;
    openAsExistingFit = true; // the open answers with a ready fit, so no job polling
    request.mockImplementation((async (path: string, options?: RequestInit) => {
      const target = String(path);
      if (target === "/autofits/af-1") return twoRows;
      // Any row's Open answers with the ready fit, so no job polling is involved.
      if (target.endsWith("/open")) return { fit_id: "fit-1", job_id: null };
      return route(target, options);
    }) as unknown as typeof api.request);

    const { container } = renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    const kebabs = screen.getAllByRole("button", { name: /Row actions for / });
    fireEvent.click(kebabs[1] as HTMLButtonElement);
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    expect(screen.queryByText("Parameters")).not.toBeNull();

    // Clicking the row whose fit is open must not throw that fit away.
    const rows = () => Array.from(container.querySelectorAll("tr.ranking-row"));
    fireEvent.click(rows()[1]?.querySelector(".ranking-row__name") as HTMLElement);
    await flush();
    expect(screen.queryByText("Parameters")).not.toBeNull();

    // Selecting a different row goes back to that row's own curve.
    fireEvent.click(rows()[0]?.querySelector(".ranking-row__name") as HTMLElement);
    await flush();
    expect(screen.queryByText("Parameters")).toBeNull();
  });
});

describe("WorkspacePage — statistics mode", () => {
  async function selectDataset(): Promise<void> {
    renderPage("stats");
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
  }

  async function runDescriptives(): Promise<void> {
    await selectDataset();
    fireEvent.change(screen.getByLabelText("Tool"), { target: { value: "descriptives" } });
    await flush();
    fireEvent.click(screen.getByRole("button", { name: "Run the tool" }));
    await flush();
    await flush();
  }

  it("puts the statistics form and history in the side and the result in the middle", async () => {
    storedStatistics = [STAT_SUMMARY];
    renderPage("stats");
    await flush();
    await flush();

    const side = document.querySelector(".workspace__side");
    const main = document.querySelector(".workspace__main");
    expect(document.querySelector(".workspace")?.classList.contains("workspace--stats")).toBe(true);
    expect(side?.querySelector('[aria-label="Statistics"]')).not.toBeNull();
    expect(side?.textContent).toContain("Stored results");
    expect(main?.textContent).toContain("Run a tool to see its result here");
    // The full-width results band belongs to the fit modes only.
    expect(document.querySelector(".workspace__results")).toBeNull();
    expect(screen.queryByTestId("plot")).toBeNull();
  });

  it("shows the fit chart again after leaving Statistics", async () => {
    await selectDataset();
    expect(screen.queryByTestId("plot")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Auto-fit" }));
    await flush();
    expect(screen.getByTestId("plot")).not.toBeNull();
    expect(document.querySelector(".workspace")?.classList.contains("workspace--stats")).toBe(false);
  });

  it("keeps the stored results when the dataset already selected is clicked again", async () => {
    storedStatistics = [STAT_SUMMARY];
    await selectDataset();
    expect(screen.queryByText("Stored results")).not.toBeNull();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    expect(screen.queryByText("Stored results")).not.toBeNull();
    const history = screen.getByLabelText("Statistics history");
    expect(history.textContent).toContain("Descriptive statistics");
  });

  it("starts no fit and no Auto-fit when a dataset is selected", async () => {
    await selectDataset();
    const calls = request.mock.calls.map((call) => [String(call[0]), call[1]] as const);
    const fitPosts = calls.filter(
      ([path, options]) => path.endsWith("/fits") && options?.method === "POST",
    );
    const autofitCalls = calls.filter(
      ([path]) => path.endsWith("/autofit") || path.endsWith("/autofits"),
    );
    expect(fitPosts).toHaveLength(0);
    expect(autofitCalls).toHaveLength(0);
  });

  it("shows a refused run's message with its code and keeps the previous result", async () => {
    await runDescriptives();
    expect(
      screen.queryByRole("heading", { name: "Descriptive statistics" }),
    ).not.toBeNull();

    statRunFails = new ApiError(422, "VALIDATION_ERROR", "the tool refused this request", {
      code: "TOO_MANY_ROWS",
    });
    fireEvent.click(screen.getByRole("button", { name: "Run the tool" }));
    await flush();
    await flush();

    expect(screen.queryByText(/the tool refused this request/)).not.toBeNull();
    expect(screen.queryByText(/TOO_MANY_ROWS/)).not.toBeNull();
    expect(
      screen.queryByRole("heading", { name: "Descriptive statistics" }),
    ).not.toBeNull();
  });

  it("shows a 413 TOO_MANY_ROWS refusal's message", async () => {
    await selectDataset();
    fireEvent.change(screen.getByLabelText("Tool"), { target: { value: "descriptives" } });
    await flush();

    statRunFails = new ApiError(413, "TOO_LARGE", "this dataset holds 250,000 rows", {
      code: "TOO_MANY_ROWS",
    });
    fireEvent.click(screen.getByRole("button", { name: "Run the tool" }));
    await flush();
    await flush();

    expect(screen.queryByText(/this dataset holds 250,000 rows/)).not.toBeNull();
  });

  it("draws the result's plots once and exports the selected plot", async () => {
    await runDescriptives();
    expect(screen.getAllByTestId("plot")).toHaveLength(1);
    const tabs = screen.getAllByRole("tab");
    expect(tabs.map((tab) => tab.textContent)).toEqual(["Values against row", "Second plot"]);

    fireEvent.click(tabs[1] as HTMLElement);
    await flush();
    expect(screen.getByTestId("plot").getAttribute("data-aria-label")).toBe("Second plot");

    fireEvent.click(screen.getByRole("button", { name: "Export PDF" }));
    await flush();
    await flush();

    expect(plotMocks.exportStatsPdf).toHaveBeenCalledTimes(1);
    const call = plotMocks.exportStatsPdf.mock.calls[0] as unknown as [
      unknown,
      { plotImages: Array<{ title: string; note: string | null; image: string }> },
    ];
    expect(call[1].plotImages).toEqual([
      { title: "Second plot", note: null, image: "data:image/png;base64,AAAA" },
    ]);
    const root = plotMocks.exportPlotPngDataUrl.mock.calls.at(-1)?.[0] as HTMLElement | null;
    expect(root?.getAttribute("data-aria-label")).toBe("Second plot");
  });
});

describe("WorkspacePage — load failures and deleting datasets", () => {
  it("retries the dataset list after a load failure", async () => {
    let fail = true;
    request.mockImplementation(
      (async (path: string, options?: RequestInit) => {
        if (String(path) === "/datasets" && fail) {
          fail = false;
          throw new Error("list failed");
        }
        return route(String(path), options);
      }) as unknown as typeof api.request,
    );
    renderPage();
    await flush();

    const sidebar = screen.getByRole("region", { name: "Datasets" });
    expect(within(sidebar).getByRole("alert").textContent).toContain("list failed");
    fireEvent.click(within(sidebar).getByRole("button", { name: "Retry" }));
    await flush();

    expect(screen.getByTitle("growth.csv")).toBeTruthy();
  });

  it("retries a failed detail load for the selected dataset", async () => {
    let fail = true;
    request.mockImplementation(
      (async (path: string, options?: RequestInit) => {
        if (String(path) === "/datasets/ds-1?points=20000" && fail) {
          fail = false;
          throw new Error("detail failed");
        }
        return route(String(path), options);
      }) as unknown as typeof api.request,
    );
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    expect(screen.getByRole("alert").textContent).toContain("detail failed");

    fireEvent.click(screen.getByRole("button", { name: "Retry" }));
    await flush();

    expect(screen.queryByRole("alert")).toBeNull();
    expect((screen.getByRole("button", { name: "Fit" }) as HTMLButtonElement).disabled).toBe(false);
  });

  it("selects a remaining dataset when the selected one is deleted", async () => {
    bigListed = true;
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(document.querySelector(".dataset--selected")?.textContent).toContain("growth.csv");

    const row = document.querySelector(".dataset--selected") as HTMLElement;
    fireEvent.click(within(row).getByRole("button", { name: "Delete growth.csv" }));
    fireEvent.click(within(row).getByRole("button", { name: "Delete" }));
    await flush();
    await flush();

    const sidebar = screen.getByRole("region", { name: "Datasets" });
    expect(within(sidebar).queryByTitle("growth.csv")).toBeNull();
    expect(document.querySelector(".dataset--selected")?.textContent).toContain("gen-1m.csv");
    expect(request).toHaveBeenCalledWith("/datasets/ds-2?points=20000");
  });

  it("clears to the empty workspace when the last dataset is deleted", async () => {
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    const row = document.querySelector(".dataset--selected") as HTMLElement;
    fireEvent.click(within(row).getByRole("button", { name: "Delete growth.csv" }));
    fireEvent.click(within(row).getByRole("button", { name: "Delete" }));
    await flush();
    await flush();

    expect(screen.queryByTitle("growth.csv")).toBeNull();
    expect(screen.getByRole("region", { name: "Get started" })).toBeTruthy();
  });
});

describe("WorkspacePage — the chart's sample request", () => {
  // Manual fit keeps the selection free of Auto-fit traffic; the request under test is
  // the chart detail fetch alone.
  it("asks for the whole dataset, capped, above the threshold with WebGL", async () => {
    bigListed = true;
    setWebglSupportedForTests(true);
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("gen-1m.csv"));
    await flush();
    await flush();

    expect(request).toHaveBeenCalledWith("/datasets/ds-2?points=1000000");
  });

  it("keeps today's request without WebGL, however large the dataset", async () => {
    bigListed = true;
    setWebglSupportedForTests(false);
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("gen-1m.csv"));
    await flush();
    await flush();

    expect(request).toHaveBeenCalledWith("/datasets/ds-2?points=20000");
  });

  it("keeps today's request below the threshold even with WebGL", async () => {
    setWebglSupportedForTests(true);
    renderPage("manual");
    await flush();
    await flush();

    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();

    expect(request).toHaveBeenCalledWith("/datasets/ds-1?points=20000");
  });

  it("uses an uploaded dataset's own row count — the list has not re-rendered yet", async () => {
    setWebglSupportedForTests(true);
    vi.spyOn(api, "uploadDataset").mockResolvedValue(DATASET_BIG);
    const { container } = renderPage("manual");
    await flush();
    await flush();

    fireEvent.change(container.querySelector("input[type=file]") as HTMLInputElement, {
      target: { files: [new File(["x,y\n"], "gen-1m.csv", { type: "text/csv" })] },
    });
    await flush();
    await flush();

    expect(request).toHaveBeenCalledWith("/datasets/ds-2?points=1000000");
  });
});

describe("WorkspacePage — the empty workspace (design item 7)", () => {
  /** An account with no datasets: the whole-workspace empty state. */
  function renderEmpty(): ReturnType<typeof renderPage> {
    noDatasets = true;
    return renderPage();
  }

  it("shows the three next steps instead of the everyday workspace", async () => {
    renderEmpty();
    await flush();

    const region = screen.getByRole("region", { name: "Get started" });
    expect(within(region).getByRole("button", { name: /^Upload a file/ })).toBeTruthy();
    expect(within(region).getByRole("button", { name: /^Paste data/ })).toBeTruthy();
    expect(within(region).getByRole("link", { name: /^Read the quick start/ })).toBeTruthy();

    // The everyday workspace — the side panel, the chart area's own empty paragraph —
    // stays out of sight until the account has a dataset.
    expect(screen.queryByText("Auto-fit options")).toBeNull();
    expect(screen.queryByText(/Upload a dataset and every model is tried/)).toBeNull();
  });

  it("links the quick start to the shipped help anchor", async () => {
    renderEmpty();
    await flush();

    const link = screen.getByRole("link", { name: /^Read the quick start/ });
    expect(link.getAttribute("href")).toBe("/help#getting-started");
  });

  it("does not flash the empty state while the list is loading", () => {
    renderEmpty();

    expect(screen.queryByRole("region", { name: "Get started" })).toBeNull();
    expect(screen.getByText("Loading datasets…")).toBeTruthy();
  });

  it("does not show the empty state once the account has a dataset", async () => {
    renderPage();
    await flush();

    expect(screen.queryByRole("region", { name: "Get started" })).toBeNull();
    expect(screen.getByTitle("growth.csv")).toBeTruthy();
  });

  it("does not show the empty state when the list fails to load", async () => {
    request.mockImplementation(
      (async (path: string) =>
        String(path) === "/datasets"
          ? Promise.reject(new Error("list failed"))
          : route(String(path))) as unknown as typeof api.request,
    );
    renderPage();
    await flush();

    // A failed list must not read as an empty account.
    expect(screen.queryByRole("region", { name: "Get started" })).toBeNull();
  });

  it("opens the sidebar's existing file picker from the empty state", async () => {
    renderEmpty();
    await flush();

    const picker = vi.spyOn(HTMLInputElement.prototype, "click");
    fireEvent.click(
      within(screen.getByRole("region", { name: "Get started" })).getByRole("button", {
        name: /^Upload a file/,
      }),
    );
    expect(picker).toHaveBeenCalledTimes(1);
    picker.mockRestore();
  });

  it("opens the sidebar's existing paste dialog from the empty state", async () => {
    renderEmpty();
    await flush();

    fireEvent.click(
      within(screen.getByRole("region", { name: "Get started" })).getByRole("button", {
        name: /^Paste data/,
      }),
    );
    expect(screen.getByRole("dialog")).toBeTruthy();
  });

  it("opens the file picker even when the datasets rail is collapsed", async () => {
    localStorage.setItem("curvestudio:datasetsCollapsed", "1");
    try {
      renderEmpty();
      await flush();

      const picker = vi.spyOn(HTMLInputElement.prototype, "click");
      fireEvent.click(screen.getByRole("button", { name: /^Upload a file/ }));
      expect(picker).toHaveBeenCalledTimes(1);
      picker.mockRestore();
    } finally {
      localStorage.removeItem("curvestudio:datasetsCollapsed");
    }
  });
});

describe("WorkspacePage — the workspace's fetch cache", () => {
  /** How many requests a path has seen so far. */
  function callsTo(path: string): number {
    return request.mock.calls.filter(([p]) => String(p) === path).length;
  }

  it("serves a remount from the cache with no new detail or fits requests", async () => {
    const first = renderPage("manual");
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(callsTo("/datasets/ds-1?points=20000")).toBe(1);
    expect(callsTo("/datasets/ds-1/fits")).toBe(1);

    first.unmount();
    const second = renderPage("manual");
    // The cached list renders at once: no loading flash, before any request could land.
    expect(screen.queryByText("Loading datasets…")).toBeNull();
    expect(screen.getByTitle("growth.csv")).toBeTruthy();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(callsTo("/datasets/ds-1?points=20000")).toBe(1);
    expect(callsTo("/datasets/ds-1/fits")).toBe(1);
    expect(screen.queryByText("Loading dataset…")).toBeNull();
    second.unmount();
  });

  it("renders the cached list at once and revalidates it in the background once stale", async () => {
    const first = renderPage("manual");
    await flush();
    await flush();
    first.unmount();

    vi.advanceTimersByTime(METADATA_TTL_MS + 1);
    const second = renderPage("manual");
    // The stale cached list renders immediately; the revalidation runs behind it.
    expect(screen.getByTitle("growth.csv")).toBeTruthy();
    expect(screen.queryByText("Loading datasets…")).toBeNull();
    await flush();
    await flush();
    expect(callsTo("/datasets")).toBe(2);
    expect(screen.getByTitle("growth.csv")).toBeTruthy();
    second.unmount();
  });

  it("revalidates a dataset's fits list on the mount after a job completes", async () => {
    const succeeded: JobOut = {
      ...FAILED_JOB,
      status: "succeeded",
      result_ref: "fit-1",
      error_code: null,
      error_message: null,
    };
    request.mockImplementation((async (path: string, options?: RequestInit) =>
      String(path) === "/jobs/job-1"
        ? succeeded
        : route(String(path), options)) as unknown as typeof api.request);

    const first = renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(callsTo("/datasets/ds-1/fits")).toBe(1);

    // Open a row: the job is polled and succeeds, storing a fit.
    fireEvent.click(screen.getByRole("button", { name: "Row actions for Exponential decay" }));
    fireEvent.click(screen.getByRole("menuitem", { name: "Open full results" }));
    await flush();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    await flush();
    await flush();
    // The completion refreshed the live list straight into the panel; the cache for
    // this dataset holds nothing now.
    expect(callsTo("/datasets/ds-1/fits")).toBe(2);

    first.unmount();
    const second = renderPage();
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    // The invalidation survived the remount: the fits list is fetched again.
    expect(callsTo("/datasets/ds-1/fits")).toBe(3);
    second.unmount();
  });

  it("revalidates the datasets list on the mount after an import", async () => {
    const upload = vi.spyOn(api, "uploadDataset").mockResolvedValue(DATASET_BIG);
    const first = renderPage("manual");
    await flush();
    await flush();
    expect(callsTo("/datasets")).toBe(1);

    fireEvent.change(first.container.querySelector("input[type=file]") as HTMLInputElement, {
      target: { files: [new File(["x,y\n"], "gen-1m.csv", { type: "text/csv" })] },
    });
    await flush();
    await flush();
    // The upload selected the new dataset, whose detail is cached now too.
    expect(callsTo("/datasets/ds-2?points=20000")).toBe(1);

    first.unmount();
    const second = renderPage("manual");
    await flush();
    await flush();
    // The import invalidated the cached list: the remount fetches it again.
    expect(callsTo("/datasets")).toBe(2);
    second.unmount();
    upload.mockRestore();
  });

  it("clears the workspace cache when the session dies", async () => {
    const page = renderPage("manual");
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(getDatasets()).not.toBeNull();
    expect(getModels()).not.toBeNull();
    expect(getDetail("ds-1", 20000)).not.toBeNull();
    expect(getFits("ds-1")).not.toBeNull();

    // The AuthProvider wired the client's failure hook; a dead session must leave the
    // store holding nothing (a signed-in account's data must not leak across sessions).
    act(() => {
      api.onAuthFailure?.();
    });
    expect(getDatasets()).toBeNull();
    expect(getModels()).toBeNull();
    expect(getDetail("ds-1", 20000)).toBeNull();
    expect(getFits("ds-1")).toBeNull();
    page.unmount();
  });
});

describe("WorkspacePage — resuming an in-flight job", () => {
  function callsTo(path: string): number {
    return request.mock.calls.filter(([p]) => String(p) === path).length;
  }

  it("resumes a manual-fit job after the workspace remounts and refreshes the cached fits", async () => {
    const running: JobOut = {
      ...FAILED_JOB,
      kind: "fit",
      status: "running",
      result_ref: null,
    };
    const succeeded: JobOut = {
      ...FAILED_JOB,
      kind: "fit",
      status: "succeeded",
      result_ref: "fit-1",
      error_code: null,
      error_message: null,
    };
    let jobResult: JobOut = running;
    request.mockImplementation((async (path: string, options?: RequestInit) => {
      if (String(path) === "/datasets/ds-1/fits" && options?.method === "POST") {
        return { job_id: "job-1" };
      }
      if (String(path) === "/jobs/job-1") return jobResult;
      return route(String(path), options);
    }) as unknown as typeof api.request);

    const first = renderPage("manual");
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    expect(callsTo("/datasets/ds-1/fits")).toBe(1);

    fireEvent.change(screen.getByLabelText("Model"), { target: { value: "__polynomial__" } });
    fireEvent.click(screen.getByRole("button", { name: "Fit" }));
    await flush();
    expect(request).toHaveBeenCalledWith("/datasets/ds-1/fits", {
      method: "POST",
      body: expect.any(String),
    });
    first.unmount(); // the job keeps running server-side; the poller stops

    jobResult = succeeded;
    const second = renderPage("manual");
    await flush();
    await flush();
    fireEvent.click(screen.getByTitle("growth.csv"));
    await flush();
    await flush();
    await act(async () => {
      await vi.advanceTimersByTimeAsync(300);
    });
    await flush();
    await flush();

    // The remount reattached to the same job instead of losing it, loaded its fit and
    // invalidated the cached fits list so the next mount fetches fresh history.
    expect(callsTo("/jobs/job-1")).toBeGreaterThan(0);
    expect(callsTo("/fits/fit-1")).toBeGreaterThan(0);
    const fitsGets = request.mock.calls.filter(
      ([path, options]) =>
        String(path) === "/datasets/ds-1/fits" && options?.method !== "POST",
    ).length;
    expect(fitsGets).toBe(2);
    expect(getFits("ds-1")).toBeNull();
    expect(window.sessionStorage.length).toBe(0);
    second.unmount();
  });
});
