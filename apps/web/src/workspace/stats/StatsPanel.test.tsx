import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { DatasetDetailOut } from "../../api/client";
import { StatsPanel, type StatsPanelProps } from "./StatsPanel";
import type { StatsTools } from "./useStatsTools";

const DATASET: DatasetDetailOut = {
  id: "ds-1",
  name: "growth.csv",
  n_rows: 3,
  columns: ["age", "bmi", "sex"],
  x_column: "age",
  y_column: "bmi",
  weight_column: null,
  issues: [],
  created_at: "2026-11-17T05:00:00Z",
  points: null,
  table_stored: true,
  table_columns: [
    { name: "age", kind: "number", n_missing: 0 },
    { name: "bmi", kind: "number", n_missing: 0 },
    { name: "sex", kind: "text", n_missing: 1 },
  ],
};

const OLD_DATASET: DatasetDetailOut = {
  ...DATASET,
  table_stored: false,
  table_columns: [
    { name: "age", kind: "number", n_missing: 0 },
    { name: "bmi", kind: "number", n_missing: 0 },
  ],
};

const CATALOGUE: StatsTools = {
  families: [
    ["summarise", "Summarise"],
    ["showcase", "Showcase"],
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
          question: "Which column holds the values to analyse?",
          option_schema: null,
        },
        {
          name: "groups",
          label: "Groups",
          kind: "group",
          required: false,
          description: "A grouping column; each level is summarised as its own group.",
          question: "Which column splits the rows into groups?",
          option_schema: null,
        },
        {
          name: "level",
          label: "Level",
          kind: "option",
          required: false,
          description: "The confidence level around each mean.",
          option_schema: { type: "number", default: 0.95 },
        },
      ],
    },
    {
      name: "showcase",
      family: "showcase",
      title: "Every option kind",
      summary: "A test double that carries every option kind a form can show.",
      needs_data: true,
      max_rows: null,
      fields: [
        {
          name: "values",
          label: "Values",
          kind: "column",
          required: true,
          description: null,
          option_schema: null,
        },
        {
          name: "columns",
          label: "Columns",
          kind: "columns",
          required: true,
          description: "The numeric columns to compare.",
          option_schema: null,
        },
        {
          name: "method",
          label: "Method",
          kind: "option",
          required: false,
          description: "The coefficient.",
          option_schema: { type: "string", enum: ["pearson", "spearman"], default: "pearson" },
        },
        {
          name: "level",
          label: "Level",
          kind: "option",
          required: false,
          description: "The confidence level.",
          option_schema: { type: "number", default: 0.95 },
        },
        {
          name: "seed",
          label: "Seed",
          kind: "option",
          required: false,
          description: "The random seed.",
          option_schema: { type: "integer", default: 7 },
        },
        {
          name: "exact",
          label: "Exact",
          kind: "option",
          required: false,
          description: "Use the exact test.",
          option_schema: { type: "boolean", default: false },
        },
        {
          name: "control",
          label: "Control",
          kind: "option",
          required: false,
          description: "A control group's name.",
          option_schema: {
            anyOf: [{ type: "string" }, { type: "null" }],
            default: null,
          },
        },
      ],
    },
    {
      name: "arrays",
      family: "showcase",
      title: "Array options",
      summary: "A test double that carries array and nullable options.",
      needs_data: false,
      max_rows: null,
      fields: [
        {
          name: "names",
          label: "Names",
          kind: "option",
          required: false,
          description: "What the columns are called.",
          option_schema: {
            anyOf: [{ type: "array", items: { type: "string" } }, { type: "null" }],
            default: null,
          },
        },
        {
          name: "rope",
          label: "Null region",
          kind: "option",
          required: false,
          description: "Low then high.",
          option_schema: {
            type: "array",
            minItems: 2,
            maxItems: 2,
            prefixItems: [{ type: "number" }, { type: "number" }],
            default: [-0.1, 0.1],
          },
        },
        {
          name: "rows",
          label: "Predict at",
          kind: "option",
          required: false,
          description: "One row per line.",
          option_schema: {
            anyOf: [
              { type: "array", items: { type: "array", items: { type: "number" } } },
              { type: "null" },
            ],
            default: null,
          },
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
      fields: [
        {
          name: "design",
          label: "Design",
          kind: "option",
          required: true,
          description: "The design to compute for.",
          option_schema: { type: "string", enum: ["one_sample", "independent"] },
        },
        {
          name: "alpha",
          label: "Alpha",
          kind: "option",
          required: false,
          description: "The significance level.",
          option_schema: { type: "number", default: 0.05 },
        },
      ],
    },
  ],
};

function renderPanel(overrides: Partial<StatsPanelProps> = {}): StatsPanelProps {
  const props: StatsPanelProps = {
    dataset: DATASET,
    tools: CATALOGUE,
    onRun: vi.fn(),
    busy: false,
    error: null,
    ...overrides,
  };
  render(<StatsPanel {...props} />);
  return props;
}

function choose(name: string): void {
  fireEvent.change(screen.getByLabelText("Tool"), { target: { value: name } });
}

function runButton(): HTMLButtonElement {
  return screen.getByRole("button", { name: "Run the tool" }) as HTMLButtonElement;
}

describe("StatsPanel — the tool picker", () => {
  it("groups every tool under its family", () => {
    renderPanel();
    const summarise = screen.getByRole("group", { name: "Summarise" });
    expect(within(summarise).getByRole("option", { name: "Descriptive statistics" })).toBeTruthy();
    const power = screen.getByRole("group", { name: "Sample size and power" });
    expect(within(power).getByRole("option", { name: "Sample size and power" })).toBeTruthy();
  });

  it("shows a picker per field with its label and description once a tool is chosen", () => {
    renderPanel();
    choose("descriptives");
    expect(screen.getByLabelText("Values")).toBeTruthy();
    expect(screen.getByLabelText("Groups")).toBeTruthy();
    expect(screen.getByLabelText("Level")).toBeTruthy();
    expect(screen.getByText("The numeric column to summarise.")).toBeTruthy();
    expect(screen.getByText("The confidence level around each mean.")).toBeTruthy();
  });

  it("offers number columns to a column field and every column to a group field", () => {
    renderPanel();
    choose("descriptives");
    const values = screen.getByLabelText("Values") as HTMLSelectElement;
    const valueNames = Array.from(values.options).map((option) => option.value);
    expect(valueNames).toEqual(["age", "bmi"]);
    expect(valueNames).not.toContain("sex");
    const groups = screen.getByLabelText("Groups") as HTMLSelectElement;
    const groupNames = Array.from(groups.options).map((option) => option.value);
    expect(groupNames).toContain("sex");
  });

  it("labels each column option with its kind and its missing count", () => {
    renderPanel();
    choose("descriptives");
    const values = screen.getByLabelText("Values") as HTMLSelectElement;
    expect(Array.from(values.options).map((option) => option.textContent)).toEqual([
      "age — numeric",
      "bmi — numeric",
    ]);
    const groups = screen.getByLabelText("Groups") as HTMLSelectElement;
    expect(Array.from(groups.options).map((option) => option.textContent)).toEqual([
      "Not grouped",
      "age — numeric",
      "bmi — numeric",
      "sex — text, 1 missing",
    ]);
  });

  it("shows the field's question as the visible label and keeps the short label for a screen reader", () => {
    renderPanel();
    choose("descriptives");
    expect(screen.getByText("Which column holds the values to analyse?")).toBeTruthy();
    expect(screen.getByText("Which column splits the rows into groups?")).toBeTruthy();
    expect(screen.getByLabelText("Values").getAttribute("aria-label")).toBe("Values");
    expect(screen.getByLabelText("Groups").getAttribute("aria-label")).toBe("Groups");
  });

  it("says once that a numeric picker leaves the text columns out", () => {
    renderPanel();
    choose("descriptives");
    expect(screen.getByText("Only numeric columns can be used here.")).toBeTruthy();
  });

  it("shows no numeric-only hint when the dataset has no text column", () => {
    renderPanel({ dataset: OLD_DATASET });
    choose("descriptives");
    expect(screen.queryByText("Only numeric columns can be used here.")).toBeNull();
  });

  it("renders an option of each kind with its default", () => {
    renderPanel();
    choose("showcase");
    expect((screen.getByLabelText("Method") as HTMLSelectElement).value).toBe("pearson");
    expect((screen.getByLabelText("Level") as HTMLInputElement).value).toBe("0.95");
    expect((screen.getByLabelText("Seed") as HTMLInputElement).value).toBe("7");
    expect((screen.getByLabelText("Exact") as HTMLInputElement).checked).toBe(false);
    expect((screen.getByLabelText("Control") as HTMLInputElement).value).toBe("");
    const columns = screen.getByLabelText("Columns") as HTMLSelectElement;
    expect(columns.multiple).toBe(true);
  });
});

describe("StatsPanel — the family filter", () => {
  it("offers All and every family as toggles, the current choice pressed", () => {
    renderPanel();
    const all = screen.getByRole("button", { name: "All" });
    expect(all.getAttribute("aria-pressed")).toBe("true");
    for (const title of ["Summarise", "Showcase", "Sample size and power"]) {
      expect(screen.getByRole("button", { name: title }).getAttribute("aria-pressed")).toBe(
        "false",
      );
    }
    fireEvent.click(screen.getByRole("button", { name: "Summarise" }));
    expect(all.getAttribute("aria-pressed")).toBe("false");
    expect(
      screen.getByRole("button", { name: "Summarise" }).getAttribute("aria-pressed"),
    ).toBe("true");
  });

  it("narrows the tool picker to the chosen family", () => {
    renderPanel();
    fireEvent.click(screen.getByRole("button", { name: "Showcase" }));
    const tool = screen.getByLabelText("Tool") as HTMLSelectElement;
    expect(Array.from(tool.options).map((option) => option.textContent)).toEqual([
      "Choose a tool",
      "Every option kind",
      "Array options",
    ]);
  });

  it("keeps the chosen tool while it stays visible and clears it when it does not", () => {
    renderPanel();
    choose("descriptives");
    fireEvent.click(screen.getByRole("button", { name: "Summarise" }));
    expect(screen.getByLabelText("Values")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Showcase" }));
    expect(screen.queryByLabelText("Values")).toBeNull();
    expect(screen.getByText("Choose a tool first.")).toBeTruthy();
  });
});

describe("StatsPanel — what the run will use", () => {
  it("says nothing before a tool is chosen", () => {
    renderPanel();
    expect(screen.queryByText(/^Using /)).toBeNull();
  });

  it("names the columns set so far and updates as the form fills", () => {
    renderPanel();
    choose("descriptives");
    expect(screen.getByText("Using age.")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Values"), { target: { value: "bmi" } });
    expect(screen.getByText("Using bmi.")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Groups"), { target: { value: "sex" } });
    expect(screen.getByText("Using bmi and sex.")).toBeTruthy();
    fireEvent.change(screen.getByLabelText("Groups"), { target: { value: "" } });
    expect(screen.getByText("Using bmi.")).toBeTruthy();
  });

  it("says nothing for a tool without column fields", () => {
    renderPanel({ dataset: null });
    choose("power");
    expect(screen.queryByText(/^Using /)).toBeNull();
  });

  it("says nothing when a column tool has no dataset", () => {
    renderPanel({ dataset: null });
    choose("descriptives");
    expect(screen.queryByText(/^Using /)).toBeNull();
  });
});

describe("StatsPanel — Run's refusals", () => {
  it("refuses while a required field is empty", () => {
    renderPanel({ dataset: null });
    choose("power");
    expect(runButton().disabled).toBe(true);
    expect(screen.getByText("Fill in Design.")).toBeTruthy();
  });

  it("refuses a tool that needs data without a dataset", () => {
    renderPanel({ dataset: null });
    choose("descriptives");
    expect(runButton().disabled).toBe(true);
    expect(screen.getByText("Choose a dataset first.")).toBeTruthy();
  });

  it("refuses while a run is in flight", () => {
    renderPanel({ busy: true });
    choose("descriptives");
    expect(runButton().disabled).toBe(true);
    expect(screen.getByText("A run is in progress.")).toBeTruthy();
  });

  it("refuses before a tool is chosen", () => {
    renderPanel();
    expect(runButton().disabled).toBe(true);
    expect(screen.getByText("Choose a tool first.")).toBeTruthy();
  });
});

describe("StatsPanel — running", () => {
  it("sends exactly the filled choices", () => {
    const props = renderPanel();
    choose("descriptives");
    fireEvent.change(screen.getByLabelText("Values"), { target: { value: "age" } });
    fireEvent.change(screen.getByLabelText("Groups"), { target: { value: "sex" } });
    fireEvent.change(screen.getByLabelText("Level"), { target: { value: "0.99" } });
    expect(runButton().disabled).toBe(false);
    fireEvent.click(runButton());
    expect(props.onRun).toHaveBeenCalledWith("descriptives", {
      values: "age",
      groups: "sex",
      level: 0.99,
    });
  });

  it("runs a tool that needs no data with no dataset", () => {
    const props = renderPanel({ dataset: null });
    choose("power");
    fireEvent.change(screen.getByLabelText("Design"), { target: { value: "independent" } });
    expect(runButton().disabled).toBe(false);
    fireEvent.click(runButton());
    expect(props.onRun).toHaveBeenCalledWith(
      "power",
      expect.objectContaining({ design: "independent", alpha: 0.05 }),
    );
  });

  it("shows the sentence and only the fit's columns for a dataset from before", () => {
    renderPanel({ dataset: OLD_DATASET });
    choose("descriptives");
    expect(screen.getByText(/uploaded before its whole table was kept/)).toBeTruthy();
    const values = screen.getByLabelText("Values") as HTMLSelectElement;
    expect(Array.from(values.options).map((option) => option.value)).toEqual(["age", "bmi"]);
  });
});

describe("StatsPanel — array options", () => {
  it("starts an array option at its schema default, as text", () => {
    renderPanel();
    choose("arrays");
    const rope = screen.getByLabelText("Null region") as HTMLInputElement;
    expect(rope.value).toBe("-0.1, 0.1");
    expect((screen.getByLabelText("Names") as HTMLInputElement).value).toBe("");
  });

  it("sends list, tuple and row arrays as arrays, never as text", () => {
    const props = renderPanel({ dataset: null });
    choose("arrays");
    fireEvent.change(screen.getByLabelText("Names"), { target: { value: "first, second" } });
    fireEvent.change(screen.getByLabelText("Null region"), {
      target: { value: "-0.5, 0.5" },
    });
    fireEvent.change(screen.getByLabelText("Predict at"), {
      target: { value: "1, 2\n3.5, 4.5" },
    });
    fireEvent.click(runButton());
    expect(props.onRun).toHaveBeenCalledWith("arrays", {
      names: ["first", "second"],
      rope: [-0.5, 0.5],
      rows: [
        [1, 2],
        [3.5, 4.5],
      ],
    });
  });

  it("refuses a non-numeric array with a reason that says how to write it", () => {
    const props = renderPanel({ dataset: null });
    choose("arrays");
    fireEvent.change(screen.getByLabelText("Null region"), { target: { value: "low, high" } });
    expect(runButton().disabled).toBe(true);
    expect(screen.getByText("Use numbers separated by commas in Null region.")).toBeTruthy();
    expect(props.onRun).not.toHaveBeenCalled();
  });
});

describe("StatsPanel — the tool explains itself", () => {
  it("says what the chosen tool answers, under its family", () => {
    renderPanel();
    choose("descriptives");
    expect(screen.getByText("Summarise · Descriptive statistics")).toBeTruthy();
    expect(
      screen.getByText("Summarises one numeric column: centre, spread and shape."),
    ).toBeTruthy();
  });

  it("groups the fields under Data and Options", () => {
    renderPanel();
    choose("showcase");
    expect(screen.getByText("Data")).toBeTruthy();
    expect(screen.getByText("Options")).toBeTruthy();
  });

  it("shows only the Options heading for a tool that takes no data", () => {
    renderPanel();
    choose("power");
    expect(screen.queryByText("Data")).toBeNull();
    expect(screen.getByText("Options")).toBeTruthy();
  });
});
