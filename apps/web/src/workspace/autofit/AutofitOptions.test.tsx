/**
 * The Auto-fit options in the side rail: a compact form, always visible, that changes
 * the next run's configuration. The fields are grouped (families, exhaustive, a
 * two-column grid of numbers), so the rail reads as one panel rather than a long stack.
 */

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { useState, type ReactElement } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import type { ModelInfo } from "../../api/client";
import { DEFAULT_AUTOFIT_OPTIONS } from "./useAutofit";
import { AutofitOptions } from "./AutofitOptions";

/** The app stylesheet, read from disk (a `?raw` import comes back empty in vitest,
 *  and Vite rewrites `new URL(..., import.meta.url)` as an asset reference). */
const STYLES_CSS = readFileSync(
  path.resolve(fileURLToPath(import.meta.url), "..", "..", "..", "styles.css"),
  "utf8",
);

const MODELS: ModelInfo[] = [
  {
    id: "exp_decay",
    name: "Exponential decay",
    category: "Exponential",
    equation: "y = a * exp(-b * x)",
    latex: "",
    parameters: [],
    variables: ["x"],
    references: [],
    assumptions: "",
    is_family: false,
  },
  {
    id: "poly",
    name: "Polynomial",
    category: "polynomial",
    equation: "y = b0 + b1*x",
    latex: "",
    parameters: [],
    variables: ["x"],
    references: [],
    assumptions: "",
    is_family: true,
  },
];

function renderOptions(onChange = vi.fn()): ReturnType<typeof vi.fn> {
  render(<AutofitOptions models={MODELS} options={DEFAULT_AUTOFIT_OPTIONS} onChange={onChange} />);
  return onChange;
}

describe("AutofitOptions", () => {
  it("shows every option directly, without a disclosure to open", () => {
    renderOptions();
    expect(document.querySelector("details")).toBeNull();
    expect(screen.getByText("Model families")).toBeTruthy();
    expect(screen.getByText("Exponential")).toBeTruthy();
    expect(screen.getByText("polynomial")).toBeTruthy();
    expect(screen.getByLabelText(/Max parameters/)).toBeTruthy();
    expect(screen.getByLabelText(/Multistarts/)).toBeTruthy();
    expect(screen.getByLabelText(/CV folds/)).toBeTruthy();
    expect(screen.getByLabelText("Seed")).toBeTruthy();
  });

  it("sends a family into and out of the run's family list", () => {
    const onChange = renderOptions();
    const exponential = screen.getByRole("checkbox", { name: "Exponential" });
    fireEvent.click(exponential);
    expect(onChange).toHaveBeenLastCalledWith({
      ...DEFAULT_AUTOFIT_OPTIONS,
      families: ["Exponential"],
    });
  });

  it("sends each number option under its own key", () => {
    const onChange = renderOptions();
    fireEvent.change(screen.getByLabelText(/Max parameters/), { target: { value: "6" } });
    expect(onChange).toHaveBeenLastCalledWith({
      ...DEFAULT_AUTOFIT_OPTIONS,
      maxParameters: "6",
    });
    fireEvent.change(screen.getByLabelText(/Multistarts/), { target: { value: "5" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...DEFAULT_AUTOFIT_OPTIONS, nStarts: 5 });
    fireEvent.change(screen.getByLabelText(/CV folds/), { target: { value: "10" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...DEFAULT_AUTOFIT_OPTIONS, cvFolds: 10 });
    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: "42" } });
    expect(onChange).toHaveBeenLastCalledWith({ ...DEFAULT_AUTOFIT_OPTIONS, seed: "42" });
  });

  it("lays the numbers out two by two and caps the family list", () => {
    const ruleBody = (selector: string): string => {
      const start = STYLES_CSS.indexOf(`${selector} {`);
      if (start === -1) return "";
      const open = STYLES_CSS.indexOf("{", start);
      return STYLES_CSS.slice(open + 1, STYLES_CSS.indexOf("}", open));
    };
    expect(ruleBody(".autofit-options__grid")).toContain("grid-template-columns: 1fr 1fr");
    const families = ruleBody(".autofit-options__families");
    expect(families).toContain("max-height:");
    expect(families).toContain("overflow-y: auto");
    expect(ruleBody(".autofit-options")).toContain("display: flex");
  });

  it("shows a validation message for invalid option values", () => {
    render(
      <AutofitOptions
        models={MODELS}
        options={{
          ...DEFAULT_AUTOFIT_OPTIONS,
          maxParameters: "11",
          nStarts: 9,
          cvFolds: 1,
          seed: "-1",
        }}
        onChange={vi.fn()}
      />,
    );
    const alert = screen.getByRole("alert");
    expect(alert.textContent).toMatch(/max parameters/i);
    expect(alert.textContent).toMatch(/multistarts/i);
    expect(alert.textContent).toMatch(/cv folds/i);
    expect(alert.textContent).toMatch(/seed/i);
  });

  it("surfaces a field's error as the user types an invalid value and clears it when fixed", () => {
    function Harness(): ReactElement {
      const [options, setOptions] = useState(DEFAULT_AUTOFIT_OPTIONS);
      return <AutofitOptions models={MODELS} options={options} onChange={setOptions} />;
    }
    render(<Harness />);
    expect(screen.queryByRole("alert")).toBeNull();

    fireEvent.change(screen.getByLabelText(/Max parameters/), { target: { value: "11" } });
    expect(screen.getByRole("alert").textContent).toMatch(/max parameters/i);
    fireEvent.change(screen.getByLabelText(/Max parameters/), { target: { value: "6" } });
    expect(screen.queryByRole("alert")).toBeNull();

    fireEvent.change(screen.getByLabelText(/Multistarts/), { target: { value: "9" } });
    expect(screen.getByRole("alert").textContent).toMatch(/multistarts/i);
    fireEvent.change(screen.getByLabelText(/Multistarts/), { target: { value: "8" } });
    expect(screen.queryByRole("alert")).toBeNull();

    fireEvent.change(screen.getByLabelText(/CV folds/), { target: { value: "1" } });
    expect(screen.getByRole("alert").textContent).toMatch(/cv folds/i);
    fireEvent.change(screen.getByLabelText(/CV folds/), { target: { value: "2" } });
    expect(screen.queryByRole("alert")).toBeNull();

    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: "-1" } });
    expect(screen.getByRole("alert").textContent).toMatch(/seed/i);
    fireEvent.change(screen.getByLabelText("Seed"), { target: { value: "0" } });
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
