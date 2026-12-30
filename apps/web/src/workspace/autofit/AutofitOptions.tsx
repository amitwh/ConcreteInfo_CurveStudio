/**
 * Auto-fit's options, always visible in the side rail: which model families take part,
 * the parameter cap, the multistart and cross-validation counts, and the seed.
 * Everything stays at its default until the user changes something; "Run again" applies
 * the changes. Custom equations remain manual-only.
 */

import { useMemo, type ReactElement } from "react";
import type { ModelInfo } from "../../api/client";
import {
  autofitOptionErrors,
  DEFAULT_AUTOFIT_OPTIONS,
  type AutoFitOptions,
} from "./useAutofit";

/** A numeric field may be empty while the user edits it; NaN renders as blank. */
function numberInputValue(value: number): number | string {
  return Number.isFinite(value) ? value : "";
}

function parseNumberInput(raw: string): number {
  return raw.trim() === "" ? Number.NaN : Number(raw);
}

export interface AutofitOptionsProps {
  models: ModelInfo[];
  options: AutoFitOptions;
  onChange: (options: AutoFitOptions) => void;
  disabled?: boolean;
}

export function AutofitOptions({
  models,
  options,
  onChange,
  disabled = false,
}: AutofitOptionsProps): ReactElement {
  const categories = useMemo(
    () => [...new Set(models.map((model) => model.category))].sort((a, b) => a.localeCompare(b)),
    [models],
  );
  const errors = useMemo(() => autofitOptionErrors(options), [options]);

  const toggleFamily = (category: string, checked: boolean): void => {
    const families = new Set(options.families);
    if (checked) families.add(category);
    else families.delete(category);
    onChange({ ...options, families: [...families] });
  };

  return (
    <div className="autofit-options">
      <p className="hint">Changes apply on the next “Run again”.</p>

      {categories.length > 0 && (
        <fieldset className="fieldset" disabled={disabled}>
          <legend>Model families</legend>
          <p className="hint">None checked means every family.</p>
          <div className="autofit-options__families">
            {categories.map((category) => (
              <label key={category} className="check">
                <input
                  type="checkbox"
                  checked={options.families.includes(category)}
                  onChange={(e) => toggleFamily(category, e.target.checked)}
                />
                <span title={category}>{category.replaceAll("_", " ")}</span>
              </label>
            ))}
          </div>
        </fieldset>
      )}

      <label className="check autofit-options__exhaustive">
        <input
          type="checkbox"
          checked={options.exhaustive}
          disabled={disabled}
          onChange={(e) => onChange({ ...options, exhaustive: e.target.checked })}
        />
        <span>
          Exhaustive generated families
          <span className="hint">Slower; raises the parameter cap.</span>
        </span>
      </label>

      <div className="autofit-options__grid">
        <label className="field">
          <span>Max parameters</span>
          <input
            type="number"
            min={1}
            max={10}
            placeholder="auto"
            value={options.maxParameters}
            disabled={disabled}
            aria-label="Max parameters"
            onChange={(e) => onChange({ ...options, maxParameters: e.target.value })}
          />
        </label>
        <label className="field">
          <span>Multistarts</span>
          <input
            type="number"
            min={1}
            max={8}
            value={numberInputValue(options.nStarts)}
            disabled={disabled}
            aria-label="Multistarts per model"
            onChange={(e) => onChange({ ...options, nStarts: parseNumberInput(e.target.value) })}
          />
        </label>
        <label className="field">
          <span>CV folds</span>
          <input
            type="number"
            min={2}
            max={10}
            value={numberInputValue(options.cvFolds)}
            disabled={disabled}
            aria-label="Cross-validation folds"
            onChange={(e) => onChange({ ...options, cvFolds: parseNumberInput(e.target.value) })}
          />
        </label>
        <label className="field">
          <span>Seed</span>
          <input
            type="number"
            min={0}
            placeholder={String(DEFAULT_AUTOFIT_OPTIONS.seed)}
            value={options.seed}
            disabled={disabled}
            aria-label="Seed"
            onChange={(e) => onChange({ ...options, seed: e.target.value })}
          />
        </label>
      </div>
      {errors.length > 0 && (
        <ul className="alert alert--error autofit-options__errors" role="alert">
          {errors.map((error) => (
            <li key={error}>{error}</li>
          ))}
        </ul>
      )}
      <p className="hint">The same seed fits the same numbers, so the ranking is reproducible.</p>
    </div>
  );
}
