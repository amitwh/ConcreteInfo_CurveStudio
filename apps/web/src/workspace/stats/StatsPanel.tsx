/**
 * The Statistics mode's tool form: the catalogue grouped by family, and for the chosen tool
 * one control per request field — a numeric column, a group column, several columns, or an
 * option rendered from its schema. Run is refused with its reason while a required field is
 * empty, no dataset is selected for a tool that needs one, or a run is already in flight.
 */

import { useEffect, useId, useState, type ReactElement } from "react";
import {
  ApiError,
  type DatasetDetailOut,
  type RequestField,
  type ToolInfo,
} from "../../api/client";
import { errorText } from "../../components/States";
import type { StatsTools } from "./useStatsTools";

export interface StatsPanelProps {
  /** The dataset the run reads its columns from; null for a tool that needs none. */
  dataset: DatasetDetailOut | null;
  /** The catalogue; null until it has loaded (or when it failed — see `error`). */
  tools: StatsTools | null;
  onRun: (tool: string, choices: Record<string, unknown>) => void;
  /** True while a run is in flight: Run is disabled. */
  busy: boolean;
  /** A catalogue or run failure. */
  error: unknown;
}

/** The most columns a several-columns field lists (the tools take at most twenty). */
const MAX_LISTED_COLUMNS = 20;

/** A field's value in the form: column names, a list of them, an option's text or a flag. */
type FieldValue = string | boolean | string[];

type OptionKind = "array" | "boolean" | "integer" | "number" | "select" | "text";

function schemaBranches(schema: Record<string, unknown>): Record<string, unknown>[] {
  const anyOf = schema.anyOf;
  if (!Array.isArray(anyOf)) return [schema];
  return anyOf.filter(
    (branch): branch is Record<string, unknown> =>
      typeof branch === "object" && branch !== null && !Array.isArray(branch),
  );
}

/** How an option's array items read: a nested row of numbers, one number, or text. */
type ArrayItemKind = "number" | "rows" | "text";

function arrayBranch(schema: Record<string, unknown>): Record<string, unknown> | null {
  for (const branch of schemaBranches(schema)) {
    if (branch.type === "array") return branch;
  }
  return null;
}

function arrayItemKind(schema: Record<string, unknown>): ArrayItemKind {
  const branch = arrayBranch(schema);
  if (branch === null) return "text";
  const items = branch.items;
  let item: Record<string, unknown> | null = null;
  if (typeof items === "object" && items !== null && !Array.isArray(items)) {
    item = items as Record<string, unknown>;
  } else if (Array.isArray(branch.prefixItems) && branch.prefixItems.length > 0) {
    // A fixed-length tuple (a low and a high, say) declares its shape in prefixItems.
    const first = branch.prefixItems[0];
    if (typeof first === "object" && first !== null) item = first as Record<string, unknown>;
  }
  if (item === null) return "text";
  if (item.type === "array") return "rows";
  if (item.type === "number" || item.type === "integer") return "number";
  return "text";
}

/** How an option reads, from the JSON schema its field declares. */
function optionKind(schema: Record<string, unknown>): OptionKind {
  const branches = schemaBranches(schema);
  const types = new Set(
    branches
      .map((branch) => branch.type)
      .filter((type): type is string => typeof type === "string"),
  );
  const hasChoices = branches.some((branch) => Array.isArray(branch.enum));
  if (types.has("array")) return "array";
  if (types.has("boolean")) return "boolean";
  if (types.has("integer")) return "integer";
  if (types.has("number")) return "number";
  if (types.has("string")) return hasChoices ? "select" : "text";
  return "text";
}

/** The values a select option offers, as strings. */
function optionChoices(schema: Record<string, unknown>): string[] {
  for (const branch of schemaBranches(schema)) {
    if (Array.isArray(branch.enum)) return branch.enum.map((value) => String(value));
  }
  return [];
}

/** An array default as the form's text: one row per line, its items comma-separated. */
function arrayDefaultText(value: unknown): string {
  if (!Array.isArray(value)) return "";
  if (value.some((entry) => Array.isArray(entry))) {
    return value.map((row) => (Array.isArray(row) ? row.join(", ") : String(row))).join("\n");
  }
  return value.map((entry) => String(entry)).join(", ");
}

/** The value a field starts at: an option's schema default, or empty. */
function defaultValue(field: RequestField): FieldValue {
  if (field.kind === "columns") return [];
  if (field.kind === "column" || field.kind === "group") return "";
  const schema = field.option_schema ?? {};
  const kind = optionKind(schema);
  const fallback = schema.default;
  if (kind === "boolean") return fallback === true;
  if (kind === "array") return arrayDefaultText(fallback);
  if (kind === "number" || kind === "integer") {
    return typeof fallback === "number" ? String(fallback) : "";
  }
  return typeof fallback === "string" ? fallback : "";
}

/**
 * An array option's text as the value to send, or `null` when it does not parse.
 *
 * The list kinds take comma-separated items; a rows kind takes one row per line with its
 * items comma-separated (the shape predictions take). An empty text sends nothing, so the
 * tool's own default applies.
 */
function parseArrayOption(schema: Record<string, unknown>, text: string): unknown[] | null {
  const trimmed = text.trim();
  if (trimmed === "") return null;
  const itemKind = arrayItemKind(schema);
  if (itemKind === "rows") {
    const rows = trimmed
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter((line) => line !== "");
    const parsed = rows.map((line) => line.split(",").map((token) => Number(token.trim())));
    if (parsed.some((row) => row.some((value) => !Number.isFinite(value)))) return null;
    return parsed;
  }
  const tokens = trimmed
    .split(",")
    .map((token) => token.trim())
    .filter((token) => token !== "");
  if (itemKind === "number") {
    const numbers = tokens.map((token) => Number(token));
    if (numbers.some((value) => !Number.isFinite(value))) return null;
    return numbers;
  }
  return tokens;
}

function defaultsFor(tool: ToolInfo): Record<string, FieldValue> {
  const values: Record<string, FieldValue> = {};
  for (const field of tool.fields) values[field.name] = defaultValue(field);
  return values;
}

/** One choice of a column picker: the name the request sends and the text a person reads. */
interface ColumnOption {
  name: string;
  label: string;
}

type DatasetColumn = DatasetDetailOut["table_columns"][number];

/** A column as its option reads: its kind, and how many cells are missing where any are. */
function columnOption(column: DatasetColumn): ColumnOption {
  const kind = column.kind === "number" ? "numeric" : "text";
  const missing = column.n_missing > 0 ? `, ${column.n_missing} missing` : "";
  return { name: column.name, label: `${column.name} — ${kind}${missing}` };
}

/** The columns a field may name, from the dataset's stored table. */
function optionsFor(field: RequestField, dataset: DatasetDetailOut | null): ColumnOption[] {
  if (dataset === null) return [];
  if (field.kind === "group") return dataset.table_columns.map(columnOption);
  if (field.kind !== "column" && field.kind !== "columns") return [];
  const numeric = dataset.table_columns.filter((column) => column.kind === "number");
  const listed = field.kind === "columns" ? numeric.slice(0, MAX_LISTED_COLUMNS) : numeric;
  return listed.map(columnOption);
}

/** Whether a field's picker may name numeric columns only. */
function numericOnly(field: RequestField): boolean {
  return field.kind === "column" || field.kind === "columns";
}

/** Whether the dataset has a text column a numeric-only picker leaves out. */
function hasTextColumns(dataset: DatasetDetailOut | null): boolean {
  return dataset !== null && dataset.table_columns.some((column) => column.kind === "text");
}

/** A required column control starts on its first choice, so what it shows is what it sends. */
function shownValue(field: RequestField, raw: FieldValue, options: ColumnOption[]): FieldValue {
  if (
    (field.kind === "column" || field.kind === "group") &&
    raw === "" &&
    field.required &&
    options.length > 0
  ) {
    return options[0]?.name ?? "";
  }
  return raw;
}

/** Names in a sentence: "y", "y and sex", "x, y and sex". */
function sentenceList(names: string[]): string {
  if (names.length < 2) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The columns the form would send, for the "Using …" line under the summary. It reads the
 *  displayed value, so a required field's first choice counts before the person touches it. */
function usedColumns(
  tool: ToolInfo,
  values: Record<string, FieldValue>,
  dataset: DatasetDetailOut | null,
): string[] {
  const used: string[] = [];
  for (const field of tool.fields) {
    if (field.kind === "option") continue;
    const value = valueOf(field, values, dataset);
    const names = Array.isArray(value) ? value : value === "" ? [] : [String(value)];
    for (const name of names) {
      if (!used.includes(name)) used.push(name);
    }
  }
  return used;
}

function valueOf(
  field: RequestField,
  values: Record<string, FieldValue>,
  dataset: DatasetDetailOut | null,
): FieldValue {
  const raw = values[field.name] ?? defaultValue(field);
  return shownValue(field, raw, optionsFor(field, dataset));
}

/** How an array option's text is written, in words, for the refusal and the hint. */
function arrayHint(schema: Record<string, unknown>): string {
  const itemKind = arrayItemKind(schema);
  if (itemKind === "rows") return "one row per line, its numbers separated by commas";
  if (itemKind === "number") return "numbers separated by commas";
  return "items separated by commas";
}

/** Why Run is refused, or null when it may run. */
function blockReason(
  tool: ToolInfo,
  values: Record<string, FieldValue>,
  dataset: DatasetDetailOut | null,
): string | null {
  if (tool.needs_data && dataset === null) return "Choose a dataset first.";
  for (const field of tool.fields) {
    if (field.kind !== "option") continue;
    const schema = field.option_schema ?? {};
    const text = String(valueOf(field, values, dataset));
    if (optionKind(schema) !== "array") continue;
    if (text.trim() !== "" && parseArrayOption(schema, text) === null) {
      return `Use ${arrayHint(schema)} in ${field.label}.`;
    }
  }
  for (const field of tool.fields) {
    if (!field.required) continue;
    const value = valueOf(field, values, dataset);
    const empty =
      field.kind === "columns"
        ? (value as string[]).length === 0
        : field.kind === "option" && optionKind(field.option_schema ?? {}) === "array"
          ? String(value).trim() === ""
          : value === "";
    if (empty) return `Fill in ${field.label}.`;
  }
  return null;
}

/** The request body: every filled field, an option as the number or flag its schema declares. */
function buildChoices(
  tool: ToolInfo,
  values: Record<string, FieldValue>,
  dataset: DatasetDetailOut | null,
): Record<string, unknown> {
  const choices: Record<string, unknown> = {};
  for (const field of tool.fields) {
    const value = valueOf(field, values, dataset);
    if (field.kind === "column" || field.kind === "group") {
      if (value !== "") choices[field.name] = value;
      continue;
    }
    if (field.kind === "columns") {
      const chosen = value as string[];
      if (chosen.length > 0) choices[field.name] = chosen;
      continue;
    }
    const kind = optionKind(field.option_schema ?? {});
    if (kind === "array") {
      const parsed = parseArrayOption(field.option_schema ?? {}, String(value));
      if (parsed !== null && parsed.length > 0) choices[field.name] = parsed;
      continue;
    }
    if (kind === "boolean") {
      choices[field.name] = value === true;
      continue;
    }
    if (value === "") continue;
    if (kind === "integer") {
      const parsed = Number.parseInt(String(value), 10);
      if (Number.isInteger(parsed)) choices[field.name] = parsed;
      continue;
    }
    if (kind === "number") {
      const parsed = Number(String(value));
      if (Number.isFinite(parsed)) choices[field.name] = parsed;
      continue;
    }
    choices[field.name] = value;
  }
  return choices;
}

/** A service failure as its message and its code (the tool's code when the envelope names one). */
function statErrorText(error: unknown): string {
  if (error instanceof ApiError) {
    const detail = error.detail as { code?: unknown } | null;
    const code = typeof detail?.code === "string" ? detail.code : error.code;
    return `${error.message} (${code})`;
  }
  return errorText(error);
}

export function StatsPanel({
  dataset,
  tools,
  onRun,
  busy,
  error,
}: StatsPanelProps): ReactElement {
  const baseId = useId();
  const [toolName, setToolName] = useState("");
  const [familyFilter, setFamilyFilter] = useState<string | null>(null);
  const [values, setValues] = useState<Record<string, FieldValue>>({});

  const tool = tools?.tools.find((entry) => entry.name === toolName) ?? null;
  const datasetKey = dataset?.id ?? null;
  // The filter row lists the families that hold a tool; the picker then narrows to one.
  const populatedFamilies =
    tools?.families.filter(([key]) =>
      tools.tools.some((entry) => entry.family === key),
    ) ?? [];
  const shownFamilies =
    familyFilter === null
      ? populatedFamilies
      : populatedFamilies.filter(([key]) => key === familyFilter);

  // A new dataset's columns are not the old ones: clear every column choice, keep options.
  useEffect(() => {
    if (tool === null) return;
    setValues((current) => {
      const next = { ...current };
      for (const field of tool.fields) {
        if (field.kind === "column" || field.kind === "group") next[field.name] = "";
        else if (field.kind === "columns") next[field.name] = [];
      }
      return next;
    });
  }, [datasetKey, tool]);

  const chooseTool = (name: string): void => {
    setToolName(name);
    const chosen = tools?.tools.find((entry) => entry.name === name) ?? null;
    setValues(chosen === null ? {} : defaultsFor(chosen));
  };

  /** Narrow the picker to one family; the chosen tool clears unless it stays visible. */
  const chooseFamily = (key: string | null): void => {
    setFamilyFilter(key);
    if (key !== null && tool !== null && tool.family !== key) {
      chooseTool("");
    }
  };

  const setField = (name: string, value: FieldValue): void => {
    setValues((current) => ({ ...current, [name]: value }));
  };

  const reason = tool === null ? null : blockReason(tool, values, dataset);
  const renderField = (field: RequestField): ReactElement => {
    const options = optionsFor(field, dataset);
    const value = valueOf(field, values, dataset);
    const fieldId = `${baseId}-${field.name}`;
    const descId = `${fieldId}-desc`;
    const describedBy = field.description == null ? undefined : descId;
    const columnChoice = field.kind !== "option";
    return (
      <div key={field.name} className="field">
        <label htmlFor={fieldId}>
          {columnChoice ? (field.question ?? field.label) : field.label}
        </label>
        {field.kind === "column" || field.kind === "group" ? (
          <select
            id={fieldId}
            aria-label={field.label}
            aria-describedby={describedBy}
            value={String(value)}
            onChange={(event) => setField(field.name, event.target.value)}
          >
            {field.kind === "group" && !field.required && (
              <option value="">Not grouped</option>
            )}
            {options.map((option) => (
              <option key={option.name} value={option.name}>
                {option.label}
              </option>
            ))}
          </select>
        ) : field.kind === "columns" ? (
          <select
            id={fieldId}
            multiple
            aria-label={field.label}
            aria-describedby={describedBy}
            value={value as string[]}
            onChange={(event) =>
              setField(
                field.name,
                Array.from(event.target.selectedOptions, (option) => option.value),
              )
            }
          >
            {options.map((option) => (
              <option key={option.name} value={option.name}>
                {option.label}
              </option>
            ))}
          </select>
        ) : (
          renderOption(field, value, fieldId, describedBy, setField)
        )}
        {numericOnly(field) && hasTextColumns(dataset) && (
          <p className="hint">Only numeric columns can be used here.</p>
        )}
        {field.description != null && (
          <p className="hint" id={descId}>
            {field.description}
          </p>
        )}
      </div>
    );
  };
  const dataFields = tool?.fields.filter((field) => field.kind !== "option") ?? [];
  const optionFields = tool?.fields.filter((field) => field.kind === "option") ?? [];
  const familyTitle =
    tool === null
      ? null
      : (tools?.families.find(([key]) => key === tool.family)?.[1] ?? null);
  const used = tool === null ? [] : usedColumns(tool, values, dataset);

  const blocked = tool === null || busy || reason !== null;
  const disabledReason =
    tool === null
      ? "Choose a tool first."
      : busy
        ? "A run is in progress."
        : reason;

  return (
    <section className="panel stats-panel" aria-label="Statistics">
      <h2 className="panel-title">Statistics</h2>
      {error != null && (
        <p className="alert alert--error" role="alert">
          {statErrorText(error)}
        </p>
      )}
      {tools === null ? (
        error == null && <p className="hint">Loading the tool catalogue…</p>
      ) : (
        <>
          <div className="field">
            <p className="field-group-title">What do you want to do?</p>
            <div className="tool-filter" role="group" aria-label="Filter tools by family">
              <button
                type="button"
                aria-pressed={familyFilter === null}
                onClick={() => chooseFamily(null)}
              >
                All
              </button>
              {populatedFamilies.map(([key, title]) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={familyFilter === key}
                  onClick={() => chooseFamily(key)}
                >
                  {title}
                </button>
              ))}
            </div>
          </div>

          <div className="field">
            <label htmlFor={`${baseId}-tool`}>Tool</label>
            <select
              id={`${baseId}-tool`}
              value={toolName}
              onChange={(event) => chooseTool(event.target.value)}
            >
              <option value="">Choose a tool</option>
              {shownFamilies.map(([key, title]) => {
                const familyTools = tools.tools.filter((entry) => entry.family === key);
                return (
                  <optgroup key={key} label={title}>
                    {familyTools.map((entry) => (
                      <option key={entry.name} value={entry.name}>
                        {entry.title}
                      </option>
                    ))}
                  </optgroup>
                );
              })}
            </select>
          </div>

          {tool !== null && (
            <>
              <div className="tool-summary" role="note">
                <p className="tool-summary__family">
                  {familyTitle === null ? "Statistical tool" : familyTitle} · {tool.title}
                </p>
                <p className="tool-summary__text">{tool.summary}</p>
              </div>
              {used.length > 0 && <p className="hint">Using {sentenceList(used)}.</p>}
            </>
          )}

          {dataFields.length > 0 && <p className="field-group-title">Data</p>}
          {dataFields.map(renderField)}
          {optionFields.length > 0 && <p className="field-group-title">Options</p>}
          {optionFields.map(renderField)}

          {tool !== null && dataset !== null && !dataset.table_stored && (
            <p className="hint">
              This dataset was uploaded before its whole table was kept. Upload it again to
              analyse its other columns.
            </p>
          )}

          <div className="field">
            <button
              type="button"
              onClick={() => {
                if (tool !== null) onRun(tool.name, buildChoices(tool, values, dataset));
              }}
              className="stats-run"
              disabled={blocked}
            >
              Run the tool
            </button>
            {disabledReason != null && (
              <p className="hint" role="status">
                {disabledReason}
              </p>
            )}
          </div>
        </>
      )}
    </section>
  );
}

/** One option control, by the kind its schema declares. */
function renderOption(
  field: RequestField,
  value: FieldValue,
  id: string,
  describedBy: string | undefined,
  setField: (name: string, value: FieldValue) => void,
): ReactElement {
  const schema = field.option_schema ?? {};
  const kind = optionKind(schema);
  if (kind === "boolean") {
    return (
      <input
        id={id}
        type="checkbox"
        aria-describedby={describedBy}
        checked={value === true}
        onChange={(event) => setField(field.name, event.target.checked)}
      />
    );
  }
  if (kind === "integer" || kind === "number") {
    return (
      <input
        id={id}
        type="number"
        step={kind === "integer" ? "1" : "any"}
        aria-describedby={describedBy}
        value={String(value)}
        onChange={(event) => setField(field.name, event.target.value)}
      />
    );
  }
  if (kind === "array") {
    if (arrayItemKind(schema) === "rows") {
      return (
        <textarea
          id={id}
          rows={3}
          aria-describedby={describedBy}
          placeholder={arrayHint(schema)}
          value={String(value)}
          onChange={(event) => setField(field.name, event.target.value)}
        />
      );
    }
    return (
      <input
        id={id}
        type="text"
        aria-describedby={describedBy}
        placeholder={arrayHint(schema)}
        value={String(value)}
        onChange={(event) => setField(field.name, event.target.value)}
      />
    );
  }
  if (kind === "select") {
    return (
      <select
        id={id}
        aria-describedby={describedBy}
        value={String(value)}
        onChange={(event) => setField(field.name, event.target.value)}
      >
        <option value="">Choose…</option>
        {optionChoices(schema).map((choice) => (
          <option key={choice} value={choice}>
            {choice}
          </option>
        ))}
      </select>
    );
  }
  return (
    <input
      id={id}
      type="text"
      aria-describedby={describedBy}
      value={String(value)}
      onChange={(event) => setField(field.name, event.target.value)}
    />
  );
}
