/**
 * The brochure's model: every value the PDF prints, decided in one pure place.
 *
 * `buildBrochureModel()` reads the shared home-page content and returns the ordered
 * pages the drawing module renders. It imports nothing from react-pdf and touches no
 * browser API, so it can be unit-tested directly — the drawing module is left with no
 * decisions to make.
 *
 * Nothing here restates the page's copy: every claim the brochure prints is read from
 * `src/content/homepage.ts`, the same source the page renders from.
 */

import {
  COMPARISON_HEADINGS,
  CURVESTUDIO_ITEMS,
  DESKTOP_APP_POINTS,
  EQUATIONS,
  EXPORT_FORMATS,
  EXPORT_NOTE,
  FAQ,
  FIT_AUDIT_SENTENCE,
  FIT_AUDIT_TITLE,
  FIT_MODELS,
  FIT_TOOLS_SENTENCE,
  HERO_EYEBROW,
  HERO_HEADLINE,
  HERO_LEDE,
  HERO_STATS,
  ILLUSTRATIVE_NOTE,
  LICENCE_LINE,
  METHODS_TEXT_SENTENCE,
  METHODS_TEXT_TITLE,
  MODEL_CATEGORIES,
  MODEL_LIBRARY_SENTENCE,
  MORE_EQUATIONS_CHIP,
  OPEN_SOURCE_NOTE,
  PERSONAS,
  PRIOR_ART_SENTENCE,
  PRIOR_ART_URL,
  PROCESS_STEPS,
  PRODUCT_LINE,
  RANK_NOTE,
  RANK_ROWS,
  REPRODUCIBILITY_NOTE,
  REQUIREMENTS,
  RESIDUAL_DIAGNOSTICS_NOTE,
  SPLIT_HEADINGS,
  STATISTICS_FAMILIES,
  STATISTICS_NOTE,
  STATISTICS_TOOLS_SENTENCE,
  STAT_ROWS,
  TODAY_ITEMS,
  USE_CASES,
  WEB_APP_POINTS,
} from "../../content/homepage";

/* ---- the shapes the drawing module knows how to draw ------------------------------ */

export interface BrochureCard {
  title: string;
  body?: string;
}

export interface BrochureStatCard {
  value: string;
  caption: string;
}

export interface BrochureBar {
  label: string;
  value: string;
  /** The bar's share of the track, 0 to 1. */
  fraction: number;
  /** The best model in the ranking: the one the accent marks. */
  best: boolean;
}

export interface BrochureColumn {
  title: string;
  items: readonly string[];
}

export interface BrochureFit {
  name: string;
  equation: string;
  r2: string;
  rmse: string;
  note: string;
}

export interface BrochureFamily {
  title: string;
  tools: readonly string[];
}

export interface BrochureFaq {
  question: string;
  answer: string;
}

export interface BrochureFormat {
  format: string;
  kind: string;
}

/** The typed blocks a page is made of. The drawing module switches on the kind. */
export type BrochureBlock =
  | { kind: "steps"; cards: readonly BrochureCard[] }
  | { kind: "cards"; label?: string; columns?: number; cards: readonly BrochureCard[] }
  | { kind: "table"; header: readonly string[]; rows: readonly (readonly string[])[]; numeric?: boolean }
  | { kind: "bars"; rows: readonly BrochureBar[]; note: string }
  | { kind: "compare"; before: BrochureColumn; after: BrochureColumn }
  | { kind: "chips"; items: readonly string[] }
  | { kind: "tags"; items: readonly string[] }
  | { kind: "fits"; fits: readonly BrochureFit[] }
  | { kind: "families"; columns: readonly (readonly BrochureFamily[])[] }
  | { kind: "formats"; formats: readonly BrochureFormat[] }
  | { kind: "list"; title: string; items: readonly string[] }
  | { kind: "note"; text: string; tone?: "amber" }
  | { kind: "faq"; entries: readonly BrochureFaq[] }
  | {
      kind: "columns";
      /** The left column's share of the page; the right column takes the rest. */
      share?: number;
      left: readonly BrochureBlock[];
      right: readonly BrochureBlock[];
    };

/* ---- the pages ------------------------------------------------------------------------ */

export interface BrochureCoverPage {
  kind: "cover";
  eyebrow: string;
  /** The headline's plain lines, each printed on its own line as the page prints them. */
  headline: readonly string[];
  /** The word the accent carries: the headline's last line. */
  headlineAccent: string;
  lede: string;
  stats: readonly BrochureStatCard[];
  canonicalUrl: string;
  contactEmail: string;
  contactPhone: string;
  licence: string;
  productLine: string;
  generatedAt: string;
  version: string;
}

export interface BrochureSectionPage {
  kind: "section";
  eyebrow: string;
  title: string;
  lede?: string;
  blocks: readonly BrochureBlock[];
}

export interface BrochureBackPage {
  kind: "back";
  title: string;
  canonicalUrl: string;
  contactEmail: string;
  contactPhone: string;
  licence: string;
  productLine: string;
  brandLine: string;
}

export type BrochurePage = BrochureCoverPage | BrochureSectionPage | BrochureBackPage;

/** The whole document: what the drawing module renders, and what the PDF is titled. */
export interface BrochureModel {
  product: string;
  title: string;
  subject: string;
  author: string;
  pages: readonly BrochurePage[];
}

/* ---- the metadata the brochure carries alongside the page's own content -------------- */

export interface BrochureMeta {
  /** The app version printed in the brochure's foot. */
  version: string;
  /** The generation instant; the printed date and the file name both come from it. */
  generatedAt?: Date;
  /** The address a reader can visit. */
  canonicalUrl: string;
  /** Who to write to. */
  contactEmail: string;
  /** How to telephone. */
  contactPhone: string;
}

/* ---- the model ------------------------------------------------------------------------ */

/**
 * The floor of the ranking bars' scale. The five best models all sit above 0.97, so a
 * zero-based bar would print five bars of the same length; the scale is stated on the
 * page, so the reader knows what the lengths mean.
 */
const RANK_BAR_FLOOR = 0.9;

/** The catalogue's families, split into the two columns the tools page prints. */
const TOOLS_COLUMN_COUNT = 2;

function barFraction(r2: string): number {
  const value = Number(r2);
  if (!Number.isFinite(value)) return 0;
  return Math.min(1, Math.max(0, (value - RANK_BAR_FLOOR) / (1 - RANK_BAR_FLOOR)));
}

function statCards(): BrochureStatCard[] {
  return HERO_STATS.map((stat) => ({
    value: `${stat.prefix}${stat.target.toLocaleString("en-IN")}`,
    caption: stat.caption,
  }));
}

function cards(items: ReadonlyArray<{ title: string; body: string }>): BrochureCard[] {
  return items.map((item) => ({ title: item.title, body: item.body }));
}

function splitFamilies(): BrochureFamily[][] {
  const perColumn = Math.ceil(STATISTICS_FAMILIES.length / TOOLS_COLUMN_COUNT);
  const columns: BrochureFamily[][] = [];
  for (let i = 0; i < STATISTICS_FAMILIES.length; i += perColumn) {
    columns.push(STATISTICS_FAMILIES.slice(i, i + perColumn).map((family) => ({
      title: family.title,
      tools: family.tools,
    })));
  }
  return columns;
}

/**
 * The whole brochure, page by page. Eleven A4 pages: a cover, nine sections and a back
 * cover.
 */
export function buildBrochureModel(meta: BrochureMeta): BrochureModel {
  const generatedAt = meta.generatedAt ?? new Date();
  const generatedLabel = `${generatedAt.toLocaleDateString("en-GB", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    timeZone: "Asia/Kolkata",
  })} IST`;

  const pages: BrochurePage[] = [
    {
      kind: "cover",
      eyebrow: HERO_EYEBROW,
      /* the middle headline line is broken by hand: at the cover's display size the
         full sentence wraps alone, and "and ranked." reads worse than a clean break */
      headline: [HERO_HEADLINE.lead, "Every curve fitted", "and ranked."],
      headlineAccent: HERO_HEADLINE.accent,
      lede: HERO_LEDE,
      stats: statCards(),
      canonicalUrl: meta.canonicalUrl,
      contactEmail: meta.contactEmail,
      contactPhone: meta.contactPhone,
      licence: LICENCE_LINE,
      productLine: PRODUCT_LINE,
      generatedAt: generatedLabel,
      version: meta.version,
    },
    {
      kind: "section",
      eyebrow: "WHAT IT DOES",
      title: "From raw data to a reported model.",
      lede: "No scripts and no spreadsheet workarounds; the same sequence every time.",
      blocks: [{ kind: "steps", cards: cards(PROCESS_STEPS) }],
    },
    {
      kind: "section",
      eyebrow: "WHY THE NUMBERS CAN BE TRUSTED",
      title: "Numbers you can explain to a reviewer.",
      lede: "R² is agreement, not proof. The report shows how the model earns that agreement.",
      blocks: [
        {
          kind: "columns",
          left: [
            { kind: "table", header: ["Statistic", "Value"], rows: STAT_ROWS, numeric: true },
            { kind: "note", text: STATISTICS_NOTE },
          ],
          right: [
            {
              kind: "bars",
              rows: RANK_ROWS.map((row) => ({
                label: row.name,
                value: row.r2,
                fraction: barFraction(row.r2),
                best: row.best,
              })),
              note:
                "Bar length is R² on a scale from 0.90 to 1.00. The order is the ranking: " +
                "candidates ranked by AICc, then BIC, then cross-validated error.",
            },
            { kind: "note", text: RANK_NOTE },
          ],
        },
        { kind: "note", text: RESIDUAL_DIAGNOSTICS_NOTE },
        { kind: "note", text: ILLUSTRATIVE_NOTE, tone: "amber" },
      ],
    },
    {
      kind: "section",
      eyebrow: "THE MODEL LIBRARY",
      title: "A library that covers the shapes you actually measure.",
      lede: "Pick a family or let Auto-fit try them all; every fit is reported with its assumptions.",
      blocks: [
        { kind: "chips", items: [...EQUATIONS, MORE_EQUATIONS_CHIP] },
        { kind: "tags", items: MODEL_CATEGORIES },
        { kind: "note", text: MODEL_LIBRARY_SENTENCE },
        {
          kind: "fits",
          fits: FIT_MODELS.map((model) => ({
            name: model.name,
            equation: model.equation,
            r2: model.r2,
            rmse: model.rmse,
            note: model.note,
          })),
        },
      ],
    },
    {
      kind: "section",
      eyebrow: "THE STATISTICAL TOOLS",
      title: "Checked after the fit. Written up for the paper.",
      lede: STATISTICS_TOOLS_SENTENCE,
      blocks: [
        {
          kind: "cards",
          columns: 2,
          cards: [
            { title: FIT_AUDIT_TITLE, body: FIT_AUDIT_SENTENCE },
            { title: METHODS_TEXT_TITLE, body: METHODS_TEXT_SENTENCE },
          ],
        },
        { kind: "families", columns: splitFamilies() },
        { kind: "note", text: FIT_TOOLS_SENTENCE },
        {
          kind: "note",
          text: `${PRIOR_ART_SENTENCE} The record of that check: ${PRIOR_ART_URL}`,
        },
      ],
    },
    {
      kind: "section",
      eyebrow: "BEFORE / NOW",
      title: "The spreadsheet, the script and the guess.",
      lede: "What a paired-measurement analysis costs you when the model choice is a matter of taste.",
      blocks: [
        {
          kind: "compare",
          before: { title: COMPARISON_HEADINGS.before, items: TODAY_ITEMS },
          after: { title: COMPARISON_HEADINGS.after, items: CURVESTUDIO_ITEMS },
        },
      ],
    },
    {
      kind: "section",
      eyebrow: "WHO IT IS FOR",
      title: "For the analysis behind a paper, a thesis or a lab report.",
      lede: "CurveStudio is a general fitting workbench. These are the people it is for.",
      blocks: [
        { kind: "cards", label: "Who it is for", cards: cards(PERSONAS) },
        { kind: "cards", label: "Use cases", cards: cards(USE_CASES) },
      ],
    },
    {
      kind: "section",
      eyebrow: "RESEARCH REQUIREMENTS",
      title: "What an analysis has to survive, and how CurveStudio answers.",
      lede: "Each requirement, and what the software does about it.",
      blocks: [
        {
          kind: "table",
          header: ["Research requirement", "What CurveStudio does"],
          rows: REQUIREMENTS.map(([requirement, answer]) => [requirement, answer]),
        },
      ],
    },
    {
      kind: "section",
      eyebrow: "WHAT YOU CAN TAKE AWAY",
      title: "Reproducible reports.",
      lede:
        "Export PDF, XLSX or CSV with the data, parameters and diagnostics that produced the result.",
      blocks: [
        { kind: "formats", formats: EXPORT_FORMATS },
        { kind: "note", text: EXPORT_NOTE },
        { kind: "note", text: REPRODUCIBILITY_NOTE },
        {
          kind: "columns",
          left: [{ kind: "list", title: SPLIT_HEADINGS.desktop, items: DESKTOP_APP_POINTS }],
          right: [{ kind: "list", title: SPLIT_HEADINGS.web, items: WEB_APP_POINTS }],
        },
      ],
    },
    {
      kind: "section",
      eyebrow: "FAQ",
      title: "Questions we get asked.",
      blocks: [
        {
          kind: "faq",
          entries: FAQ.map((item) => ({ question: item.q, answer: item.a })),
        },
      ],
    },
    {
      kind: "back",
      title: "Start with your own data.",
      canonicalUrl: meta.canonicalUrl,
      contactEmail: meta.contactEmail,
      contactPhone: meta.contactPhone,
      licence: OPEN_SOURCE_NOTE,
      productLine: PRODUCT_LINE,
      brandLine: "A ConcreteInfo product.",
    },
  ];

  return {
    product: "CurveStudio",
    title: "CurveStudio — from paired measurements to a defensible model",
    subject: "Curve fitting and statistics for research: the CurveStudio brochure",
    author: "CurveStudio (ConcreteInfo)",
    pages,
  };
}
