/**
 * The home page's copy and data, in one place.
 *
 * The page and the PDF brochure both read from here, so the two can never drift
 * apart: the brochure is generated from these values rather than restating them
 * from memory. Nothing in this module touches React or the DOM — it is data (with
 * the icon components the page renders) that either side can read.
 */

import {
  Activity,
  Atom,
  Cog,
  FileText,
  FlaskConical,
  Gauge,
  GraduationCap,
  Presentation,
  Sigma,
  Sparkles,
  TestTube,
  TrendingUp,
  Waves,
} from "lucide-react";

/* ---- where the product lives and how to reach it ----------------------------------- */

/** The site's own address: the canonical link, and the one the brochure prints. The app
 *  answers on concreteinfo.cloud and concreteinfo.online; from late December 2026 the
 *  .online address is the primary one (owner, 22/12/2026). */
export const CANONICAL_URL = "https://curvestudio.concreteinfo.online/";

/** Who to write to. */
export const CONTACT_EMAIL = "amit@concreteinfo.in";

/** How to telephone. */
export const CONTACT_PHONE = "+91 99309 54848";

/** The public repository: the source, the issues and the releases. */
export const REPO_URL = "https://github.com/amitwh/ConcreteInfo_CurveStudio";

/** Every release, with the downloadable desktop builds. */
export const RELEASES_URL = `${REPO_URL}/releases`;

/** The issue tracker, where a bug or a request is filed. */
export const ISSUES_URL = `${REPO_URL}/issues`;

/** The licence the repository carries, as the FAQ and the footer already state it. */
export const LICENCE_URL = "https://www.gnu.org/licenses/agpl-3.0.html";

/** One file the advertised release carries: a desktop build, or its checksum file. */
export interface ReleaseAsset {
  /** The platform the file runs on. */
  platform: "Windows" | "Linux";
  /** What the file is, in the user's words; "checksums" marks a checksum file. */
  kind: string;
  /** The file's name, exactly as the release carries it. */
  file: string;
}

/** The release's tag, shared by the tag line and the download addresses. */
const RELEASE_TAG = "v1.16.0";

/** The release the page advertises. Bump the tag and these files together. */
export const LATEST_RELEASE = {
  /** The tag of the release the page advertises. */
  tag: RELEASE_TAG,
  /** The day the release was published, written out. */
  releasedOn: "31 December 2026",
  /** The release's own page on GitHub. */
  url: `${RELEASES_URL}/tag/${RELEASE_TAG}`,
  /** The downloadable files that release carries: five builds, then two checksum files. */
  assets: [
    {
      platform: "Windows",
      kind: "installer",
      file: "curvestudio-desktop-1.16.0-windows-x86_64-setup.exe",
    },
    {
      platform: "Windows",
      kind: "portable zip",
      file: "curvestudio-desktop-1.16.0-windows-x86_64.zip",
    },
    {
      platform: "Linux",
      kind: "AppImage",
      file: "curvestudio-desktop-1.16.0-linux-x86_64.AppImage",
    },
    {
      platform: "Linux",
      kind: "tarball",
      file: "curvestudio-desktop-1.16.0-linux-x86_64.tar.gz",
    },
    {
      platform: "Linux",
      kind: "Debian package",
      file: "curvestudio-desktop_1.16.0_amd64.deb",
    },
    {
      platform: "Windows",
      kind: "checksums",
      file: "SHA256SUMS-windows-x86_64",
    },
    {
      platform: "Linux",
      kind: "checksums",
      file: "SHA256SUMS-linux-x86_64",
    },
  ] as const,
};

/** Where one asset of the release downloads from. */
export function releaseAssetUrl(file: string): string {
  return `${RELEASES_URL}/download/${LATEST_RELEASE.tag}/${file}`;
}

/* ---- the source and release band ------------------------------------------------ */

/** The band's eyebrow. */
export const GITHUB_EYEBROW = "SOURCE AND RELEASES";

/** The band's heading. */
export const GITHUB_HEADING = "The source is open. The installers are on the releases page.";

/** The band's lede. */
export const GITHUB_LEDE =
  "CurveStudio is developed in public under AGPL-3.0. Every release carries the desktop " +
  "builds for Windows and Linux, with SHA256SUMS files to check a download before you run it.";

/** The repository card's heading. */
export const REPO_CARD_TITLE = "The repository";

/** What the repository card says the repository holds. */
export const REPO_CARD_NOTE =
  "The full source of the web app, the desktop app and the fitting engine. The repository " +
  "is public and licensed AGPL-3.0.";

/** The repository's contents, as the card's list. Every path is a directory of the
 *  repository, so the claim is checkable from the tree. */
export const REPO_CONTENTS: ReadonlyArray<string> = [
  "The fitting engine and the statistical tools (packages/core)",
  "The model library (packages/model_library)",
  "Reporting and plotting (packages/reporting, packages/plotting)",
  "The web app, the API and the desktop app (apps/web, apps/api, apps/desktop), with the test suite in tests/",
];

/** The link to the licence, under the repository card's note. */
export const REPO_LICENCE_LINK = "Read the AGPL-3.0 licence";

/**
 * The repository's quick facts, as the repository itself reports them: the languages it
 * is written in, the licence it carries and the way to take a copy of it.
 */
export const REPO_FACTS: ReadonlyArray<{ label: string; value: string }> = [
  { label: "Written in", value: "Python and TypeScript" },
  { label: "Licence", value: "AGPL-3.0" },
  { label: "Issues", value: "Open, on GitHub" },
];

/** The command that takes a copy of the repository. */
export const REPO_CLONE = {
  label: "Clone it with",
  command: `git clone ${REPO_URL}.git`,
} as const;

/** The repository card's link to browse the source. */
export const REPO_SOURCE_LINK = "Browse the source";

/** The repository card's link to the issue tracker. */
export const REPO_ISSUES_LINK = "Report an issue";

/** The release card's heading. */
export const RELEASE_CARD_TITLE = "The latest release";

/** The release card's note about the desktop builds. */
export const RELEASE_CARD_NOTE =
  "The desktop builds are attached to every release. The desktop app needs no account and " +
  "runs fully offline.";

/** The release card's note about the checksum files. */
export const RELEASE_CHECKSUMS_NOTE =
  "Each SHA256SUMS file lists the checksum of every build for its platform.";

/** The release card's link to the release's own page. */
export const RELEASE_PAGE_LINK = "Open the release page";

/** The band's button to the repository. */
export const GITHUB_REPO_BUTTON = "View the source on GitHub";

/** The band's button to the releases. */
export const GITHUB_RELEASES_BUTTON = "Get the latest release";

/* ---- the hero's quiet links ------------------------------------------------------- */

/** The hero's quiet link to the repository. */
export const HERO_REPO_LINK = "Source on GitHub";

/** The hero's quiet link to the latest release. */
export const HERO_RELEASES_LINK = `Latest release (${RELEASE_TAG})`;

/* ---- the hero ------------------------------------------------------------------ */

/** The hero's eyebrow, over the headline. */
export const HERO_EYEBROW = "CURVE FITTING AND STATISTICS · VALIDATED ON NIST STRD DATASETS";

/** The hero's headline, in the page's three lines: two plain and one in the accent.
 *  It says what the product does in the lab's own words: one dataset goes in, every
 *  candidate curve comes back fitted and ranked, and the winner carries its proof. */
export const HERO_HEADLINE = {
  lead: "One dataset in.",
  middle: "Every curve fitted and ranked.",
  accent: "The best fit, proven.",
} as const;

/** The hero's lede, under the headline. */
export const HERO_LEDE =
  "CurveStudio fits every applicable model to your data, ranks them on the evidence, " +
  "and gives you the statistics to report: parameter uncertainty and residual " +
  "diagnostics you can defend.";

/** One of the hero's four figures: the number it counts to, and the label under it. */
export interface HeroStat {
  /** The number the page counts up to. */
  target: number;
  /** A prefix printed before the number ("~" for the model count). */
  prefix: string;
  /** The label under the numeral. */
  caption: string;
}

/** The hero's four figures: the candidates, the library, the tools and the exports. */
export const HERO_STATS: ReadonlyArray<HeroStat> = [
  { target: 174, prefix: "", caption: "candidates ranked in one run" },
  { target: 200, prefix: "~", caption: "models in the library" },
  { target: 36, prefix: "", caption: "statistical tools" },
  { target: 6, prefix: "", caption: "export formats" },
];

/* ---- the pillars, the steps and the comparison band ------------------------------ */

export const PILLARS = [
  {
    icon: Sparkles,
    title: "Auto-fit ranking",
    body: "Every applicable model is fitted and ranked in one run. The order is the ranking, not a guess.",
  },
  {
    icon: Sigma,
    title: "Honest statistics",
    body: "R², adjusted R², RMSE, AICc and confidence bands are all reported, not hidden behind one score.",
  },
  {
    icon: FileText,
    title: "Reproducible reports",
    body: "Export PDF, XLSX or CSV with the data, parameters and diagnostics that produced the result.",
  },
] as const;

export const STEPS = [
  {
    kind: "upload" as const,
    title: "Upload x/y data",
    body: "Drop a CSV or XLSX file, or paste columns. Map the pair you want to fit.",
  },
  {
    kind: "rank" as const,
    title: "Every model tried and ranked",
    body: "Around 200 forms are fitted and ordered by AICc or BIC, not by whichever looks best.",
  },
  {
    kind: "inspect" as const,
    title: "Inspect statistics, bands, diagnostics",
    body: "Read the parameters, confidence bands and residuals before you trust a line.",
  },
  {
    kind: "export" as const,
    title: "Export PDF / XLSX / CSV",
    body: "The report carries the inputs, the model, the statistics and the plots together.",
  },
] as const;

/**
 * The analysis as one sequence: the page's four steps with the two the comparison
 * band names between them — enumerate the forms, and diagnose the residuals. Every
 * body below is a sentence the page already prints.
 */
export const PROCESS_STEPS: ReadonlyArray<{ title: string; body: string }> = [
  { title: STEPS[0].title, body: STEPS[0].body },
  {
    title: "Enumerate every applicable form",
    body: "Every applicable form is enumerated and fitted — around 200 candidates in one run.",
  },
  { title: "Fit and rank every candidate", body: PILLARS[0].body },
  { title: STEPS[2].title, body: STEPS[2].body },
  {
    title: "Diagnose the residuals",
    body: "Residual tests for normality, autocorrelation and heteroscedasticity.",
  },
  { title: STEPS[3].title, body: STEPS[3].body },
];

export const EQUATIONS = [
  "y = a·exp(−b·x)+c",
  "y = L/(1+exp(−k(x−x₀)))",
  "y = Vmax·S/(Km+S)",
  "y = a+b·x+c·x²",
];

/** The chip that closes the equation row: the library is bigger than the four shown. */
export const MORE_EQUATIONS_CHIP = "and ~200 more";

/** What a paired-measurement analysis costs when the model choice is a matter of taste. */
export const TODAY_ITEMS = [
  "a spreadsheet of pasted values",
  "a script copied from a forum",
  "whichever model happened to look best",
  "R² on its own",
  "parameters with no uncertainty",
  "a reviewer asking how the model was chosen",
  "the whole analysis redone for the next paper",
] as const;

/** The same analysis, run through CurveStudio. */
export const CURVESTUDIO_ITEMS = [
  "the pairs uploaded once",
  "every applicable form enumerated",
  "candidates ranked by AICc, then BIC, then cross-validated error",
  "adjusted R², RMSE and confidence intervals side by side",
  "parameter standard errors and confidence bands",
  "residual tests for normality, autocorrelation and heteroscedasticity",
  "one export carrying the data, the fit and the diagnostics",
] as const;

/** The two column headings of the comparison band. */
export const COMPARISON_HEADINGS = {
  before: "What the analysis looks like now",
  after: "What it looks like with CurveStudio",
} as const;

/* ---- the numbers the page reports ------------------------------------------------ */

export const STAT_ROWS: ReadonlyArray<[string, string]> = [
  ["R²", "0.9964"],
  ["Adjusted R²", "0.9951"],
  ["RMSE", "0.0412"],
  ["AICc", "−182.4"],
  ["95% confidence interval", "±0.083"],
];

/** How to read the table above: each statistic's own caveat. */
export const STATISTICS_NOTE =
  "Adjusted R² penalises extra parameters; AICc compares models while accounting " +
  "for small samples; the confidence interval belongs to the fitted line, not to a " +
  "future measurement; that is the prediction band.";

export const RANK_ROWS = [
  { rank: 1, name: "y = a·exp(−b·x)+c", r2: "0.9964", status: "best", best: true },
  { rank: 2, name: "y = a·exp(−b·x)", r2: "0.9949", status: "close", best: false },
  { rank: 3, name: "y = L/(1+exp(−k(x−x₀)))", r2: "0.9912", status: "plausible", best: false },
  { rank: 4, name: "y = c+a·x^b", r2: "0.9871", status: "plausible", best: false },
  { rank: 5, name: "y = a+b·ln(x)", r2: "0.9738", status: "review", best: false },
] as const;

/** The ranking keeps going; the export carries the whole order. */
export const RANK_NOTE =
  "Rows continue past rank five. The export keeps the full ranking, so a reviewer can " +
  "see what was rejected and why.";

/* ---- who it is for ---------------------------------------------------------------- */

export const USE_CASES = [
  { icon: Activity, title: "Reaction kinetics", body: "Concentration against time, with rate constants and their limits." },
  { icon: FlaskConical, title: "Enzyme kinetics", body: "Rate against substrate concentration." },
  { icon: TrendingUp, title: "Growth curves", body: "Population against time." },
  { icon: Gauge, title: "Calibration and drift", body: "Instrument response against standard concentration, today and next month." },
  { icon: Waves, title: "Spectra and chromatograms", body: "Sum-of-peaks models resolve overlapping bands." },
  { icon: Sigma, title: "Dose–response", body: "Sigmoid models give a half-maximal concentration with its interval." },
  { icon: Atom, title: "Teaching-lab physics", body: "Decay, cooling and damped oscillations." },
] as const;

export const PERSONAS = [
  { icon: FlaskConical, title: "Research scientists", body: "Test competing models on equal terms and report the one the data supports." },
  { icon: TestTube, title: "Laboratory analysts", body: "Calibration curves, peak fits and method comparisons, with the uncertainty attached." },
  { icon: GraduationCap, title: "Postgraduate students", body: "Learn what R², AICc and a confidence band actually say about your data." },
  { icon: Cog, title: "Engineers in research and test", body: "Fit sensor, materials and reliability data on your own machine." },
  { icon: Presentation, title: "Lecturers", body: "Show a class why a high R² is not the end of the argument." },
] as const;

/* ---- what an analysis has to survive ----------------------------------------------- */

/** What a desktop project file records, so the run can be repeated as written. */
export const REPRODUCIBILITY_NOTE =
  "Desktop project files record the data, every cleaning step, the fit settings, " +
  "random seeds and software versions.";

/** The research requirements table: the requirement, then what the software does about it. */
export const REQUIREMENTS: ReadonlyArray<readonly [string, string]> = [
  ["Choose a model on evidence", "Fits every applicable model and ranks them by AICc, BIC, adjusted R² and cross-validated error. Models that draw the same curve share a rank."],
  ["Report uncertainty honestly", "Parameter standard errors and 95 % confidence intervals; confidence and prediction bands; Monte-Carlo uncertainty propagation; cross-validated error."],
  ["Show that the fit hides nothing", "Residual diagnostics: Shapiro–Wilk, Anderson–Darling, Durbin–Watson, Ljung–Box, Breusch–Pagan, leverage and influence."],
  ["Trust the arithmetic", "Checked against NIST StRD certified datasets. A fit that does not converge is reported as failed, never replaced by a plausible answer."],
  ["Use your own equation", "Custom models with named parameters, start values and bounds."],
  ["Account for measurement error", "Weighted least squares."],
  ["Reproduce it next year", REPRODUCIBILITY_NOTE],
  ["Publish and archive", "Reports in CSV, JSON, XLSX and PDF; plots as PNG and SVG (the desktop app also exports plots as PDF)."],
];

/** The residual tests the report runs, as the brochure's note on the numbers. */
export const RESIDUAL_DIAGNOSTICS_NOTE =
  "Residual diagnostics — Shapiro–Wilk, Anderson–Darling, Durbin–Watson, Ljung–Box, " +
  "Breusch–Pagan, leverage and influence.";

/* ---- the model library -------------------------------------------------------------- */

/** The families the library covers. */
export const MODEL_CATEGORIES: ReadonlyArray<string> = [
  "Growth & decay",
  "Sigmoids",
  "Binding models",
  "Polynomials",
  "Custom grammar",
];

/** What the library holds, in one sentence. */
export const MODEL_LIBRARY_SENTENCE =
  "Around 200 forms: growth and decay, sigmoids, binding models, polynomials, plus a " +
  "custom grammar for equations of your own.";

/* ---- the statistical tools ------------------------------------------------------------ */

/** The thirty-six statistical tools that have shipped, by family, in the catalogue's order.
 *  Titles are the catalogue's own (`packages/core/src/curvestudio/tools/stats/registry.py`,
 *  `FAMILIES` and each registered tool's `title`); the count and titles are pinned by the
 *  "lists the thirty-six statistical tools by family" test in `HomePage.test.tsx`. Bump this
 *  list, `STATISTICS_TOOLS_SENTENCE` and the hero's "statistical tools" card together. */
export const STATISTICS_FAMILIES: ReadonlyArray<{ title: string; tools: readonly string[] }> = [
  { title: "Summarise", tools: ["Descriptive statistics", "Distribution analysis"] },
  {
    title: "Compare means",
    tools: [
      "Analysis of variance",
      "Two-way analysis of variance",
      "Repeated-measures analysis of variance",
      "t tests",
      "Equivalence test (TOST)",
    ],
  },
  {
    title: "Rank-based comparisons",
    tools: [
      "Kruskal–Wallis test",
      "Friedman test",
      "Mann-Whitney U test",
      "Wilcoxon signed-rank test",
      "Sign test",
    ],
  },
  {
    title: "Relationships between columns",
    tools: [
      "Correlation",
      "Principal component analysis",
      "Factor analysis",
      "Logistic regression",
      "Linear regression",
      "Mediation analysis",
    ],
  },
  { title: "Counts", tools: ["Contingency table", "McNemar's test", "Proportion tests"] },
  {
    title: "Method comparison",
    tools: ["Bland–Altman agreement", "Deming regression", "Passing–Bablok regression"],
  },
  {
    title: "Measurement and classification",
    tools: [
      "Control chart and process capability",
      "Reliability (Cronbach's alpha)",
      "McDonald's omega",
      "Intraclass correlation (ICC)",
      "Cohen's kappa",
      "Receiver operating characteristic curve",
      "ROC curve comparison",
    ],
  },
  { title: "Sample size and power", tools: ["Sample size and power"] },
  { title: "Advanced models", tools: ["Linear mixed model", "Survival analysis"] },
  { title: "Evidence synthesis", tools: ["Meta-analysis"] },
  { title: "Bayesian tests", tools: ["Bayesian test"] },
];

/** The heading of the statistical-tools block. */
export const STATISTICS_TOOLS_TITLE = "The statistical tools";

/** What the tools are for, one sentence: each family's purpose in turn, and the three
 *  surfaces that run the same catalogue. Pinned verbatim by `HomePage.test.tsx`. */
export const STATISTICS_TOOLS_SENTENCE =
  "Thirty-six statistical tools, from summarising the columns of a dataset to planning the " +
  "sample a study needs, compare means and ranks, trace relationships, count associations, " +
  "compare two methods, check a score's discrimination, a scale's consistency and a " +
  "process's stability, combine the effects of several studies, weigh a hypothesis against " +
  "its alternative under a stated prior, and model grouped or time-to-event data — in the " +
  "web app, the desktop app and the command line.";

/** Three fit-centric tools that are not in the catalogue, because they start from a fit
 *  rather than a dataset's columns. Pinned verbatim by `HomePage.test.tsx`. */
export const FIT_TOOLS_SENTENCE =
  "Three more tools start from a fit: a model discernibility report, an experiment " +
  "feasibility simulator and a next-measurement advisor — in the web app, the desktop app " +
  "and the command line.";

/* ---- the fit audit and the methods text ---------------------------------------------- */

/** The section's three sentences. Pinned verbatim by `HomePage.test.tsx` and backed, claim
 *  by claim, in `homepage-claims.md`. The third says what a check found and where its record
 *  is: a capability not found is not proof that nobody has it, so nothing here claims one. */
export const FIT_AUDIT_SENTENCE =
  "After every fit, a fit audit checks the evidence for you: each check gets a verdict, the numbers behind it and what to do next.";
/** The heading of the fit-audit card. */
export const FIT_AUDIT_TITLE = "Fit audit";
export const METHODS_TEXT_SENTENCE =
  "A methods text writes the fit up for you: the model, the estimator, the estimates with their standard errors and the citations, as plain text, Markdown or LaTeX.";
/** The heading of the methods-text card. */
export const METHODS_TEXT_TITLE = "Methods text";
export const PRIOR_ART_SENTENCE =
  "We looked for these two in the public documentation of CurveExpert and CurveExpert Pro, Origin, GraphPad Prism, LabPlot, SciDAVis, QtiPlot, jamovi and JASP in November 2026, and did not find either offered in its own right; those tools offer residual plots and tests, rankings, pairwise comparisons and equation export.";

/** The record of that check: a file of the repository the footer's source link names. */
export const PRIOR_ART_URL =
  "https://github.com/amitwh/ConcreteInfo_CurveStudio/blob/main/docs/prior-art.md";

/* ---- "Fits you can reproduce" gallery ------------------------------------------------- */

export interface FitModel {
  id: string;
  name: string;
  equation: string;
  r2: string;
  rmse: string;
  note: string;
  f: (x: number) => number;
  domain: readonly [number, number];
}

/** Six representative shapes, each with a fixed illustrative fit. Everything is
 *  deterministic, so the chart is identical on every visit without a fitting engine. */
export const FIT_MODELS: readonly FitModel[] = [
  {
    id: "exp-decay",
    name: "Exponential decay",
    equation: "y = a·exp(−b·x)+c",
    r2: "0.9964",
    rmse: "1.84",
    note: "radioactive decay, first-order reaction kinetics and diffusion profiles with depth or time.",
    f: (x) => 98 * Math.exp(-0.42 * x) + 12,
    domain: [0, 10],
  },
  {
    id: "logistic",
    name: "Logistic growth",
    equation: "y = L/(1+exp(−k(x−x₀)))",
    r2: "0.9931",
    rmse: "2.37",
    note: "population growth, substrate uptake and any response that levels off.",
    f: (x) => 96 / (1 + Math.exp(-0.9 * (x - 4))),
    domain: [0, 10],
  },
  {
    id: "langmuir",
    name: "Langmuir binding",
    equation: "y = Bmax·x/(Kd+x)",
    r2: "0.9917",
    rmse: "2.05",
    note: "adsorption and binding isotherms, from inhibitor uptake to sensor saturation.",
    f: (x) => (120 * x) / (3.2 + x),
    domain: [0, 10],
  },
  {
    id: "gaussian",
    name: "Gaussian peak",
    equation: "y = A·exp(−(x−μ)²/(2σ²))",
    r2: "0.9894",
    rmse: "1.62",
    note: "peaks and drift: instrument response, particle-size modes and spectral lines.",
    f: (x) => 95 * Math.exp(-((x - 5.2) ** 2) / (2 * 1.35 ** 2)),
    domain: [0, 10],
  },
  {
    id: "power",
    name: "Power law",
    equation: "y = a·x^b",
    r2: "0.9862",
    rmse: "3.41",
    note: "scaling laws: allometric relations and fatigue or fracture growth exponents.",
    f: (x) => 14 * x ** 0.72,
    domain: [0, 10],
  },
  {
    id: "quadratic",
    name: "Quadratic",
    equation: "y = a+b·x+c·x²",
    r2: "0.9828",
    rmse: "3.07",
    note: "simple calibration and gentle curvature where a straight line is not enough.",
    f: (x) => 8 - 2.4 * x + 0.62 * x * x,
    domain: [0, 10],
  },
];

export const FIT_CHART = { width: 560, height: 320, top: 18, right: 18, bottom: 38, left: 48 } as const;

/** Deterministic residuals (fractions of the data range) for the scattered points. */
export const FIT_NOISE = [
  0.024, -0.018, 0.031, -0.026, 0.012, 0.038, -0.014, -0.033, 0.02, -0.007, 0.027, -0.021,
] as const;

/** The gallery's disclosure: the six fits are fixed illustrations, not a live run. */
export const ILLUSTRATIVE_NOTE = "The values shown are illustrative runs, not live data.";

/** The gallery section's lede. */
export const GALLERY_LEDE =
  "Six shapes cover most measurements. Pick one to see the curve, the confidence band " +
  `and the numbers CurveStudio reports. ${ILLUSTRATIVE_NOTE}`;

/* ---- the exports and the desktop/web split -------------------------------------------- */

/** The six export formats the hero counts: four reports and two plots. */
export const EXPORT_FORMATS: ReadonlyArray<{ format: string; kind: string }> = [
  { format: "CSV", kind: "report" },
  { format: "JSON", kind: "report" },
  { format: "XLSX", kind: "report" },
  { format: "PDF", kind: "report" },
  { format: "PNG", kind: "plot" },
  { format: "SVG", kind: "plot" },
];

/** What an export carries with it. */
export const EXPORT_NOTE =
  "Reports in CSV, JSON, XLSX and PDF; plots as PNG and SVG (the desktop app also exports plots as PDF). Each export carries the " +
  "input data, the fitted parameters, the statistics and the residual diagnostics in one report.";

/** The desktop app's four points. */
export const DESKTOP_APP_POINTS = [
  "Free, permanently",
  "Runs completely offline",
  "AGPL-3.0 source available",
  "Datasets stay on your machine",
] as const;

/** The web app's four points. The price is an owner statement (22/12/2026). */
export const WEB_APP_POINTS = [
  "Free until 26 January 2027, then ₹99 a month",
  "Same fitting engine",
  "Your data stays in your account",
  "Nothing is sold or shared for advertising",
] as const;

/** The two column headings of the desktop/web split. */
export const SPLIT_HEADINGS = {
  desktop: "Desktop app",
  web: "Web app",
} as const;

/* ---- the FAQ ---------------------------------------------------------------------------- */

/** The licence, as the FAQ states it and the brochure's back cover repeats it. The pricing
 *  is an owner statement (22/12/2026): the hosted web app is free until 26 January 2027,
 *  then ₹99 a month. The desktop app and self-hosting stay free. */
export const OPEN_SOURCE_NOTE =
  "The desktop app is free, and it stays free: AGPL-3.0 source, no account, runs offline. " +
  "The hosted web app is free to use until 26 January 2027; from 27 January 2027 it costs " +
  "₹99 a month to cover hosting. Self-host it under the same licence and the fee never applies.";

export const FAQ = [
  {
    q: "Is an R² of 1 meaningful?",
    a: "Not on its own. A perfect R² can mean the model has enough parameters to trace noise. CurveStudio reports adjusted R², AICc and residual plots so you judge the fit, not just the headline number.",
  },
  {
    q: "Can I use my own equation?",
    a: "Yes. Custom models take your own equation with named parameters, start values and bounds, and are fitted and ranked exactly like the built-in forms.",
  },
  {
    q: "How do I report a fit in a paper?",
    a: "Export the numbers as CSV, JSON, XLSX or PDF and the plots as PNG, SVG or PDF, then report the model, the parameters with their confidence intervals and the ranking statistics. A desktop project file records the full analysis: the data, the cleaning steps, the fit settings and the software versions, so the run can be repeated as written.",
  },
  {
    q: "Does it need an internet connection?",
    a: "The desktop app runs fully offline. The web app needs a connection for the account, uploads and exports; the same fitting engine runs in both.",
  },
  {
    q: "What happens to my data?",
    a: "On the web app, datasets stay in your account on the server. The desktop app keeps them on your machine. It is not sold, and it is not shared for advertising.",
  },
  {
    q: "Which models are available?",
    a: MODEL_LIBRARY_SENTENCE,
  },
  {
    q: "What can I export?",
    a: EXPORT_NOTE,
  },
  {
    q: "Is it free?",
    a: OPEN_SOURCE_NOTE,
  },
] as const;

/** The licence line the brochure's cover foot carries. */
export const LICENCE_LINE = "AGPL-3.0 · free and open source";

/** The product's one-line description, as the page's footer gives it. */
export const PRODUCT_LINE = "Curve fitting and model discovery for paired measurements.";
