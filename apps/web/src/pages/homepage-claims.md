# Home page claims

Every factual claim on the home page (`HomePage.tsx`) and what backs it. Paths are
relative to the repository root unless they start with `apps/web/`, which are relative
to `apps/web/`. Section rendering itself is pinned by `HomePage.test.tsx`.

## Hero

| Claim | Backing |
|---|---|
| "VALIDATED ON NIST STRD DATASETS" | `packages/core/src/curvestudio/testing/nist.py`; the harness runs in `tests/numerical/test_nist_linear.py`, `test_nist_nonlinear.py`, `test_nist_multistart.py`, `test_nist_report.py` |
| "fits every applicable model to your data, ranks them on the evidence" | `packages/core/src/curvestudio/discovery/engine.py`, `candidates.py` (candidate enumeration), `ranking.py` (AICc/BIC order) |
| "parameter uncertainty" | `packages/core/src/curvestudio/fitting/_uncertainty.py`; `statistics/bands.py`, `statistics/validation.py` |
| "residual diagnostics you can defend" | `packages/core/src/curvestudio/diagnostics/hypothesis_tests.py`, `residuals.py`, `report.py` |

The hero eyebrow and sub-copy text are pinned verbatim (sub-copy prefix) by the
"opens with the research hero copy" test in `HomePage.test.tsx`.

The headline was rewritten on 22/12/2026 (owner: the old "From paired measurements to a
defensible model. automatically." read vague and unrelated to what the app does). It now
says the product's job in the lab's own words — "One dataset in. Every curve fitted and
ranked. The best fit, proven." — and is pinned by the headline test, which matches
/best fit, proven/i. The eyebrow and the lede are unchanged. The showcase captions were
rewritten the same day to say what each figure shows for the reader, not what the
module behind it is called; the slide claims and their backing are unchanged.

## Trust strip

Pinned by the "keeps the trust strip pills and stats" test in `HomePage.test.tsx`.

| Claim | Backing |
|---|---|
| "NIST StRD reference sets" | As hero above |
| "~200 models" | The catalogue in `packages/model_library/src/curvestudio_models/` (`generated.py` plus `families/`). **Not yet pinned:** the count is pinned against the real catalogue by a test in `apps/web/src/api` that lands with Task 3 |
| "AICc / BIC ranking" | `packages/core/src/curvestudio/discovery/ranking.py` |
| "Confidence & prediction bands" | `packages/core/src/curvestudio/statistics/bands.py` |
| "AGPL-3.0" | `LICENSE` at the repository root |
| "Offline desktop app" | `apps/desktop/src/curvestudio_desktop/` (PySide6 app; the `curvestudio-core` engine runs in process, no server round trip) |
| "174 candidates ranked in one run" | `packages/core/src/curvestudio/discovery/candidates.py` (`enumerate_candidates`) feeding `engine.py`. **Not yet pinned:** the exact candidate count for the default plan is pinned by the same Task 3 test as the model count |
| "~200 models in the library" | As "~200 models" above |
| "6 export formats" | CSV and JSON: `apps/web/src/workspace/results/PredictTab.tsx` and the autofit panel, served by `apps/api/src/curvestudio_api/export.py`. PDF report: `apps/web/src/lib/report/export.ts`. PNG plot: `apps/web/src/components/PlotChart.tsx` (`downloadPlotPng`). XLSX report: `packages/reporting/src/curvestudio_reporting/xlsx_report.py` (desktop today). SVG plot: `packages/plotting/src/curvestudio_plotting/figures.py` (desktop today). **Timing note:** the web app gains the server-side XLSX report and SVG plot in Task 3, and Task 3 also lands the test that pins this count. Until then the count is six on the desktop and four live formats on the web |

## Hero stat cards

The four cards under the lede carry `174`, `~200`, `29` and `6`. They are the same four
numbers the trust strip carried before the redesign moved them into the hero, so the
backing is the trust strip's row for row. `HomePage.test.tsx` matches each of the four
exactly once inside `.hp-trust`, so no other element on the page may print them bare —
the showcase chips were changed for this reason.

| Card | Backing |
|---|---|
| 174 — "candidates ranked in one run" | As the trust strip's "174 candidates ranked in one run" above |
| ~200 — "models in the library" | As the trust strip's "~200 models"; the count is pinned by `tests/api/test_api_platform.py::test_catalogue_size_backs_the_home_page_claim` (200 models) |
| 36 — "statistical tools" | As the Statistics section's thirty-six tool count: `packages/core/src/curvestudio/tools/stats/registry.py` |
| 6 — "export formats" | As the trust strip's "6 export formats" above |

The numerals count up as the page is read (`CountUp` in `HomePage.tsx`) and land on those
values. No other number on the page is animated.

## Hero showcase stage

The hero's right column is a rotating stage (`apps/web/src/pages/home/showcase.tsx`): six
slides, two floating chips each, auto-advancing every 6.5 s and pausable. Each slide is a
hand-authored inline SVG — no images, no Plotly, no download — and the stage says so below
the panel: "Figures are an illustrative run, not live data."

The chip **values** are illustrative example runs. The chip **statements** are facts. Only
one chip value is a count of something real.

| Slide | Chip | Status | Backing |
|---|---|---|---|
| 174 models fitted, ranked in one run | "Winner · exponential decay" | illustrative value | `discovery/ranking.py` names a best candidate; the demo run's winner is the exponential decay, the gallery's own first model |
| 174 models fitted, ranked in one run | "Ties · share one rank" | factual | `discovery/ranking.py`: candidates that draw the same curve share a rank |
| The winner, with its uncertainty | "R² (adj.) · 0.9873" | illustrative value | `discovery/ranking.py` reports adjusted R² per candidate |
| The winner, with its uncertainty | "RMSE · 0.0142" | illustrative value | as above |
| What a good R² is hiding | "Shapiro–Wilk p · 0.24" | illustrative value | `diagnostics/hypothesis_tests.py` |
| What a good R² is hiding | "Durbin–Watson · 1.97" | illustrative value | `diagnostics/hypothesis_tests.py` |
| Checked against certified reference data | "Certified datasets · 20" | **factual count** | The repository vendors 20 certified StRD datasets and the harness grades all 20: 5 linear (`tests/data/nist_strd/linear/` — Filip, Norris, Pontius, Wampler1, Wampler4 — graded in `tests/numerical/test_nist_linear.py`), 12 nonlinear (`tests/data/nist_strd/nonlinear/`, the twelve entries of `NIST_EXPRESSIONS` — `tests/numerical/nist_models.py`, graded in `tests/numerical/test_nist_nonlinear.py`) and 3 hard-start problems (`tests/data/nist_strd/nonlinear_hard/` — Bennett5, Rat43, Thurber — graded in `tests/numerical/test_nist_multistart.py`). NIST publishes 27 in total; the repository vendors 20 of them |
| Checked against certified reference data | "Checks run · CI on every push" | factual | `.github/workflows/ci.yml` runs on every push. The push run is `pytest -m "not slow"`, so the problems marked slow (Pontius, Wampler4, Filip and the multistart hard set) are graded in the nightly run, not on the push |
| 200 model forms — or write your own | "Family · power law" | factual | `packages/model_library/src/curvestudio_models/families/power_log.py` |
| 200 model forms — or write your own | "Your own equation · yes" | factual | `packages/core/src/curvestudio/expressions/grammar.py` (named parameters, start values, bounds) |
| One export, everything in it | "Export format · PDF" | factual | `apps/web/src/lib/report/export.ts` |
| One export, everything in it | "Carries · data + fit + stats" | factual | `packages/reporting/src/curvestudio_reporting/`; `apps/api/src/curvestudio_api/export.py` |

The six rotating claim lines under the cards are the slides' claims, one per slide, and
each restates a row already backed above:

| Claim | Backing |
|---|---|
| "Every applicable model is fitted and ranked in one run. The order is the result." | `discovery/engine.py`, `discovery/candidates.py`, `discovery/ranking.py` |
| "Adjusted R², AICc, RMSE and the parameter standard errors travel with the fit." | `discovery/ranking.py`; `fitting/_uncertainty.py`; `statistics/bands.py` |
| "Residual diagnostics that show what a good R² is hiding." | `diagnostics/hypothesis_tests.py`, `diagnostics/residuals.py`, `diagnostics/report.py` |
| "The NIST StRD certified datasets are the regression test behind every release." | `packages/core/src/curvestudio/testing/nist.py`; `tests/numerical/test_nist_*.py` |
| "Your own equation, your own weights, your own bounds." | `expressions/grammar.py`; weighted least squares in `fitting/api.py` (`data.weights`) |
| "One export carries the data, the model and the diagnostics." | `packages/reporting/`; `apps/api/src/curvestudio_api/export.py`; `apps/web/src/lib/report/export.ts` |

## Before and now

The band pairs what a paired-measurement analysis costs when the model choice is a matter
of taste against the same analysis run through CurveStudio. Both columns describe what the
software does, so neither carries a number.

| "Now" | "With CurveStudio" | Backing |
|---|---|---|
| "a spreadsheet of pasted values" | "the pairs uploaded once" | `apps/web/src/workspace/` — the dataset upload and `SpreadsheetPaste.tsx` |
| "a script copied from a forum" | "every applicable form enumerated" | `discovery/candidates.py` (`enumerate_candidates`) |
| "whichever model happened to look best" | "candidates ranked by AICc, then BIC, then cross-validated error" | `discovery/ranking.py` |
| "R² on its own" | "adjusted R², RMSE and confidence intervals side by side" | `discovery/ranking.py`; `fitting/_uncertainty.py` |
| "parameters with no uncertainty" | "parameter standard errors and confidence bands" | `fitting/_uncertainty.py`; `statistics/bands.py` |
| "a reviewer asking how the model was chosen" | "residual tests for normality, autocorrelation and heteroscedasticity" | `diagnostics/hypothesis_tests.py` (Shapiro–Wilk, Anderson–Darling, Durbin–Watson, Ljung–Box, Breusch–Pagan) |
| "the whole analysis redone for the next paper" | "one export carrying the data, the fit and the diagnostics" | `packages/reporting/`; `apps/api/src/curvestudio_api/export.py` |

## Who it is for

No numerical claims. The five cards and their bodies are pinned by the
"renders the who-it-is-for section with exactly five persona cards" test.

| Claim | Backing |
|---|---|
| "Fit sensor, materials and reliability data on your own machine" | The desktop app, `apps/desktop/` (`curvestudio-core` workspace dependency in `apps/desktop/pyproject.toml`) |
| "a high R² is not the end of the argument" | `discovery/ranking.py` reports adjusted R², AICc and BIC per candidate, not R² alone |

## Research requirements

The eight rows are pinned by the "renders the eight research requirements as
two-column rows" test.

| Requirement | Backing |
|---|---|
| Choose a model on evidence | `discovery/ranking.py` (AICc, BIC, adjusted R², cross-validated error as tie-breaker; models that draw the same curve share a rank); candidates from `discovery/candidates.py` |
| Report uncertainty honestly | `fitting/_uncertainty.py` (parameter standard errors, 95 % confidence intervals); `statistics/bands.py` (confidence and prediction bands); `statistics/montecarlo.py` (Monte-Carlo uncertainty propagation, carried as `monte_carlo_band` in the fit bundle — `None` with a reason when it cannot be computed — and reachable from the fit result on the web and desktop surfaces); `statistics/bootstrap.py` (bootstrap is library-only, not claimed) |
| Show that the fit hides nothing | `diagnostics/hypothesis_tests.py` (Shapiro–Wilk, Anderson–Darling, Durbin–Watson, Ljung–Box, Breusch–Pagan); `diagnostics/residuals.py` (leverage and influence, flagged in `diagnostics/report.py`) |
| Trust the arithmetic | `testing/nist.py` against the certified StRD datasets (`tests/numerical/test_nist_*.py`); a fit that does not converge is never ranked as a plausible answer: `discovery/result.py` keeps `not_converged`, `failed`, `timed_out` and `skipped` outcomes out of the ranking and lists them with reasons |
| Use your own equation | `packages/core/src/curvestudio/expressions/grammar.py` (custom models with named parameters, start values and bounds) |
| Account for measurement error | Weighted least squares: `packages/core/src/curvestudio/fitting/api.py` (`data.weights` multiply the squared residuals) |
| Reproduce it next year | Desktop project files: `packages/core/src/curvestudio/project/model.py` and `archive.py` (the `.cstudio` archive carries the datasets, the recorded data operations, the fit configuration, the stored seeds, and a manifest with `app_version` and `versions`). The row says "Desktop project files" for exactly this reason |
| Publish and archive | Reports: `packages/reporting/src/curvestudio_reporting/` (`csv_report.py`, `json_report.py`, `xlsx_report.py`, `pdf_report.py`); plots: `packages/plotting/src/curvestudio_plotting/figures.py` and `apps/web/src/lib/report/export.ts`. **Timing note:** XLSX and SVG are live on the web from Task 3, as above |

## Use cases

Each discipline is pinned by the "replaces the concrete use cases with the seven
research ones" test; each maps to families that exist in the catalogue today.

| Use case | Backing |
|---|---|
| Reaction kinetics | `packages/model_library/src/curvestudio_models/families/kinetics.py` |
| Enzyme kinetics | `families/saturation.py` (the Michaelis–Menten family; the equation grid on the page shows `y = Vmax·S/(Km+S)`) |
| Growth curves | `families/growth.py` |
| Calibration and drift | Straight-line and polynomial fits: `packages/core/src/curvestudio/fitting/linear.py` (`fit_polynomial`) plus the generated linear-in-x families in `generated.py` |
| Spectra and chromatograms | `families/peaks.py` plus the generated `gauss_sum` sum-of-peaks models (`generated.py`) |
| Dose–response | `families/dose_response.py`, `families/sigmoid.py` |
| Teaching-lab physics | `families/physics.py`, `families/exponential.py`, `families/harmonic.py` (`harmonic_damped_sine` for damped oscillations) |

## Model gallery and statistics sections

| Claim | Backing |
|---|---|
| "The values below are illustrative runs, not live data" | True by construction: the gallery is hand-authored deterministic SVG (`FIT_MODELS` in `HomePage.tsx`), no engine in the browser; the "renders the six reproducible-fit chips" test pins the chips, equations and curve geometry |
| Equations shown are real library forms | Exponential and logistic families, Michaelis–Menten (`saturation.py`), Gaussian (`peaks.py`), power law (`power_log.py`), quadratic (`fitting/linear.py`) |
| The fit-statistics table and ΔAICc chart are an example, explained as such | Same illustrative construction; the "renders the five-model AICc comparison" test pins the bars |
| "174 candidates ranked in one run. AICc sets the order, not a hunch." | As trust strip above |
| "The export keeps the full ranking" | `apps/api/src/curvestudio_api/export.py` (`autofit_csv`) |

## Statistics

The section `#statistics` (the fit audit, the methods text and the list of the thirty-six
statistical tools) is pinned by the "renders the Statistics section with its three sentences
and the record of the check" and "lists the thirty-six statistical tools by family" tests in
`HomePage.test.tsx`. The test "claims no absence in the Statistics section" asserts that the
section, and the page's source, say none of "nowhere else", "unique" or "only tool".

| Claim | Backing |
|---|---|
| "After every fit, a fit audit checks the evidence for you: each check gets a verdict, the numbers behind it and what to do next." | `packages/core/src/curvestudio/tools/audit.py` (`audit_fit` runs `CHECKS` in a fixed order and returns each with its verdict, the statistic and threshold it turned on, its evidence and its next step); `GET /fits/{fit_id}/audit` in `apps/api/src/curvestudio_api/routers/fits.py`; the cross-validation check the Fit audit tab can queue is `POST /fits/{fit_id}/audit/cross-validation` in the same router |
| "A methods text writes the fit up for you: the model, the estimator, the estimates with their standard errors and the citations, as plain text, Markdown or LaTeX." | `packages/core/src/curvestudio/tools/methods.py` (`methods_text` and `all_methods_texts`: the paragraph, the equation, the table and the citations, in the three styles); `GET /fits/{fit_id}/methods` in the same router |
| "We looked for these two in the public documentation of CurveExpert and CurveExpert Pro, Origin, GraphPad Prism, LabPlot, SciDAVis, QtiPlot, jamovi and JASP in November 2026, and did not find either offered in its own right; those tools offer residual plots and tests, rankings, pairwise comparisons and equation export." | `docs/prior-art.md`, checked on 2026-11-24. No cell of its summary reads "Has" for fit audit or methods text in any of the nine products, and its "What this check supports" section names the nearest neighbours the last clause lists |
| "How we checked" (the link) | `docs/prior-art.md` on the repository's `main` branch, under the repository address the footer's "CurveStudio source" link uses |
| "Thirty-six statistical tools, from summarising the columns of a dataset to planning the sample a study needs, compare means and ranks, trace relationships, count associations, compare two methods, check a score's discrimination, a scale's consistency and a process's stability, combine the effects of several studies, weigh a hypothesis against its alternative under a stated prior, and model grouped or time-to-event data — in the web app, the desktop app and the command line." | `packages/core/src/curvestudio/tools/stats/registry.py` (`FAMILIES` names the eleven families in the order the page lists them; each registered tool carries its title, and every tool but sample size and power declares `needs_data=True`). The web runs them in `apps/web/src/workspace/stats/StatsPanel.tsx` and keeps every result in `StatsHistory.tsx`; the desktop has a Statistics page in `apps/desktop/src/curvestudio_desktop/views/stats_view.py`; the command line is `packages/core/src/curvestudio/cli.py` (`curvestudio stats <tool>`, one subcommand per catalogue tool) |
| The eleven family titles and thirty-six tool titles, in the catalogue's order | `packages/core/src/curvestudio/tools/stats/registry.py` (`FAMILIES`, and each tool spec's `title`); pinned against the page by the "lists the thirty-six statistical tools by family" test in `HomePage.test.tsx` |
| "Three more tools start from a fit: a model discernibility report, an experiment feasibility simulator and a next-measurement advisor — in the web app, the desktop app and the command line." | The three core tools live in `packages/core/src/curvestudio/tools/{discernibility,feasibility,advisor}.py`, start from a fit's More tools tab in both apps, and run as `curvestudio discern`, `curvestudio simulate` and `curvestudio advise`; the help's section 12 explains them. They are deliberately not added to the catalogue list, whose count stays at the catalogue's exact thirty-six. Pinned by the "says three more tools start from a fit, outside the catalogue" test in `HomePage.test.tsx`. No absence claim is made: `docs/prior-art.md` now records the state of the check for the three capabilities and publishes no "available nowhere else" claim |

The tools list names the standard set, not a differentiating capability, so it carries no
prior-art claim: `docs/prior-art.md` covers only the five differentiating capabilities. The
list says what the tools are for and where they run, and says nothing about what other
products offer.

The six tools added in this batch — Principal component analysis, Factor analysis and
Logistic regression under Relationships between columns, and Receiver operating
characteristic curve, Reliability (Cronbach's alpha) and Control chart and process
capability under the new Measurement and classification family — are listed as capabilities
with no absence claim. `docs/prior-art.md` has no row for any of the six, and none was added:
the check there holds a claim the page makes, not a tool the page lists.

The four tools added in this batch — Linear mixed model and Survival analysis under the new
Advanced models family, Meta-analysis under the new Evidence synthesis family, and Bayesian
test under the new Bayesian tests family — are likewise listed as capabilities with no absence
claim. `docs/prior-art.md` has no row for any of the four, and none was added.

The third sentence is worded as found, never as proof, because the record says its check is
incomplete in four places:

- LabPlot: an earlier handbook page describing the fit dialog (its residuals tab and parameter
  confidence intervals) could not be reached; the old address redirects to the home page.
- SciDAVis: its results log is documented only by a screenshot.
- Origin: no version stated on the help pages read.
- QtiPlot: no version stated.

Before the sentence is changed, re-read `docs/prior-art.md`: its date is the date of the
check it records, and a later capability repeats the check for itself first.

## Desktop and web

| Claim | Backing |
|---|---|
| "Runs completely offline" | `apps/desktop/` runs locally against the in-process engine |
| "Same fitting engine" | Both apps depend on `curvestudio-core` (`apps/api/pyproject.toml`, `apps/desktop/pyproject.toml`) |
| "Your data stays in your account", "Nothing is sold or shared for advertising" | The privacy policy on `/about` (`AboutPage.tsx`, "Privacy and fair-use policy"); `apps/web` ships no third-party analytics or advertising scripts |

## More from ConcreteInfo

| Claim | Backing |
|---|---|
| The five entries, their summaries and links | `apps/web/src/content/other-projects.json`, which `src/content/other-projects.test.ts` pins byte-identical to the canonical `docs/other-projects.json`; rendering (open-source group first) pinned by the "renders the More from ConcreteInfo section" test |

## Source and releases

The band `#github` (between the ConcreteInfo projects and the FAQ) is pinned by the
"links the repository, its releases and its issue tracker from the GitHub band",
"lists every asset of the advertised release and links its download" and "advertises the
release the web app is versioned as, with matching file names" tests in
`apps/web/src/pages/HomePage.test.tsx`. The header's GitHub mark links the same
repository.

| Claim | Backing |
|---|---|
| "The source is open", "public", "licensed AGPL-3.0" | `LICENSE` at the repository root (AGPL-3.0); the repository is public at `REPO_URL` |
| The repository, releases and issue-tracker addresses | The repository's own address: `https://github.com/amitwh/ConcreteInfo_CurveStudio`, `/releases` and `/issues` on it |
| The repository card's contents list ("packages/core", "packages/model_library", "packages/reporting, packages/plotting", "apps/web, apps/api, apps/desktop", "tests/") | `REPO_CONTENTS` in `apps/web/src/content/homepage.ts`; each path is a directory of the repository tree |
| The repository's quick facts: "Written in — Python and TypeScript", "Licence — AGPL-3.0", "Issues — Open, on GitHub", "Clone it with — git clone <repo>.git" | `REPO_FACTS` in `apps/web/src/content/homepage.ts`; the languages are the repository's own (`packages/core` and `packages/model_library` in Python, `apps/web` in TypeScript), the licence is `LICENSE` at the repository root, the issue tracker is open on the repository, and the clone address is the repository's HTTPS address |
| "Every release carries the desktop builds for Windows and Linux" | `apps/desktop/README.md` (the standalone builds attached to every GitHub Release); `apps/desktop/packaging/build.py` (the release chain builds the tarball, zip, `.deb` and AppImage) |
| The five asset file names and their download addresses | The v1.14.0 release's assets; the naming is defined in `apps/desktop/packaging/build.py` and `apps/desktop/README.md`, and the addresses in `apps/web/src/content/homepage.ts` (`releaseAssetUrl`) |
| "The desktop app needs no account and runs fully offline" | `apps/desktop/README.md`, "Works fully offline, no account needed." (the one anonymous install record is disclosed there) |
| "Each SHA256SUMS file lists the checksum of every build for its platform" | `apps/desktop/README.md`, "Verify a download against the matching `SHA256SUMS-<os>-<arch>` file"; `apps/desktop/packaging/build.py` (`sums` step) |
| The advertised tag and release date | The v1.14.0 release on GitHub (published 13 December 2026); the tag is pinned to `apps/web/package.json`'s version by the version test, so a version bump cannot leave the page advertising a stale release |

## FAQ

| Claim | Backing |
|---|---|
| "Export the numbers as CSV, JSON, XLSX or PDF and the plots as PNG, SVG or PDF" | As "Publish and archive" above, with the same Task 3 timing note for web XLSX/SVG |
| "A desktop project file records the full analysis" | `packages/core/src/curvestudio/project/model.py` and `archive.py` |
| "Around 200 forms" | As trust strip above (Task 3 pin test_api_platform.py::test_catalogue_size_backs_the_home_page_claim (200 models)) |
| "The desktop app runs fully offline" | As "Runs completely offline" above |
| "CurveStudio is AGPL-3.0 open source" | `LICENSE` at the repository root |

## Footer

| Claim | Backing |
|---|---|
| Contact `mailto:amit@concreteinfo.in` | Owner-provided address; nothing to test beyond the link itself (pinned by the footer test) |
| Privacy `/about` | `/about` renders the privacy policy (`AboutPage.tsx`, "Privacy and fair-use policy" section). **Note:** that section has no HTML anchor yet, so the link opens the page rather than the section; add an `id` there to deep-link |
| "Terms" | **Removed.** The link pointed at the AGPL-3.0 licence text while calling itself "Terms", and the same address now sits in the Open source column under its honest name, "Licence (AGPL-3.0)". The footer test now pins that link instead |
| Downloads column: the five desktop builds | `LATEST_RELEASE.assets` (the v1.14.0 release), filtered to the builds and addressed through `releaseAssetUrl`; the file names are backed as "The five asset file names" above |
| "Release v1.14.0" and "All releases" | `LATEST_RELEASE.url` and `RELEASES_URL` |
| "Version v1.14.0 · released 13 December 2026" | `LATEST_RELEASE` in `apps/web/src/content/homepage.ts`; the tag is pinned to `apps/web/package.json` by the version test and the date is the GitHub release's |
| Social row (GitHub, LinkedIn) | `REPO_URL` and `https://in.linkedin.com/company/concreteinfo` (the company page `AppFooter.tsx` links) |
| "Back to top" | In-page anchor to `<main id="top">` in `HomePage.tsx` |
| Open source column | CurveStudio source (`REPO_URL`), issue tracker (`ISSUES_URL`), licence (`LICENCE_URL`) and the `open-source` entries of `other-projects.json`, pinned by the two footer tests in `HomePage.test.tsx` |

## Costs and pricing

The pricing is an owner statement, recorded here once; every surface that prints it — the
FAQ's "Is it free?" answer, the desktop/web split, the closing call to action's note, the
about page, the help's costs subsection and the README — reads it from this record.

| Claim | Backing |
|---|---|
| "The hosted web app is free to use until 26 January 2027; from 27 January 2027 it costs ₹99 a month to cover hosting" | `owner: web app free until 26/01/2027, then ₹99/month to cover server hosting costs (22/12/2026)` |
| "The desktop app is free, and it stays free" / "Free, permanently" | The desktop About dialog, `apps/desktop/src/curvestudio_desktop/views/dialogs.py` ("use it at no cost … the desktop app stays free"); no licensing or billing code is wired into the desktop app (the vendored `licensing/` packages have no importers yet) |
| "Self-host it under the same licence and the fee never applies" | `README.md`, "Free, and self-hostable": billing is off by default, a self-hosted install has no limits and never contacts a payment provider |
| "Your datasets stay in your account either way, and they are not sold or shared for advertising" | As the desktop/web split's row above |
| Enforcement note | The copy states the price and the enforcement now exists: Razorpay subscriptions (`apps/api/src/curvestudio_api/modules/billing/`, 22/12/2026) refuse any sale before 27 January 2027 IST (`CURVESTUDIO_BILLING_ENABLED_AT`) and while unconfigured (`BILLING_OFF`). The fee takes effect when the Razorpay keys and plan id are set in the deployment's environment; until then the subscription page renders its quiet state |

## Claims that are not yet fully backed

- "174 candidates" is the gallery demo run's candidate count and has no pinning test.
- The Privacy footer link targets the page, not a section anchor, because `/about`
  has no anchor on its privacy section yet.
