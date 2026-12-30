# CurveStudio

**Free and open-source curve fitting and statistics for research. An alternative to CurveExpert.**

[![CI](https://github.com/amitwh/ConcreteInfo_CurveStudio/actions/workflows/ci.yml/badge.svg)](https://github.com/amitwh/ConcreteInfo_CurveStudio/actions/workflows/ci.yml)
[![Licence: AGPL v3+](https://img.shields.io/badge/licence-AGPL--3.0--or--later-blue.svg)](LICENSE)

CurveStudio fits mathematical models to experimental data, ranks every applicable candidate on the evidence, and reports the statistics you need to defend the result. Alongside the fitting engine sits a catalogue of 36 statistical tools, so one program covers the analysis most labs and research groups do daily. It is built for researchers, laboratory analysts, engineers, lecturers and students.

| | |
|---|---|
| [![Home page](docs/screenshots/home-hero.png)](docs/screenshots/home-hero.png) | [![Model gallery](docs/screenshots/home-model-gallery.png)](docs/screenshots/home-model-gallery.png) |
| [![Statistical tools](docs/screenshots/home-statistics.png)](docs/screenshots/home-statistics.png) | [![Source and releases](docs/screenshots/home-source-and-releases.png)](docs/screenshots/home-source-and-releases.png) |

The full home page, end to end: [![Full page](docs/screenshots/home-full.png)](docs/screenshots/home-full.png)

> [!NOTE]
> **Current release: v1.16.0 (31 December 2026).** The web app is live at **https://curvestudio.concreteinfo.online** (the concreteinfo.cloud address answers too) and the desktop builds are on the [releases page](https://github.com/amitwh/ConcreteInfo_CurveStudio/releases). Auto-fit, the 200-model catalogue, custom equations, e-mail and social sign-in, 36 statistical tools, fit audit, methods text, `.cstudio` projects and CSV/JSON/XLSX/PDF reports are implemented and tested. The software has not yet been used for real analyses by many people, so check important results independently.
>
> **Numerical validation:** nonlinear single-start fits against the 12 NIST problems converge correctly on 23 of 24 starts (the other, MGH09 start 1, reports NOT_CONVERGED rather than a wrong answer), with zero wrong-but-CONVERGED results; linear problems pass 5/5; every library model recovers its own parameters from noiseless data. Full tables: [`tests/numerical/VALIDATION.md`](tests/numerical/VALIDATION.md), [`tests/numerical/LIBRARY.md`](tests/numerical/LIBRARY.md) and [`tests/numerical/AUTOFIT.md`](tests/numerical/AUTOFIT.md).

## What it does

- **Auto-fit.** One click fits every applicable model and lists the converged fits from best to worst, each with its equation (fitted numbers substituted), R², adjusted R², RMSE, AICc, BIC and cross-validation error. You choose the ordering: the recommended "Best overall" (which guards against overfitting) or plain R².
- **Honest fitting.** A fit that does not converge is reported as failed, never replaced by a plausible-looking result. Results are checked against NIST certified reference datasets.
- **A 200-model catalogue.** 159 curated models across 12 families (kinetics, growth, dose–response, peaks, binding, physics and more) plus starter and generated forms; a test holds the served catalogue at 200 or more, so the claim cannot silently rot. Type your own equation too: it is parsed into a restricted expression tree, never run through `eval`.
- **36 statistical tools.** From descriptive statistics and distribution analysis through t tests, ANOVA (one-way, two-way, repeated-measures), rank-based comparisons, correlation, regression, PCA, factor analysis, logistic regression and mediation, to Bland–Altman and Passing–Bablok method comparison, ROC curves, reliability, control charts, mixed models, survival analysis, meta-analysis and a Bayesian test — the same catalogue in the web app, the desktop app and the command line.
- **Fit audit and methods text.** After a fit, an audit checks the evidence check by check (the residuals, influential points, the parameters, cross-validation, a simpler model) and gives each check a verdict, the numbers behind it and what to do next. A methods text writes the fit up for a paper: the model, the estimator, the estimates with their standard errors and the citations, as plain text, Markdown or LaTeX.
- **Three tools that start from a fit.** A model discernibility report, an experiment feasibility simulator and a next-measurement advisor (`discern`, `simulate`, `advise`).
- **Full statistics on every fit.** Parameter standard errors and confidence intervals, confidence and prediction bands, Monte-Carlo uncertainty propagation, residual diagnostics and cross-validated error.
- **Reproducible projects.** Portable `.cstudio` files record the original data, every cleaning step, the fit settings, random seeds and software versions.
- **One engine, three surfaces.** A native offline desktop app (Windows and Linux), a browser app and a command line share the same engine and give the same numbers.
- **Exports for every surface.** Fit reports as CSV, JSON, XLSX (with the plot, methods text and audit on a summary sheet) and PDF; statistics results as PDF; plots as PNG, SVG and PDF; the Auto-fit ranking as CSV or JSON. Every PDF carries the standard footer, the report number and the closing disclaimer.

## What exists today

| Area | State |
|---|---|
| Data layer: import (CSV, TSV, Excel, JSON, clipboard), validation, reversible cleaning, `.cstudio` projects | Done |
| Fitting core: linear, polynomial, nonlinear least squares, robust loss, NIST validation | Done |
| Statistics on fits: bands (confidence, prediction, Monte-Carlo), information criteria, diagnostics, cross-validation (bootstrap library only) | Done |
| Model catalogue (200 served), custom equations, Auto-fit engine | Done |
| 36 statistical tools, one catalogue on web, desktop and CLI | Done |
| Fit audit, methods text and cross-validation of a stored fit: core, web, command line, desktop | Done |
| Fit-centric tools: discernibility, feasibility, next-measurement advisor | Done |
| Web app (React) and API (FastAPI) with accounts, jobs, quotas, admin console | Done, live at curvestudio.concreteinfo.online |
| Desktop app (PySide6): Auto-fit-first analysis, Statistics page, fit audit, PDF reports, projects | Done; packaged builds on every release |
| OAuth sign-in (e-mail, Google, Microsoft, LinkedIn) | Done |
| Standard PDF reports: footer, report number, data appendix, disclaimer — fits and statistics results | Done |
| Licensing integration groundwork (vendored, not yet wired into either app) | Landed; no user-facing effect yet |
| Razorpay subscriptions for the hosted web app (₹99/month): subscription page, webhooks,
  plan gating — shipped dormant, opening 27 January 2027 | Done, gated until 27 Jan 2027 |
| Multivariable fitting, optimisation studio | Planned |

## Costs

- **The desktop app is free, and it stays free.** No account, no fee, works fully offline. On first launch and after an upgrade it sends one anonymous install record (version, operating system, package type) so we know how many installations exist; turn it off under Edit → Preferences → Privacy. Nothing else ever leaves your computer.
- **The hosted web app is free to use until 26 January 2027.** From 27 January 2027 it costs ₹99 a month, which covers hosting, paid through Razorpay's checkout (UPI, cards, netbanking). Your datasets stay in your account either way, and they are not sold or shared for advertising.
- **Self-hosting is free** under the same AGPL licence — a one-command Docker Compose stack, see [`deploy/README.md`](deploy/README.md). Billing is off by default, so a self-hosted install has no limits and never contacts a payment provider.

## Architecture

```text
apps/desktop (PySide6)      apps/web (React) ── apps/api (FastAPI)
            \                         |
             +-------- packages/ ----+
   core · model_library · engineering · reporting · plotting
```

The scientific engine in `packages/core` never imports Qt, FastAPI, SQLAlchemy or React. Two independent checks enforce this in CI (an AST test and import-linter), so desktop, web and command line always run identical maths.

Design principles:

- **Core first.** The engine is a plain Python library with a CLI; the apps are thin shells over it.
- **Declarative models.** A model is data (equation, parameters, initial guesses, references), parsed with SymPy into a whitelisted expression with an analytic Jacobian.
- **One catalogue.** The statistical tools are registered once; the web form, the desktop page and the CLI subcommands are all generated from that registry.
- **Immutable data.** Cleaning never edits the original data. It appends operations to a log that can be undone and is fingerprinted with SHA-256.
- **Fail loudly.** Missing values are reported with their row numbers, never silently dropped.

## Use it

- **Web:** open https://curvestudio.concreteinfo.online, create an account (e-mail, Google or Microsoft), upload a CSV/XLSX; Auto-fit starts by itself and ranks every applicable model. Choose *Manual fit* only if you want to pick a model yourself.
- **Desktop:** `uv run curvestudio-desktop` from a checkout, or download a packaged build from the [releases page](https://github.com/amitwh/ConcreteInfo_CurveStudio/releases) (see [`apps/desktop/README.md`](apps/desktop/README.md)).
- **Command line:** the commands below.

## Auto-fit quickstart

`curvestudio autofit` fits every model the data can support and lists the converged fits from best to worst, each with its fitted equation, R², adjusted R², RMSE, AICc, BIC and cross-validation RMSE:

```bash
uv run curvestudio autofit examples/decay.csv --x x --y y --top 5
uv run curvestudio autofit examples/decay.csv --x x --y y --rank-by r2   # plain R², with the overfitting warning
uv run curvestudio autofit examples/decay.csv --x x --y y --json > result.json
```

```text
Ranked by: best overall (lowest AICc first; models within 2 AICc are ordered by cross-validation, then fewer parameters)
Rank  Model                   R²   Adj. R²       RMSE      AICc       BIC    CV-RMSE  k
   1  exp_decay_offset  0.996672  0.996603  0.0751714  -509.176  -499.176  0.0772958  3
      y = 5.00294*exp(-0.386077*x)+1.95385
```

The table is followed by the candidates that were skipped (with the reason: for example non-positive x for a power model), did not converge, or fit the data exactly; none of them is ranked or hidden. Rows that draw the same curve share a rank and name each other. Options: `--weights`, `--rank-by {best_overall,r2,adj_r2,rmse,aicc,bic,cv_rmse}`, `--top`, `--workers`, `--n-starts`, `--seed`, `--time-limit`, `--exhaustive`. Exit code 0 means the run completed, 1 that it could not run (for example `TOO_FEW_POINTS`). `curvestudio fit` remains for fitting one chosen model. Measured run times and the known-truth gate are in [`tests/numerical/AUTOFIT.md`](tests/numerical/AUTOFIT.md).

Other commands: `curvestudio models` lists the catalogue, `curvestudio stats --list` lists the statistical tools (one subcommand per tool), and `curvestudio audit`, `methods`, `discern`, `simulate` and `advise` run the fit audit, the methods text and the three fit-centric tools. `curvestudio --help` documents every option.

## Quickstart (for contributors)

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:amitwh/ConcreteInfo_CurveStudio.git
cd ConcreteInfo_CurveStudio
uv sync
uv run pytest -m "not slow"
uv run ruff check .
uv run ruff format --check .
uv run mypy packages/core/src
uv run lint-imports
```

The web app lives in `apps/web` (React + TypeScript + Vitest): `npm install && npm test`.

## Configuration

The web app is configured entirely through `CURVESTUDIO_*` environment variables, documented in [`apps/api/.env.example`](apps/api/.env.example) and [`deploy/.env.example`](deploy/.env.example). The desktop app and the command line need no configuration.

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, the licence of contributions and the model-contribution rules (every model needs its equation, parameter definitions, references, tests and stated assumptions). Community expectations are in [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and security reports follow [SECURITY.md](SECURITY.md).

## Licence

Licensed under the GNU Affero General Public License v3.0 or later (AGPL-3.0-or-later). See [LICENSE](LICENSE). In short: you may use, study, change and share CurveStudio freely, and if you run a modified version as a network service you must offer its source to the users of that service.
