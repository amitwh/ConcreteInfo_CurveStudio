# Changelog

All notable changes are listed here. Dates are IST. Format: [Keep a Changelog](https://keepachangelog.com/); versions follow [SemVer](https://semver.org/).

## [Unreleased]

## [1.16.0] - 2026-12-31

### Added
- **Monte-Carlo uncertainty band on every fit.** The fit bundle carries a pointwise
  Monte-Carlo band (5000 draws from the fit covariance, deterministic seed, Student-t scaled)
  beside the delta-method confidence and prediction bands; the web chart gains a "Monte Carlo
  band" toggle and the desktop plot draws it as a translucent band. The home page and README
  claim for uncertainty propagation is restored.
- **Desktop data transforms.** Data → Transform dataset applies the core's reversible
  operations (log, log10, sqrt, reciprocal, square, affine, exclude rows, rename) as recorded
  project steps with undo/redo, validation messages for domain refusals, and fitting follows
  the transformed column.
- **Desktop Help → Check for updates.** A manual opt-in check against the GitHub latest
  release, comparing versions and offering the release page; friendly offline handling.
- **`erfcx` in the custom-equation language** (SymPy function, derivative, SciPy evaluation);
  the EMG peak model is now written in the stable `erfcx` form, finite across the left flank
  where the old closed form returned NaN at σ/τ ≥ about 30.
- **Desktop usability:** XLSX sheet selector on import, drag-and-drop import (`.cstudio`
  opens the project; data files go to the importer), CLI/OS "open with" project path plus
  Linux `MimeType` and Windows `.cstudio` association, persisted Auto-fit options, Cancel for
  statistics runs, undo/redo with savepoint dirty tracking, background fit audit, bounded
  table display cache, UI font-size preference, live system theme, accessible names/focus
  styles, dark-theme contrast tokens, crash-log 0600 permissions.
- **Web usability:** public mobile header with theme toggle, dialog focus traps, roving
  tablists, carousel pause and reduced-motion handling, horizontally scrollable admin tables,
  compact mobile chart modebar and 44 px touch targets, pre-paint theme script, PWA
  first-install reload fix, protected deep-link return target, URL secret stripping on
  OAuth/reset/verify, checkout popup handling; error reporting is now opt-in by default and
  masks name-like fields.
- **API:** an active Auto-fit run is reused for a dataset instead of starting a duplicate
  (no double quota); per-account login rate limit; licence activation rate limit.
- **Engineering:** CI security job (`pip-audit`, `npm audit`), Dependabot config, wider mypy
  scope, digest-pinned base images (python, node, postgres, caddy), pinned Inno Setup, desktop
  release build-provenance attestations and pinned `appimagetool`, deploy rollback runbook.

### Security
- OAuth sign-in refuses unverified provider claims when e-mail verification is required
  (Microsoft `common` tenant), for new and already-bound identities; e-mail addresses removed
  from OAuth debug and mailer logs.
- Access tokens are revoked on password reset/change and on sign-out-all through
  `users.tokens_valid_after` (migration 0022); `DELETE /me` requires the current password;
  `sessions/revoke-all` requires the caller's own live refresh token; refresh-token reuse is
  strictly rotated (the 10-second grace removed).
- `X-Forwarded-For` is trusted only from loopback/private peers; child-process secret scrub
  list extended; `Cache-Control: no-store` on authenticated responses; OpenAPI schema is not
  served in production; backup dumps use `umask 077` and atomic replacement.
- Unauthenticated vendored licensing helper routers removed; the vendored SDK client checks
  HTTP status, verifies configured issuer/audience, rejects future signed timestamps, handles
  invalid heartbeats and distinguishes unlicensed from misconfigured errors.

### Fixed
- **Maths audit Critical/Major findings:** ICC(2,1) interval uses McGraw–Wong degrees of
  freedom; Bayesian t test uses a stable non-central-t density and log-space JZS Bayes
  factor (no overflow at n ≥ 345 or overwhelming evidence); anchored `y =` equation prefix;
  complex results return NaN; build-time finite check for custom models; `min`/`max` NaN
  handling; `\ln` in LaTeX; spreadsheet-safe equation display (core and web); weighted
  RMSE/MAE/Residual SE are in y units and the cross-validation verdict is weight-scale
  invariant; polynomial bands and fitted equation evaluated in a centred/scaled basis;
  Ljung–Box p-value from a parametric bootstrap through the hat matrix; PCA sphericity rule
  text, two-column KMO, PAF convergence, rank-based collinearity, kappa interval clipping
  and perfect-agreement handling; logistic covariance scaling, scale-free separation rule,
  Hosmer–Lemeshow tie handling; Satterthwaite mixed-model denominator df; mediation
  bootstrap redraw; model metadata corrections (power-law peak, 5PL label, Haldane,
  Langmuir–Hinshelwood, citations, examples, ack baselines).
- **Catalogue equivalence:** all 28 undeclared duplicate pairs between engineering and
  library models are declared; the duplicate harness now checks generic seeded parameter
  sets over all 199 models including parameter-count neighbours.
- **Silent correctness bugs:** stale fit-panel parameter inputs on model change; duplicate
  statistics plots and wrong PDF plot capture; auto-fit/manual polling and quota loss across
  workspace remounts; auto-fit validation errors surfaced; dataset delete/retry/failure-reason
  dead ends; desktop undo refresh, Auto-fit failure race, `_xy_for` dataset mix-up, malformed
  stat-config crash, Save As off the GUI thread; fit-audit exact-fit residual panel, profile
  likelihood noiseless data, case-bootstrap degenerate replicates.
- **Claims and docs:** unreachable bootstrap/Monte-Carlo claim removed then accurately restored
  for the wired Monte-Carlo band; model/plot-export wording corrected; OAuth providers list;
  version strings, migration head, `LICENSING.md`, About browser-state copy and help wording
  aligned.

## [1.15.0] - 2026-12-22

### Added
- **The Razorpay subscription backend for the hosted plan.** A signed-in account can start a
  ₹99/month subscription (`POST /billing/subscribe`) through Razorpay's hosted subscription
  page — the API returns the page's `short_url`, and the account moves to the new seeded
  `hosted` plan (200 datasets, 500 MB, 2000 fits, 100 Auto-fits a day) only when Razorpay's
  `subscription.activated`/`subscription.charged` webhook confirms the money. Cancellation
  (`POST /billing/subscription/cancel`) is at the cycle's end and the plan override falls
  away when the `subscription.cancelled` webhook arrives; a housekeeping pass lapses
  subscriptions whose paid cycle ended more than three days ago without a renewing webhook
  (Razorpay retries failed charges for a while first). Webhook deliveries are verified with
  HMAC-SHA256 over the raw body (`X-Razorpay-Signature`), de-duplicated on Razorpay's
  per-event id (`X-Razorpay-Event-Id`, stored uniquely in the new `billing_events` table),
  and answered 200 even when they name a subscription this server has never seen. The new
  `subscriptions` table mirrors Razorpay's status per account; the whole connector is gated
  by `CURVESTUDIO_BILLING_ENABLED_AT` (default 27 January 2027 IST) and stays off until all
  four `CURVESTUDIO_RAZORPAY_*` key values are configured — the `billing_enabled` switch is
  untouched by it. New settings: `CURVESTUDIO_RAZORPAY_KEY_ID`, `CURVESTUDIO_RAZORPAY_KEY_SECRET`,
  `CURVESTUDIO_RAZORPAY_WEBHOOK_SECRET`, `CURVESTUDIO_RAZORPAY_PLAN_ID`,
  `CURVESTUDIO_RAZORPAY_URL` (API base), `CURVESTUDIO_RAZORPAY_TOTAL_CYCLES` (12 by default;
  Razorpay allows at most 1,200 monthly cycles), `CURVESTUDIO_BILLING_ENABLED_AT`, plus
  migration 0020.
- **The web subscription page** (`/subscribe`, opened from the profile): the plan, its
  price, the opening date and the account's subscription, with checkout handed to
  Razorpay's hosted page in a new tab. Every state comes from `GET /billing/status`;
  the page renders its "opens on 27 January 2027" state and a disabled button until the
  gate opens, with no update or redeploy needed on the day.
- **The home page brochure, redesigned**: a balanced cover (clean headline breaks, the
  proof numbers in a tinted panel, a contact band), the CurveStudio logo, the contact
  line and the page number in every page's footer, and a labelled contact block on the
  back cover.
- **The frozen desktop selftest now produces and verifies every report** — the fit's
  PDF, XLSX, JSON, CSV (its three tables) and a statistics result's standard PDF, with
  magic bytes checked — so a font or template missing from an installer fails the build
  instead of a user's export.
- **The licensing integration package** (both apps, vendored and deliberately unwired;
  nothing imports it yet) and its build documentation.
### Added
- **The feedback backend** (`POST /api/v1/feedback`): users of the web and desktop apps can
  say what works, what is incorrect and what is missing — anonymous or signed in (an
  optional bearer token attaches the account; the new `OptionalUser` dependency refuses a
  presented-but-invalid token like every other endpoint). The body carries a `category`
  (`works`/`incorrect`/`missing`/`other`), a message of 1–4,000 characters, and optionally a
  contact address, a name and the page the feedback came from. Rows land in the new
  `feedback` table (migration 0021): `user_id` deletes as SET NULL so the messages survive
  account deletion, and the client address is stored only as a SHA-256 digest — never raw.
  Throttling is five messages an hour per account (per address when anonymous), counted from
  the table itself so the limit holds across every API worker; a throttled post answers
  429 `RATE_LIMITED`, an invalid one 422. After the row commits, a background task e-mails
  the owner's address the digest (category, page, submitter, account, IST timestamp, and the
  message verbatim) with the submitter's address on `Reply-To` — `mailer.send_email` takes a
  backward-compatible optional `reply_to` argument for it — and a failed send is only a
  logged warning: the row stays and the endpoint still answers `{"received": true}`. The
  audit line records the category, the message's length and whether a reply address was
  given — never the message or the address itself.

### Fixed
- **/profile, the results audit and the fit audit crashed in the browser since
  v1.14.0** — a refactor on 13 December moved the root `QueryClientProvider` into the
  admin console on the premise that only it reads TanStack Query; the provider is back
  inside the authenticated shell.
- The desktop About dialog stated the web pricing as undecided ("a small subscription
  may be introduced"); it now states the same story as everywhere else: the hosted web
  app is free until 26 January 2027, then ₹99 a month; the desktop stays free.
- CI ran red at HEAD: the vendored licensing packages now pass ruff, the desktop offline
  guard skips that unwired subtree behind a dormancy test, and `deploy/smoke.sh` keeps
  its executable bit.

### Changed
- **The home page hero says what the product does**: "One dataset in. Every curve
  fitted and ranked. The best fit, proven." The showcase captions describe each figure
  in the reader's words and the ranking figure spells its model names out fully.
- **The primary address is `curvestudio.concreteinfo.online`** (the app answers on both
  domains; the zone serves `.online` through a Cloudflare Tunnel). The canonical link,
  the README and the retired-domain redirect now name `.online` first.
- The inbuilt help grew to 26 sections — a command-line section, accounts and sign-in,
  the web result history, the profile page, the admin console and the costs — and the
  README carries screenshots, the statistical-tools catalogue and the costs.

## [1.14.0] - 2026-12-13

### Security
- **Social sign-in binds to the provider's immutable subject, never the e-mail.** A
  Microsoft token from any tenant could previously carry a victim's address and be signed
  in as that account (the nOAuth takeover class); the identity table now records
  `(provider, subject)` and signs a person in by it, a Microsoft address from the
  unpinned "common" tenant is refused with `email_in_use`, only a verified address from a
  trusted provider may link an existing account once (and is audited as a link), and an
  unverified claim no longer marks the account verified.
- **A job's stored result now honours the same limits as the synchronous route**: a
  fit-tool result over the 2 MB cap is refused, and every stored fit, Auto-fit run and
  statistical result counts against the bytes quota.
- **The statistics history listing reads summary columns only** (the result body is
  deferred) and is bounded, so it cannot materialise hundreds of stored results.
- **The Auto-fit daily limit is checked before the dataset payload is decoded**, and
  repeated dataset-detail requests reuse the sampled points instead of re-decoding.
- **Concurrent refreshes from two tabs are serialised** with the Web Locks API, and a
  replay within ten seconds of its rotation no longer revokes the successor token.
- **The self-hosting template and smoke test work as written**: `CURVESTUDIO_APP_URL`,
  SMTP, admin e-mails and the Microsoft tenant are documented, and the smoke test's delete
  sends the confirmation the route requires.

### Fixed
- **The web and the desktop run the same Auto-fit by default**: the web request's
  `n_starts` default was 3 against the engine's and the desktop's 8, so the same data could
  settle on different local optima — different parameters, equations and sometimes a
  different winner. The default is now 8 everywhere, the desktop's starts control stops at
  the API's limit, and a test pins the request defaults to the engine's.
- **The desktop keeps a statistics result**: a tool run from the Statistics page is stored
  in the project as a `stat` analysis and comes back on reopen without a re-run; before,
  it was shown and lost.
- **The web Statistics form submits array options**: ROPE bounds, prediction rows,
  predictor/item names and reverse-keyed items were sent as one string and refused by the
  service; they are now parsed to the arrays the tools take, with a refusal that says how.
- **The mixed model no longer claims Satterthwaite's approximation**: its two-case degrees
  of freedom are described as such, with their limit.
- **The log-rank test refuses an unidentifiable covariance** instead of reporting a
  pseudo-inverse p-value; the tests say why.
- **One-way ANOVA accepts one constant group**: the classical F test runs, Welch's is
  skipped with a warning, and only an all-constant input is refused.
- **Factor analysis reports an iteration that hit its cap** (principal axis or varimax)
  instead of presenting the loadings as settled.
- **Control-chart capability indices carry a failed stability check** and a warning when
  the chart flags special causes.
- **The Auto-fit row's Actions menu is no longer painted under the sticky header and
  rows**: it renders through a portal on the document body and clamps to the chrome's
  insets, flipping above the trigger near the footer.
- **A tab left open across a deployment recovers itself**: a failed dynamic import reloads
  once (at most once per ten seconds), the service worker updates on visibility change,
  and the offline shell caches the assets its own page references.
- **Run the tool is themed** with the primary button style on the Statistics page.

### Added
- **Equivalence test (TOST)**: asks whether a difference is small enough to call equivalent,
  for one mean against zero, a paired difference, or two independent groups, with Welch's
  standard error for the independent case.
- **Partial and semi-partial correlation** with control columns, and Holm,
  Bonferroni or Benjamini–Hochberg adjustment of the pairwise p-values (the defaults are
  unchanged).
- **McDonald's omega, ICC(2,1), Cohen's kappa, ROC curve comparison (DeLong) and
  mediation analysis** (bootstrap interval for the indirect effect), each reference-tested.
- **Every statistical tool now explains itself**: the catalogue carries a one-sentence
  summary, shown above the form on the desktop and the web, and the controls are grouped
  under Data and Options. The desktop gains a top-level Statistics menu (page and help).
- **Both reports carry the house chrome**: every page of the fit report and the statistics
  report ends with the standard footer — identity, report number, generation time in IST
  and `Page X of Y` above a brand rule — and the report closes with a disclaimer. The fit
  report also gains the appendix of the data points the fit was given, at full precision,
  capped at 200 rows (first and last hundred, with the omitted count stated).
- **Statistics results export as a PDF** on the web and the desktop: the inputs as
  recorded, estimates, hypothesis tests, assumption checks, warnings, tables, the plot as
  drawn, interpretation and methods, in the same report chrome.

### Changed
- **The Windows desktop starts lighter**: no Auto-fit worker is pre-warmed at launch on
  Windows, one elsewhere; the desktop's pool is capped at four workers instead of one per
  core; workers run below normal priority on Windows; the desktop catalogue skips the
  per-model LaTeX compile; the statistics catalogue loads when its page is first opened;
  a failed library load reports itself instead of leaving the window "loading"; the recent
  projects are pruned off the GUI thread; `--startup-timing` writes to a file for windowed
  builds; the frozen selftest fails below 190 catalogue models; and the install record is
  sent five seconds after the window appears.
- **The web app downloads less on every deployment**: React and the router sit in a vendor
  chunk whose address survives a deploy, and TanStack Query moved into the admin-only
  chunk. First-visit JavaScript is 117.3 KB gzip (from 128.2 KB); a returning visit after
  a deployment re-fetches 35 KB instead of 128 KB.

## [1.13.0] - 2026-11-27

### Changed
- **The desktop's model library loads inside its two-second target**: the built model
  catalogue (the descriptors every picker is filled from) is cached per user under a
  fingerprint of the contributing package versions, the `curvestudio.models` entry
  points and their sources, so a repeat start-up serves it from disk and skips the
  plugin registration and the per-model SymPy work entirely. Measured `model_list`
  start-up mark: ~4.6 s before, ~1.8 s after (median of 3, source run); any mismatch,
  corruption or plugin failure rebuilds the ordinary way and rewrites the cache. The
  cache lives outside the repository in the per-user cache directory
  (`~/.cache/ConcreteInfo/CurveStudio` on Linux; `CURVESTUDIO_CATALOGUE_CACHE_DIR`
  overrides it), and the first run of a fresh install pays the build once, as before.
- **The web chart stops repainting on Auto-fit progress**: the workspace memoises the
  selected-curve bundle, so the poll ticks (every 300 ms–1.5 s during a run) no longer
  re-feed `Plotly.react` with identical data; a real change — another ranking row, an
  opened row, a manual fit — still replots. Dataset detail and fits-history requests
  also start together instead of the fits list waiting behind the larger detail fetch.
- **Workspace tab switches are instant**: the workspace's GET answers (dataset list,
  model catalogue, dataset details, fits histories) are cached across the remount each
  switch performs — metadata revalidates after 30 s in the background, details and fits
  hold until a mutation (upload, delete, a finished fit or Auto-fit, fit delete) or a
  session boundary invalidates them, and at most three datasets keep their (potentially
  tens-of-MB) details cached.
- **`GET /models` enumerates the catalogue once per process** instead of per request
  (152 ms median, 2.3 s cold, on every workspace mount before).
- **The desktop plot handles large datasets**: line curves downsample per item, the
  scatter draws an unsorted-safe min/max envelope above 20 000 points (with an honest
  "showing X of N points" readout, and log axes refused while decimated), and data/fit
  updates reuse their plot items instead of rebuilding them — `set_data` on 100 000
  points fell from ~442 ms to ~37 ms and a full repaint from ~16 ms to ~4 ms.
- **The result tables measure and format once**: column widths are cached and
  invalidated by the table's own content signals (splitter drags re-measure nothing),
  and the data table caches its per-cell `%.10g` strings with a shared highlight brush.
- **The Auto-fit pool prewarms three workers** instead of every core but one — a wide
  idle pool was only a cost (~200 MB per worker, never expiring); a real run still
  scales to full width as its jobs submit.
- **The frozen bundle drops the server and test stacks** the desktop never imports
  (sqlalchemy, psycopg, greenlet, hypothesis — PIL stays: matplotlib needs it), about
  36 MB off the download and less for the frozen importer to scan.

### Fixed
- The lockfile stamps the 1.12.0 workspace versions it should have carried since the
  last release, so plain `uv run` no longer re-locks on every invocation and the core
  package-version test holds at base.
- The core and API packages' hardcoded `__version__` strings had stayed at 0.11.1
  through the 1.12.0 release; both now carry the release version.
- A registry scan that finds no `curvestudio.models` entry points no longer latches the
  plugins-done flag, so a model request made after the visible entry points change (or
  after the catalogue cache defers registration) loads the plugins it needs instead of
  failing with an unknown-model error.

## [1.12.0] - 2026-11-26

### Changed
- **Engine codes reach the user as sentences (item 16)**: one mapping in the core
  package (`curvestudio.messages`) gives every fit status and every error code the API's
  jobs, tools and data layer can fail with — 84 codes — a single plain sentence to act
  on, and a test enumerates the codes from the sources themselves so a new code fails
  the suite until it is sentenced. Both apps show the sentence first and keep the
  server's or engine's own message after it; a bare code no longer reaches the user
  (the web's job status, Auto-fit notice and fit-tools tab; the desktop's validation
  line, status messages and predict errors). The web reads the mapping from a committed
  copy the core's test pins to the source.
- **The web is written and tested at 360, 768 and 1280 px (item 15)**: the ranking
  table, the one surface that could not follow the viewport, now drops the columns a
  narrow one cannot pay for — the fitted equation and the secondary criteria below
  800 px, then R², the status badge and the rank's "same curve" hint below 480 px — so
  rank, model, RMSE and the row menu fit a phone's width (18 px of scroll at 360,
  measured in a browser, against 1062 before). The header and the workspace layout were
  measured at the same three widths and already held; CSS tests now pin each surface at
  each width. The desktop keeps its 980x640 minimum window size, now pinned by a test.
- **Server jobs run in a warm worker pool**: each worker imports the fitting stack once
  and then forks a fresh, throwaway process per job, so a job no longer pays an
  interpreter start-up while its isolation stays exactly per-job — the worker never runs
  job code, the per-job timeout, result cap and kill guarantee are unchanged, and two
  different jobs through one worker are proven byte-identical to fresh processes by
  test. A worker is recycled after `CURVESTUDIO_JOB_WORKER_MAX_JOBS` jobs or above
  `CURVESTUDIO_JOB_WORKER_MEMORY_MB` of its own resident size; upload parsing keeps its
  own fresh, self-capped child.
- **The public surface presents CurveStudio as a scientific, research and statistical
  tool**: the home page states who it is for, carries a research-requirements table,
  links the owner's other open-source projects and commercial software, and drops the
  concrete-industry framing; the README, page metadata and installed-app manifest match.
- **The project list lives in one file** (`docs/other-projects.json`), shared by the
  home page, both About surfaces and the footer, pinned by tests.
- **The canonical address is https://curvestudio.concreteinfo.cloud**: the old addresses
  redirect there (see `deploy/redirect/`), and `apps/api/OAUTH_SETUP.md` gains a Microsoft
  error-code table.
- **The web service keeps a dataset as the whole table that was uploaded**, not only the
  columns used for fitting, so its other columns can be analysed. The privacy notice in
  the web About page, the desktop About dialog and the help say so.

### Added
- **The licence connector (billing groundwork)**: an installation that sells plans
  accepts AppLicense keys on the profile — `POST /api/v1/me/licence` moves the account to
  the plan the key maps to (releasing an existing licence first, audited), `DELETE`
  returns it to `free`, and a housekeeping re-check (at most hourly, daily per licence)
  holds an unreachable portal to a seven-day grace past expiry before lapsing. `/me`
  carries the entitlement (`licence`) and the connector's presence (`billing`), the
  profile shows the licence card (Upgrade link, key activation, release with
  confirmation), and the admin console lists each account's entitlement. The key and
  token never reach a log or an audit row; while `CURVESTUDIO_LICENCE_URL` or
  `CURVESTUDIO_LICENCE_APP_ID` is empty the connector is off and every install keeps
  today's behaviour unchanged.
- **XLSX fit reports and SVG plots on the web**: the fit export route serves
  `format=xlsx` (reporting package, plot sheet included) and the chart panel gains
  SVG beside PNG.
- **Two more example datasets** beside the bundled one: a first-order decay and an
  enzyme-kinetics set.
- **A profile page and an account menu on the web app**: the chip in the header opens a
  menu with Profile and Sign out. `/profile` changes the name and the password (an
  account created with Google or Microsoft sets one by e-mail), shows the plan's limits
  against today's usage, switches the name on PDF reports and error reports, signs out
  every other device, and deletes the account once the part of the e-mail before the `@`
  is typed.
- **A "Prepared by" line on reports**: the desktop's Edit → Preferences (Ctrl+,) stores a
  name and an organisation that PDF reports, exported plots and workbook print headers
  carry; the web PDF report prints the account's name when the profile's switch is on.
  Nothing set, nothing changes.
- **Administrator accounts**: an address listed in `CURVESTUDIO_ADMIN_EMAILS` becomes an
  administrator at its next sign-in, and the change is audited. The API refuses every
  admin route to everyone else. The admin console is open to this role.
- **Anonymous error reports from the web app**: when something goes wrong, the browser can
  send an anonymous report (the error, where it happened, and which browser) so it can be
  fixed, and a failed screen shows a recovery page with a reference. Reports never include
  the account, the projects or the data. On by default; switched off under Profile → Privacy,
  or on the About page when signed out. The API also records its own unhandled exceptions and
  failures in background work, with credentials and e-mail addresses blanked.
- **The administrator API**: what the admin console reads, open to administrators only:
  accounts, desktop installs, error events, the audit trail, system figures, latency per
  route and plan limits. The admin console reads it.
- **The admin console**, at `/admin` for administrators; the account menu gains "Admin
  console" for them. Overview (accounts, active users, desktop installs, open errors, Auto-fit
  runs, and a 90-day chart), Accounts, Installs, Errors, Audit, System (version, uptime, jobs,
  database and latency per route) and Plans with editable limits.
- **The console's Accounts page**: filter by name, plan, role and status; open an account
  for its usage against its plan's limits and its last fifty actions; change its plan or its
  role; deactivate, reactivate or delete it, where deleting asks for the address to be typed.
  An administrator's own account opens only. A plan override is shown whether or not it is
  the plan in force.
- **The console's Errors page**: error events by status and category, each open in full with
  its stack, context and console lines; acknowledge, resolve, ignore or reopen; copy the
  event as a Markdown document. What a visitor typed on the recovery screen is shown as a
  note on the error it belongs to, never as an error type. No event names an account.
- **Desktop install records and a local crash log**: on first launch, and again after an
  upgrade, the desktop app sends one anonymous record (version, operating system, package
  type); switch it off under Edit → Preferences → Privacy. A crash is appended to `crash.log`
  in the app's data folder, rotating at 1 MB, and the crash dialog can open that folder. The
  README, About and help now say exactly this where they said nothing is uploaded. Ships with
  the next desktop build.
- **A fit audit after every fit**: eleven checks of the evidence for a fit, each with a
  verdict (pass, caution, fail, not applicable), the statistic and the threshold it was judged
  by, what it means and what to do next: that the fit converged; the residuals' distribution,
  independence, constant variance and trend; influential points; parameters at a bound or
  poorly determined; points per parameter; the held-out error against what a correct model
  shows; and a simpler model that fits as well. It is the **Fit audit** tab on the web and in
  the desktop app, and `curvestudio audit` on the command line. A verdict is evidence, not
  proof: a caution is a p-value below 0.05 and a fail one below 0.001, so on data that meet
  every assumption few clean fits are flagged. The checks are calibrated on well-behaved
  fits, and each verdict is tested on data built to trigger it.
- **A methods text**: the fit written up for a paper, as plain text, Markdown or LaTeX: the
  model, the estimator, the observations used and those left out, any bounds, the equation
  with each estimate and its standard error, a parameter table with 95 % confidence
  intervals, the software with its version and address, and the model's references. It states
  only what the fit recorded and lists what only the author can write. **Copy methods** on
  the web, **Copy methods text** in the desktop app, `curvestudio methods` on the command line.
- **Cross-validation of a stored fit**: a control in the audit tab runs 5, 10 or
  leave-one-out folds as a job you can cancel, and the audit's held-out-error check is then
  decided. On the web the job uses none of the day's quota and its result is kept with the
  fit; in the desktop app it is a background job whose result is not saved with the project.
  On the command line, `curvestudio audit --cv 5` (or `--cv loo`).
- **Exact Durbin–Watson p-values for the fitted model**, computed from the model's own
  Jacobian for up to 1,000 points and verified against simulation; Ljung–Box is reported
  beside them and does not change the verdict, because on the residuals of a fitted model it
  runs low.
- **PDF and Excel fit reports carry the methods paragraph and the fit audit**, in the
  desktop app's export and the API's workbook export. A report without them is unchanged.
- **API**: `GET /fits/{id}/audit`, `GET /fits/{id}/methods` and
  `POST /fits/{id}/audit/cross-validation` for a signed-in user's own fit; a fit stores its
  cross-validation (schema revision `0012`).
- **The home page has a Statistics section** for the two tools. It says, with the date, that
  they were looked for in the public documentation of nine other products and not found there
  in their own right, and links to the record (`docs/prior-art.md`); it does not claim they
  exist nowhere else.
- **The help has a section on both** (section 11, "Fit audit and methods text"), in the web
  and desktop apps from one source.
- **API**: an upload keeps the other columns of its table. The web service stored only the
  x, y and weight columns, so a tool that reads any column of a dataset (a group label, a
  second measurement, a batch code) had nothing to read there. Both stored parts count
  against the dataset-bytes quota, and `GET /datasets/{id}` answers `table_stored` and
  `table_columns`: every column of the table with its kind (`number` or `text`) and how many
  of its cells are blank. A dataset stored before keeps its slim form, is never migrated and
  says so (`table_stored: false`). Schema revisions `0013` and `0014`.
- **Nineteen statistical tools in seven families**, the same set on the web app, the desktop
  app and the command line: summarise a column (descriptive statistics and distribution
  analysis); compare means (analysis of variance, two-way and repeated-measures analysis of
  variance, and t tests); rank-based comparisons (Kruskal–Wallis, Friedman, Mann–Whitney U,
  Wilcoxon signed-rank and the sign test); relationships (correlation and linear regression);
  counts (contingency table and McNemar's test); method comparison (Bland–Altman, Deming and
  Passing–Bablok); and sample size and power. The web workspace has a Statistics mode that
  keeps every result; the desktop has a Statistics page with the same tools and their plots;
  and `curvestudio stats <tool>` runs any of them from the command line. The help has twenty
  sections.
- **Six more statistical tools in two families**: Principal component analysis, Factor
  analysis and Logistic regression join Relationships between columns, and a new Measurement
  and classification family holds Receiver operating characteristic curve, Reliability
  (Cronbach's alpha) and Control chart and process capability. The home page lists all six,
  the help explains each one and grows a section for the new family, and the same tools run
  on the web app, the desktop app and the command line.
- **Four more statistical tools in three families**: Meta-analysis opens the Evidence synthesis
  family, Bayesian test opens Bayesian tests, and Linear mixed model and Survival analysis open
  Advanced models. The home page lists all four, the help explains each one and grows three
  sections, one for each new family, and the same tools run on the web app, the desktop app
  and the command line.
- **Three tools that start from a fit**: the model discernibility report asks whether the
  leading models can be told apart by these data, the experiment feasibility simulator
  measures parameter recovery, convergence, interval coverage and power for a planned
  design, and the next-measurement advisor recommends where further observations buy the
  most. They open from a fit's **More tools** tab in the web and desktop apps, and run as
  `curvestudio discern`, `curvestudio simulate` and `curvestudio advise`. They are not in
  the Statistics catalogue, because they read a fit rather than a dataset's columns. The
  help explains each one in a new section 12, and the home page names them under the
  statistics section without adding them to the catalogue.

### Fixed
- **The OAuth callback log names the sign-in provider's error code** (Microsoft's AADSTS
  text), so a failed social sign-in says why.
- **Microsoft sign-in requests only the `openid`, `email` and `profile` scopes**: the
  profile read is unaffected and the consent screen is smaller.
- **The register page offers the same Google, Microsoft and LinkedIn buttons as the
  sign-in card**, and links styled as buttons are no longer underlined.
- **A session renewed its access token again after signing in a second time without a
  reload**: a renewal attempted with no stored refresh token left a finished renewal behind,
  and every later one in that tab answered with its result.
- **Signing out while a sign-in renewal was still running left a live session in the
  browser**: the renewal's answer was stored after the sign-out, so the next page load was
  signed in again as that account. A renewal's answer is now adopted only while the session
  that asked for it is still the current one.
- **Deleting a dataset no longer writes its name into the audit trail**: a name is usually a
  file name, which can identify a person, and the trail outlives the account that is erased.

## [0.11.1] - 2026-11-22

### Added
- **A richer public home page**: a “Fits you can reproduce” gallery with six interactive
  curve models (animated draw, equation, R²/RMSE and where each is met), a ΔAICc bar
  chart, scroll reveals and count-up figures (all reduced-motion safe), and a footer with
  the ConcreteInfo logo, the website and the other open-source projects.
- **PDF fit report in the browser** (`@react-pdf/renderer` 4.9.0): PC Power-style A4 report
  with the chart captured at full scale, full-precision statistics, parameters, equation and
  the honest non-convergence banner. Dynamically loaded, so the app bundle is unchanged.
- **Social-login setup guide** (`apps/api/OAUTH_SETUP.md`): console steps for Google,
  Microsoft and LinkedIn, the exact redirect URIs and troubleshooting.

### Changed
- **Every chart carries a very faint “ConcreteInfo CurveStudio” watermark**: web Plotly
  charts (and their PNG exports), the desktop chart (and its PNG/SVG exports) and every
  matplotlib report figure.
- **Reports carry a watermark and a disclaimer**: a faint diagonal watermark plus
  “Results describe agreement with the sample, not compliance or engineering advice —
  verify before use.” on every PDF page, and the same line in the XLSX print footer and
  summary sheet.
- The web CSP now allows WebAssembly and blob workers for the client-side PDF renderer;
  JavaScript `eval` remains blocked.

## [0.11.0] - 2026-11-22

### Added
- **Email verification**: registering sends a branded verification link (24 h, single use)
  and sign-in is refused until the address is verified. Unverified sign-ins offer a resend;
  existing accounts are migrated as verified so nobody is locked out.
- **Password reset by email**: a “forgot password” link sends a one-hour, single-use reset
  link; setting a new password also verifies the address and signs out every other session.
- **Social sign-in**: Google, Microsoft and LinkedIn (OAuth 2.0 + PKCE) are supported and
  appear automatically once their client ID and secret are configured; accounts are matched
  by verified email.
- **Public home page**: a cams2-style landing page at `/` with the feature pillars, the
  four-step workflow, the model library, the statistics that matter, an Auto-fit ranking
  mock, use cases, FAQ and a working sign-in box (plus social buttons). The workspace now
  sits behind sign-in.

### Changed
- Registration no longer signs the user in; the page asks them to check their inbox.
- Anonymous unknown routes redirect to the home page instead of the sign-in form.

### Deployment
- The Hostinger VPS instance (shared Postgres, 2 GiB / 2 vCPU caps) hosts
  **https://curvestudio.concreteinfo.cloud**; the desktop app is unchanged.

## [0.10.8] - 2026-11-22

### Changed
- **Desktop: R² and adjusted R² are shown at full stored precision** (the shortest
  round-tripping form) in the ranking table, the fit summary, the details window and the
  self-test line. A near-perfect fit such as 0.9999999999999999 no longer displays as
  `1.0000`; an exact fit shows `1.0`. Numeric columns size to their values, so a narrow
  dock scrolls instead of rounding. RMSE keeps its four-significant-digit form.
- **Web: the selected dataset card no longer has a coloured bar down its left side**;
  selection is the accent tint plus the accent-tinted border.

### Fixed
- Registering with an email that already has an account now says so and points at sign-in,
  instead of “the account could not be created with these details”.
- A rate-limited sign-in now reports how long to wait (“try again in N s”) instead of
  “try again later”.

## [0.10.7] - 2026-11-22

### Changed
- **The web header follows the PC Power Calculator**: the full CurveStudio lockup sits on
  its own white chip, the sticky bar is translucent with a backdrop blur, and the pill rail
  is right-aligned beside the session controls. The lockup asset is cropped to its artwork,
  so the wordmark fills the chip instead of floating in white margins.
- **The datasets panel is redesigned and collapsible**: a title row with a count chip, a
  compact upload card (drag, choose file or paste a block of cells), compact two-column
  dataset rows with a hover/focus-revealed delete, and a collapse toggle whose state is
  remembered. Collapsing the rail hands its width to the chart.
- **The chart now follows its column**: Plotly resizes with its container rather than only
  on window resize, so collapsing the datasets rail grows the canvas instead of leaving it
  stretched. The Plotly touch toolbar is hidden below 640px, where the app's own Download
  PNG covers the need.

### Fixed
- **Mobile layout**: the header no longer overflows at 320–390px (the avatar chip hides
  below 480px while sign-out stays reachable), and the Help and About overlays fit a
  320px viewport.

## [0.10.6] - 2026-11-22

### Changed
- **The web navbar is one pill rail**, following the PC Power Calculator: the primary
  links sit in a rounded tray and the current page is a raised pill inside it (brand text,
  subtle shadow), with the active workspace keeping its accent-bordered tab below.
- The About page's link to the PC Power Calculator points at its new address,
  https://pcpower.concreteinfo.net/, in both apps.

## [0.10.5] - 2026-11-22

### Added
- **Multiple workspaces in the web app**, in a redesigned header. Each named workspace (the
  tabs under the navbar) remembers its dataset and its Auto-fit/Manual mode; switching tabs
  returns exactly where you were, and the list is stored per account. Double-click a tab to
  rename it, the × closes one (never the last), + starts another. The navbar itself gained a
  brand lockup, pill navigation with a current-page state, an account chip and a PWA install
  button.
- **Help and About open as overlays** in both the signed-in experience and the public pages:
  the workspace stays mounted underneath (a lookup no longer costs a selection, a running
  analysis or unsaved state), and their URLs still work for deep links. Escape, the close
  button or the backdrop returns to the workspace.
- **The web app is installable (PWA)**: a manifest (name, icons, shortcuts, theme colours),
  a service worker that is network-first for navigations and cache-first for hashed assets,
  never caches `/api/`, and an install button that appears only when the browser offers it.
  Offline, the app shell still loads.
- **Mobile layout**: icon-only navigation and a scrolling workspace bar on phones, stacked
  panels, 44 px-class touch targets, 16 px form text (no iOS zoom) and full-height sheets for
  Help/About.
- **Desktop: one window per project.** *File → New project*, *Open project…* and *Open recent*
  now open another window instead of replacing the project on screen (each with its own
  controller, jobs and unsaved-changes prompt); only the first window owns the stored layout.
- **Desktop: a real model picker.** The Manual fit model field is a searchable dropdown —
  type any part of a name, id or category to filter 200 models, or open the list; the value
  is always a catalogue entry (free text cannot become the model) and a chevron marks it as
  a dropdown.

### Fixed
- **Desktop: the model picker could fit a different model from the one it displayed.** The
  catalogue's category separators occupy item positions, so mapping an index into the model
  list silently shifted by the number of separators: the field read "Einstein heat capacity"
  while the form fitted `polynomial` (visible as "polynomial degree" next to that name). Items
  now carry their model id and every lookup goes through it; every catalogue item is checked
  against the model it names in a test.
- Web: a model search filter no longer hides the model that is actually selected, so the
  picker can never look empty while the panel would still fit the previous model.

## [0.10.4] - 2026-11-22

### Fixed
- **The app no longer opens with a panel floating over the workspace.** A panel floated in
  one session was saved as floating and reopened as a stranded window over the middle of the
  chart — usually at a position from a different screen size, which read as "the app opened
  broken". Floating is now a session state: every panel is restored **docked** in its own
  area (the Analysis panel on the right, the data table at the bottom, the project tree on
  the left) and the status bar says so. A closed panel still stays closed, and a docked,
  narrowed arrangement still restores exactly as saved.

### Added
- A GitHub Actions release workflow that builds and publishes every supported platform —
  Linux (`.deb`, `.AppImage`, `.tar.gz`) and Windows (`.zip`, Inno Setup installer when
  available) — on a `v*` tag, with a tag/version check, a fast test gate, checksum
  verification and release notes taken from this file. `workflow_dispatch` builds and
  uploads the artifacts without publishing.

## [0.10.3] - 2026-11-22

### Added
- **The selected model's equation is captioned on the chart**, in both apps. Select a
  ranking row (or fit a model manually) and the plot shows the model's name and its fitted
  equation, in that model's colour, with `x^2` rather than the engine's `x**2`. Long
  equations wrap over a few lines and end with an ellipsis (the complete text stays in the
  details window and the reports); the caption sits clear of the axis labels and never
  leaves the plot.
- **Screenshots in the help**, in both apps: the workspace with the equation caption, the
  spreadsheet paste grid, the Manual fit form and the details window (desktop); the
  workspace and Paste data (web). Each image carries a caption, and the desktop renders
  images from its packaged help folder (no network).
- **About now answers the questions people actually ask.** It lists the other free
  ConcreteInfo projects ([GitHub Desktop for Linux](https://github.com/amitwh/GitHubDesktopLinux),
  [Markdown Converter](https://github.com/amitwh/markdown-converter),
  [PC Power Calculator](https://pcpower.concreteinfo.co.in/)), explains why the desktop app
  is free and AGPL-3.0 (and why that licence: a hosted modification must stay open), and
  states plainly that the web app is free today with a possible small hosting subscription
  later, the desktop staying free. Contact: [www.concreteinfo.in](https://www.concreteinfo.in)
  · amit@concreteinfo.in.
- **A disclaimer and a privacy/fair-use policy**, on the same page in both apps: a fit
  describes agreement with your sample, not physical truth or code compliance; results are
  not engineering advice; the software is provided as-is with the AGPL's warranties
  disclaimed; desktop data never leaves the machine, web data is stored only to provide the
  service (Argon2 password hashes, no third-party analytics, no sale of data), with fair-use
  limits and a contact for access or deletion.

### Changed
- The help's last section is now "About, licence, projects and policy", mirroring the About
  page, and the web help's search also matches screenshot captions.

## [0.10.2] - 2026-11-22

### Added
- **A spreadsheet you can paste into, in both apps.** The desktop's *File → Import from
  clipboard* now opens an editable grid (column letters, row numbers) instead of a text box:
  copy a block of cells in Excel, LibreOffice Calc or Google Sheets and press Ctrl+V — the
  block lands at the focused cell, rows and columns grow to fit, and a paste into an empty
  grid replaces it. Cells stay editable, rows and columns can be added, quoted cells (a
  comma, a tab or a line break inside a value) survive the round trip, and the first row is
  the header. The web sidebar gains **Paste data** with the same grid, and the pasted sheet
  travels through the ordinary upload path (column pickers included) as a `.tsv` file.

### Fixed
- **The model picker no longer shows a half-height line.** An editable combo hosts a real
  text field, and the stylesheet's padding for text fields applied inside that field as well
  — 8 px of a 16 px line stayed visible. The field now draws no padding of its own; the combo
  around it provides the frame and the padding.
- **The panels can be resized again.** The Analysis dock's content demanded 503×546 px, so
  the chart/data-table divider had no travel and a floated panel could not be made smaller.
  The Auto-fit controls sit on two rows, the ranking's minimum is a small usable window
  (three rows; the default split still shows eight or more), the Manual fit form scrolls
  inside the dock instead of pinning its height, and a page that is not on screen no longer
  sets the dock's minimum. At 1280×820 the data table can now be dragged from 220 px to
  about 330 px, and further when the Analysis panel is collapsed or floated.
- **Floating panels move and resize like windows.** A custom title bar replaces the native
  one, so a press on it now asks the platform to start the window move (X11, Wayland and the
  native path) instead of doing nothing; a floating panel keeps its resize edges, and
  double-clicking its title docks it back.
- **View → Panels always returns a panel to its place.** Re-showing a panel re-docks it to
  its home area at its remembered size, even if it had been floated, closed while floating
  or dragged into a neighbour's area; the menu entry mirrors the dock without looping back
  into the layout, which previously re-docked a panel the instant it floated.

## [0.10.1] - 2026-11-22

### Fixed
- **"Open" on a ranked row now shows the curve it opened.** Opening a row loaded the
  full result but left the previous row selected, so the chart drew the opened model in
  the other row's colour at almost the same place — with two good fits the lines nearly
  coincide and the button looked dead. Opening now selects the row, so the chart, its
  rank colour and the ranking highlight all follow the model you opened.
- Clicking the row you just opened no longer throws its result away; only selecting a
  different row goes back to that row's stored curve.

## [0.10.0] - 2026-11-22

### Added
- **Desktop, a real product UI.** The brand theme (Fusion palette and stylesheet generated
  from the same tokens), bundled Inter and JetBrains Mono, dock title bars with collapse,
  float and close (remembered), View → Panels / Theme / Reset layout, and an icon toolbar
  with shortcut tooltips.
- **Details window.** The five-tab report (equation, parameters, statistics, diagnostics,
  predict) opens in one reusable, resizable, non-modal window with its geometry remembered;
  the dock keeps a compact fit summary. Enter, double-click, "Open full results" and Ctrl+D
  all reach it.
- **Help browser (F1).** The same eleven sections the web `/help` page shows, with a section
  index and a filtering search; Help → Keyboard shortcuts opens at that section, and Help →
  About Qt is there too.
- **A proper About.** ConcreteInfo logo on an always-white chip, live runtime versions, the
  website and source links, the licence and the credits.
- **Colour for comparisons.** One categorical palette in `curvestudio_plotting.palette`
  drives the desktop plot, the web chart and the exported figures: rank 1 is the brand
  accent, ranks 2-8 the design-system set, assigned by the row's position so tied ranks stay
  distinguishable. Confidence and prediction bands are neutral greys so a band can never be
  read as another model's curve, and a persisted "Show top 3" toggle overlays the three best
  models in both apps. Ranking rows carry a matching swatch.
- **Web:** a `/help` page with the canonical content, stable anchors and search; `/about`
  gains the logo, the website and the credits; `lucide-react` supplies the interface icons.
- Lucide icons in the desktop app, from the vendored SVG set (ISC).

### Changed
- Equations are shown and copied as `x^2`, never `x**2`: the engine keeps the parseable form
  while the equation tab, details window, ranking, ranking CSV and the XLSX/PDF reports use
  `^` (which Excel also evaluates). The JSON export keeps the stored form.
- The desktop ranking shows Rank, Model, R², adj. R², RMSE and k only, sized from the widest
  rendered value plus the stylesheet's own padding, so no numeric cell elides.
- The desktop's fit summary, ranking and disclosure area share the dock without overlapping a
  neighbouring dock at 1280×720 and above.

### Fixed
- Web chart bands were still filled with the abandoned `#0F6CBD` blue; they are neutral now.
- A near-perfect fit printed as "R² 1" in the metrics strips; it reads "R² 1.0000".
- The desktop analysis dock could be given more height than it had, painting its summary over
  the data-table dock; the ranking's own 275 px floor was the cause.
- The "Order by" control clipped a word; it elides with an ellipsis and keeps the full label
  in its tooltip.

## [0.9.2] - 2026-11-21

### Added
- Debian package (`.deb`) and AppImage desktop builds from the local build driver
  (`build.py deb|appimage|release`), alongside the existing tar.gz/zip archives.
- Brand icons and favicons in the web app, plus the ConcreteInfo mark in the header.

### Changed
- Web UI adopts the ConcreteInfo/cams2 theme: brand orange accent, warm greys, Inter for
  UI text and JetBrains Mono for equations and numbers (both self-hosted; the CSP now
  allows the inlined `data:` font faces).
- The Auto-fit ranking and fit results span the full workspace width instead of the
  middle column, with horizontal scrolling removed at desktop widths.
- The ranking paginates (10/25/50/100 rows per page) instead of rendering 100+ rows in
  one page; metrics are right-aligned, statuses are labelled badges, and row actions are
  compact ("Open", "Use manually") with full accessible names.
- Chart and about page: chart height adapts below 800 px, Plotly uses the UI typeface,
  and /about reports the real app version.

### Fixed
- Focus visibility on the custom dataset/history/tab/mode controls, `aria-current` /
  `aria-pressed` state cues, re-rank and fits-history failures surfaced instead of
  looking like an empty result, and X/Y column validation on upload.
- Compact "Copy equation" no longer collapses to two lines.

## [0.9.1] - 2026-11-21

### Fixed
- A worker crash during Auto-fit no longer aborts the whole run: `BrokenProcessPool`
  raised from a submit is isolated to the affected candidates and the pool is rebuilt.
- "Open full results" now reproduces the row's own numbers: the refit uses the row's
  `n_starts` and the same deterministic subsample for very large datasets.
- A missing static asset answers 404 instead of the SPA shell (stale chunks fail loudly).
- Web Auto-fit state races: re-selecting a running dataset no longer starts a second run,
  a replaced run's poll cannot overwrite the newer state, Cancel only targets a running
  job, and a failed opened-row job no longer leaves every Open button disabled.
- Cancelled runs' partial rows no longer offer an Open action that silently did nothing.

### Changed
- Version metadata is 0.9.1 everywhere (it still said 0.1.0.dev0 at the v0.9.0 release),
  and the committed OpenAPI document is regenerated.
- CI gains a web job (typecheck, lint, tests, build) — previously none of those ran.

## [0.9.0] - 2026-11-18 (public beta)

### Added
- **Auto-fit** as the primary workflow (web, desktop, CLI): every applicable model is screened and fitted in parallel, converged fits are ranked best to worst with their equations, R², adjusted R², RMSE, AICc, BIC and cross-validation error; selectable ordering ("Best overall" by default), exact fits and non-converged/skipped candidates listed separately with reasons, same-curve ties collapsed.
- Model library of 190+ ids: hand-written families (saturation, exponential, power/log, growth, sigmoid, dose-response, peaks, distributions, kinetics, physics, harmonic, rational), generated TableCurve-style families, and 31 concrete/civil-engineering models, each tested against an independent reference and for parameter recovery.
- Custom equations through a restricted expression grammar (no `eval`), with typo hints and an adversarial test corpus.
- FastAPI backend (accounts with Argon2 and RS256 JWT, datasets, fit and Auto-fit jobs with per-job processes, quotas, audit log) and React web app; container image, Docker Compose self-hosting stack with Caddy and Postgres, health-checked Coolify deployment.
- PySide6 desktop app: project tree, data table, plot, Auto-fit-first analysis, manual fit, results tabs, prediction, PNG/SVG/CSV/XLSX/PDF/JSON export, `.cstudio` projects.
- `.cstudio` project format with hardened loading; PDF/XLSX/CSV/JSON reports and Matplotlib figures.
- Cooperative time limits and multistart evidence for hard NIST problems.

### Security
- Upload parsing in isolated processes with time/memory caps; per-user quotas that survive dataset deletion; rate limiting keyed on trusted proxy hops; append-only audit log.

### Known limitations
- Billing and OAuth sign-in are not implemented. The API runs as a single process per database. Windows desktop builds are produced by CI and have had less manual testing than Linux.
