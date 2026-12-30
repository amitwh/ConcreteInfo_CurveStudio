# CurveStudio — help content (canonical source)

Every fact below was read from the code, not invented. The desktop help browser and the web
`/help` page must render this text; only the markup differs. Do not add features that do not
exist, and do not describe a capability the code does not have.

---

## 1. Getting started

CurveStudio fits a curve to paired x/y measurements and tells you, honestly, how well it fits.
It is the same engine on the web and on the desktop, so a fit made in one matches the other.

1. **Open or create a project.** The desktop app starts with an empty project; on the web,
   your workspace keeps your datasets under your account.
2. **Import your data** (CSV/TSV/TXT/JSON/XLSX, or paste from a spreadsheet).
3. **Let Auto-fit run** — it starts by itself after the first import. It screens the model
   library, fits the promising candidates and ranks them.
4. **Read the ranking.** The top row is the best fit by the chosen criterion. Select it to draw
   its curve and see its headline numbers; open its details for the full report.
5. **Export** the report, the ranking or the plot.

Three example datasets ship with the app: `example.csv` (age in days vs. compressive strength
in MPa), `example-decay.csv` (a first-order decay) and `example-kinetics.csv` (enzyme kinetics)
— good data to explore with.

![The desktop main window: plot, equation caption, ranking and data table](images/workspace.png)

### Accounts and signing in

The web app needs an account. Create one with an e-mail address and a password, or use
**Continue with Google** or **Continue with Microsoft**. Registration does not sign you in:
a verification e-mail arrives, and the link in it confirms the address before you sign in.
Forgot the password? The **Forgot password?** link on the sign-in panel e-mails you a
reset link.

The workspace tab bar on the web lets you add, rename and remove named workspaces, each
keeping its own datasets and analyses; the last one is never removed, so there is always
somewhere to work.

## 2. Importing data

- **Accepted files:** `.csv`, `.tsv`, `.txt`, `.json`, `.xlsx`.
- **Spreadsheet grid:** *File → Import from clipboard* (Ctrl+Shift+V) opens an editable grid.
  Select the cells in Excel, LibreOffice Calc or Google Sheets, copy, click the grid and press
  Ctrl+V: the whole block lands in place (rows and columns grow to fit, a paste into an empty
  grid replaces it). Cells can be typed over, rows and columns added, and the first row is the
  header. Paste directly from the clipboard with the *Paste from clipboard* button, then check
  the preview and import.
- **Columns:** you map the columns after import. A dataset needs an **x**, a **y**, and
  optionally a **weight** column (blank means weight 1) and an **included** flag for excluding
  rows without deleting them.

![The spreadsheet grid: paste a block of cells, fix a typo, check the preview](images/paste-grid.png)
- **Refused input:** x and y must be different columns; a file with fewer than three usable
  rows cannot be fitted, and the import says so rather than producing a curve from nothing.
- **Missing values:** a row whose x or y is empty, or not a number, is reported and skipped;
  nothing is guessed.

## 3. Auto-fit

Auto-fit is the default workflow: it fits many candidate models and ranks them, so you can see
whether a simpler model already explains the data.

**Options** (collapsed under *Options*):

| Option | Meaning |
|---|---|
| families (categories) | Comma-separated families to include; blank means all. |
| exhaustive | Also include the long tail of generated families — slower, rarely changes the top. |
| max parameters | Cap on free parameters per model; `auto` uses the engine's rule. |
| multi-starts | Number of starting points per nonlinear model (1–64). More starts cost time and reduce the chance that a fit lands on a poor optimum. |
| CV folds | K-fold cross-validation folds; `off` disables cross-validation. |
| seed | Seed for the deterministic subsampling and start generation. The same seed, data and options reproduce the same ranking. |

**What the ranking columns mean**

| Column | Meaning |
|---|---|
| Rank | Position by the active criterion (best first). |
| Model | Catalogue name. `✓` marks an exact fit, `⚠` a degenerate fit (a parameter at a bound, no effect on the curve), `≡` a model redundant with one ranked above it. |
| R² | Coefficient of determination. Higher is better, but it always rises with more parameters. |
| adj. R² | R² with the parameter count charged against it — the honest comparison. |
| RMSE | Root mean square residual in y units (√(Σ w r² / Σ w); denominator n for unweighted); Residual SE uses n − k. |
| k | Number of fitted parameters. |
| AICc / BIC | Information criteria (in the details report). Lower is better; both penalise parameters, AICc more strongly on small samples. |

- **Overfit and collinearity warnings** appear above the ranking; read them. A model that
  collapses onto a simpler one is ranked below it, not above.
- **Non-converged and skipped candidates** are listed in their own sections, never mixed into
  the ranking. "Not converged" means the optimiser could not satisfy its criteria; the model is
  not reported as a fit.
- **Cancel** stops a run; the partial rows that did converge are still usable, but the run is
  labelled partial and "Open full results" is disabled for it.
- **Order by** re-sorts the same ranking without refitting.

## 4. Manual fit and custom equations

![Manual fit: choose a model or write an equation, set bounds, then Fit](images/manual-fit.png)

Choose a model from the catalogue, or write an equation.

**Custom equation grammar**

- Variables: the dataset's x and y names, plus any parameter names you declare.
- Operators: `+ - * / **` and parentheses.
- Constants: `pi`, `E`.
- Unary functions: `exp`, `log` and `ln` (both natural log), `log10`, `sqrt`, `sin`, `cos`,
  `tan`, `sinh`, `cosh`, `tanh`, `asin`, `acos`, `atan`, `erf`, `erfc`, `erfcx` (scaled erfc),
  `Abs`/`abs`.
- Two-argument functions: `pow(base, exponent)`, `min(a, b)`, `max(a, b)`, `atan2(y, x)`.
- Three-argument function: `voigt(x, sigma, gamma)` — the area-normalised Voigt profile
  (`scipy.special.voigt_profile`).
- Limits: at most 300 expression nodes, 40 levels of nesting, and a constant exponent no
  larger than 1000. An expression that breaks these is refused with the reason.

**Notes**

- `log(x)` is the natural logarithm, not base 10 — write `log10(x)` for base 10.
- Every parameter gets an initial value and optional lower/upper bounds. A blank bound is
  unbounded; when both are given they must satisfy **lower < upper** (equal bounds are refused,
  as is an initial value outside them), so a parameter cannot be pinned as a hidden constant.
- An equation with no free parameter — one where every name is a variable, constant or function —
  is refused with a message saying there is nothing to fit.

## 5. Understanding the numbers

![The details window: equation, parameters, statistics, diagnostics, prediction](images/details.png)

- **Parameter table:** estimate, standard error and 95% confidence interval. `n/a` means the fit
  could not determine the value (hovering the cell says so); it is never shown as zero.
- **Statistics tab:** fit statistics and the hypothesis tests the engine ran, each with a note
  saying what it tests.
- **Diagnostics tab** (called **Residuals** on the web): residual plots and the checks that
  reveal a systematic misfit — a curve that passes through the middle of the residuals is
  doing less well than its R² suggests.
- **History tab (web):** every fit is kept in the **History** tab of the results area, where
  you can reopen or delete a stored fit.
- **R² close to 1** is not proof of a good model: with many parameters it can be reached by
  fitting noise. Compare adj. R², AICc and the residual plots.

## 6. Prediction

The Predict tab evaluates the fitted model at x values you type or paste (comma, space or
newline separated) and can add a **confidence band** (the uncertainty of the mean response) or
a **prediction band** (the uncertainty of a single new observation, always wider). The number of
requested points is capped; past the cap the tab says so instead of silently truncating.

## 7. Projects (desktop)

A project holds its datasets, their fits and the Auto-fit results in one `.cstudio` file
(Ctrl+S saves, Ctrl+Shift+S saves a copy, Ctrl+O opens). Undo (Ctrl+Z) covers project edits.
A project saved on one machine opens on another: it is a file on your computer, never uploaded.

A dataset is renamed or removed from the project tree: right-click its row and choose
**Rename…** or **Remove**. On the web, a dataset is deleted from the sidebar and the app asks
first, because deleting a dataset deletes its fits too.

## 8. Exports

| What | Formats |
|---|---|
| Fit report | `.json`, `.xlsx`, `.pdf`, `.csv` (the CSV export writes the three result tables) |
| Statistics result | `.pdf` (**Export PDF** on the result; desktop and web) |
| Auto-fit ranking | `.csv`, `.json` |
| Plot | `.png`, `.svg`, `.pdf` |

The PDF reports share one standard layout: a brand rule under the header, every page's footer
name the document number (`CS-YYYYMMDD-HHMMSS`, IST), when it was generated and **Page X of Y**,
and the report closes with a disclaimer. The fit report prints the data points it was given, in
fitting order, and a note when a long dataset is shortened (the CSV export carries every row).
A statistics report prints the run's inputs, estimates, tests, assumption checks, warnings,
tables, the plot as drawn, the interpretation, the methods fragment and the excluded rows.

CSV cells that begin with `=`, `+`, `-` or `@` are neutralised so a spreadsheet cannot execute
imported data as a formula.

## 9. Keyboard shortcuts (desktop)

| Action | Shortcut |
|---|---|
| New / Open / Save / Save as | Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S |
| Import data / Import from clipboard | Ctrl+I / Ctrl+Shift+V |
| Undo | Ctrl+Z |
| Preferences… (report byline and theme) | Ctrl+, |
| Reset view (fit the plot to the data) | Ctrl+R |
| Details (full result of the selected row or active fit) | Ctrl+D |
| Export plot | Ctrl+E |
| Help | F1 |
| Quit | Ctrl+Q |

Panels can be moved, floated, tabbed together, collapsed with the chevron in their title bar, or
closed. *View → Reset layout* restores the default arrangement. *Statistics → Statistics page*
opens the statistical tools (the same as the dock's Statistics button), and
*Statistics → Statistics help* opens this section.

## 10. Troubleshooting

- **"Not converged" for everything:** the data may be too sparse or too noisy for the requested
  models, or every start may have hit the time limit. Try fewer families, more multi-starts, or
  a simpler model.
- **The curve looks right but the fit is not ranked:** a non-converged fit is never ranked, even
  when its curve looks plausible. Read the details report for the termination reason.
- **Undefined statistics:** `n/a` means "the fit could not determine this", which is information,
  not an error.
- **The desktop app reports an unexpected error:** a dialog shows the traceback with a copy
  button, and the same report is kept in a `crash.log` on your computer (its "Open log
  folder" button leads there); nothing is sent. Saved project files are unaffected.
  Report it with the copied text.
- **No network (desktop):** fitting is local, so the app keeps working in full, with no
  account. The only thing it sends is one anonymous install record (version, operating
  system, package type), on first launch and after an upgrade; without a connection it
  waits for a later launch, and Edit → Preferences → Privacy turns it off.
- **Web:** fitting needs a connection to the server. The desktop app is the offline story.

## 11. Fit audit and methods text

After a fit, the **fit audit** checks the evidence for it, check by check, and says what to do
next. On the desktop it is the **Fit audit** tab of a fit's results, after Diagnostics; on the
web it is the **Fit audit** tab; from the command line, `curvestudio audit` fits a curve and
prints the same checks.

At the top sit the overall verdict (**Pass**, **Caution**, **Fail** or **Not applicable**), a
summary in one to three sentences, the counts (`40 observations, 3 parameters`) and any rows
that took no part, with the reason. Then comes one block per check: its verdict, its evidence,
its statistic and the threshold it was judged by, what the check is about, and the next step
when there is one. A fit that did not converge fails the first check, and every other check
reads Not applicable.

| Check | If it is flagged |
|---|---|
| The fit converged | Check the starting values and the bounds, or try a model with fewer parameters. |
| The model does not pass through every point | There is no scatter to estimate uncertainty from, so report no intervals or p-values for this fit. |
| Residuals are consistent with a normal distribution (Shapiro–Wilk) | If a few points cause it, try a robust loss (Huber or soft-L1). Otherwise say in your write-up that the intervals rely on an approximation. |
| Residuals show no autocorrelation in x order (Durbin–Watson) | Plot the residuals against x in data order. If they wander, the model is missing a shape; if they alternate, look at how the data were taken. |
| Residual variance is consistent with being constant (Breusch–Pagan) | If the spread grows with the signal, use weights from replicates or a robust loss, and say so. |
| No single point has a large influence on the fit (Cook's distance) | Refit without the point and compare the estimates. If the conclusions differ, report both fits or justify leaving the point out. Do not delete data to improve a fit. |
| Residuals show no trend in x | The residuals show a curved trend, so the model is missing a shape the data contain. Try a model with one more parameter. |
| No parameter sits at a bound or is poorly determined | A parameter at a bound or with a wide interval is not pinned down by these data. Fix the bound if it is wrong, take more points where the model is sensitive, or use a model with fewer parameters. |
| There are at least 10 points per parameter | Take more points, or use a simpler model. |
| Held-out error is close to what a correct model shows (cross-validation) | The fit describes noise as well as signal. A simpler model, or one with fewer parameters, will predict better. |
| No simpler model fits as well (from an Auto-fit ranking) | Report the simpler model unless the extra parameter answers a question of your own. |

The first column is how a check reads when it passes; the second is the audit's own next step.
Three of the checks are read by more than a p-value. The autocorrelation check is decided by
Durbin–Watson p-values that are exact for the fitted model and computed for at most 1,000
points: Ljung–Box is reported beside them and does not change the verdict, and where they are
not computed it decides alone; with repeated x values the test is approximate. Cook's distance
is set against the fit's own confidence region — a caution when one point's removal would move
the estimates outside the 90 % region, a failure when outside the 99 % — and more points than
chance crossing the 4/n line flag it too. A simpler model is one within 2 AICc of the best
that is neither degenerate nor redundant.

**Reading a verdict.** A verdict is evidence, not proof. **Pass**: nothing in the data
contradicts the assumption at the conventional level. **Caution**: for the statistical tests,
evidence that would turn up by chance in 1 fit in 20 or fewer if the assumption held. **Fail**:
for them, evidence that would turn up in 1 fit in 1,000 or fewer. For the rule-based checks — a
parameter at a bound, fewer than 5 points per parameter, a point whose removal leaves the 99 %
confidence region, a held-out error far above what a correct model shows — a failure means the
rule was met outright. **Not applicable**: the check could not be made, and the block says why.
The four residual tests work at the 5 % level, so on data that meet every assumption about one
fit in twenty still shows a caution on a given test; a single caution is a prompt to look, not
a verdict on the analysis.

**Cross-validation.** A stored fit does not carry its held-out error, so that check reads Not
applicable until you run it. A control at the end of the tab runs 5, 10 or leave-one-out folds
as a job you can cancel: a background job on the desktop, where the result is not saved with
the project; on the web a job that uses none of your quota, whose result is kept with the fit.
Leave-one-out refits once per point, so it runs on at most 2,000 points. A fit that did not
converge cannot be cross-validated, and the control says so. On the command line,
`curvestudio audit --cv 5` (or `--cv loo`) adds it, and `--ranking` lets the simpler-model
check run.

**The methods text.** It writes the fit up for a paper. Its paragraph names the model, the
estimator, the observations used and those left out, and any bounds, and cites the software
with its version and address; the equation gives each estimate with its standard error; the
table adds 95 % confidence intervals. **Copy methods text** (desktop: the details window's
footer and the Equation tab) and **Copy methods** (web) put the three on the clipboard as plain
text, Markdown or LaTeX; the LaTeX table needs the `booktabs` package and the equation
`amsmath`. `curvestudio methods --style markdown` (or `text` or `latex`) prints them with the
model's references, the three things only the author can write — the instrument and
measurement method, how the sample size was chosen, how the data were cleaned — and whatever
the fit did not record. Nothing is guessed, and there is no DOI to cite yet.

The audit is a screen for the common ways a fit misleads; it does not replace looking at the
residuals and knowing the measurement.

## 12. Tools that start from a fit

Three tools ask questions a fit alone cannot answer: whether these data can tell the leading
models apart, whether a planned experiment could resolve its parameters, and where to measure
next. They start from a fit or an Auto-fit row, not from a dataset's columns, so they are not
in the Statistics catalogue and are not picked there. Open a fit and choose its **More tools**
tab — the desktop app's results window and, on the web, the fit's **More tools** tab — or run
`curvestudio discern`, `curvestudio simulate` and `curvestudio advise` from the command line.
Each returns the same shape of result as the statistics tools: assumptions, warnings, tables
and plots, an interpretation, a methods fragment and the row counts, with estimates where the
tool reports them.

### Model discernibility

Reads an Auto-fit ranking and the data it was made on. It takes every model within 2 AICc of
the best, refits each one deterministically, and compares the fitted curves over the data's own
x range (200 grid points by default; the request can cap how many of the leading group are
refitted, 12 by default). Two models are **predictively indistinguishable** when their curves
differ by no more than the simpler model's prediction-interval half-width at every grid point;
models are grouped when no pair in a group can be told apart. For two models in different
groups, the report gives the x ranges where the difference exceeds that interval, and how many
extra points a power approximation says would separate them. Where the core supports it — a
non-polynomial model, covariance on at most 2,000 points and at most 8 parameters — a
profile-likelihood check names a parameter the data cannot pin down.

The **Models** table lists the leading group in ranked order, with each model's AICc, its
distance from the best, whether it was refitted and any model it draws the same curve as.
**Predictive groups** gives each group's largest curve difference and the interval it was
judged against. **Parameters not identifiable** names the parameter whose profile did not close
and why. **What would separate the groups** gives the range and the extra points pair by pair,
and **The simplest model that can be defended** picks the leading group's row with the fewest
parameters that is neither degenerate nor redundant with a simpler model. The plot draws the
assessed curves on the grid, up to six of them; the rest are in the tables. A row that cannot
be refitted is listed with its reason, and a number that cannot be computed is an empty cell
with a warning beside it.

What it assumes and cannot establish: the 2 AICc cut-off is a convention, not a test, and the
extra-points figure is a two-sample power approximation for one extra parameter on the grid.
It assumes the simpler model's residual standard deviation is the noise and the curve
difference is the effect to detect, so it is not a guarantee that further observations would
separate the models. Predictions are compared only inside the data's x range; nothing is said
about extrapolation. The report also cannot say whether any model is physically right — only
whether these data prefer one over another. The report needs a ranking, so open a row from an
Auto-fit result; a fit opened from a dataset has none, and the action says so.

### Experiment feasibility

Asks the question before any data exist. Given a model, its true parameter values, a design of
x locations with replicates, a noise model and a seed, the simulator draws dataset after dataset
and fits each one. The **Parameter recovery** table gives every parameter's true value, mean
estimate, bias, empirical standard error, mean reported standard error and the share of fits
whose interval covered the truth. **Design** repeats the design it simulated and says when its
range extends beyond the model's documented example range. **Power** appears when a difference
is stated and gives the share of fits whose two-sided test at 5 % detected it. The box plot
shows the spread of every estimate. A run draws 2 to 5,000 datasets (200 by default), with an
evenly spaced design of at most 200 points and at most 100 replicates per point; the same
request and seed give byte-identical results.

The two noise models are a constant standard deviation (**sd**, added to every point) and a
coefficient of variation (**cv**, which multiplies the mean by `1 + N(0, cv)` and fits with
inverse-variance weights so the fit's noise model matches the draw). Fits that do not converge
are not pooled; more than 5 % of them, or a coverage more than 3 percentage points from the
nominal level, earns a warning, as does a cancelled run.

What it assumes and cannot establish: every number is a measurement over the simulated
datasets, never a promise about the real experiment. The coverage is only as good as the noise
model and the fit it uses; if the real instrument's error is not the one stated, the coverage
and power say nothing about the real study. The simulator cannot test whether the model form is
right, and a design point outside the model's documented range is extrapolation.

### Where to measure next

Reads a fitted model's information matrix and asks where further observations would sharpen the
estimates most. The covariance of the estimates is `sigma^2 pinv(M)` with `M = J' W J`; a new
observation at x adds `j j'` to the matrix, and `replicates` observations at x add
`replicates * j j'`. The candidates are evenly spaced over the requested range — the data's own
range unless the request extends it — and a greedy, deterministic exchange takes, at each step,
the candidate that most improves the design: the largest determinant of the augmented
information matrix in logs (D-optimality), or the smallest variance of the named parameter.
Each step recommends one location and carries its replicates with it, so a request for three
points makes three steps. A request may ask for 1 to 20 points, 10 to 1,000 candidates and 1 to
20 replicates.

**Recommended points** gives each step's x, its replicates and every parameter's standard error
after that step. **Narrowing** gives each parameter's standard error before and after, with the
percentage it fell, and **Prediction band narrowing** draws the pointwise prediction interval's
half-width over the candidate range before and after. The estimates repeat the after-step
standard errors and the mean half-width before and after. Warnings say when the range extends
beyond the data, when every recommended point lies at an end of a range that rests on few data,
and when the run was cancelled or the candidates ran out.

What it assumes and cannot establish: the model form is taken as correct and the fitted
covariance as the true one. The design says where to measure if both hold; it cannot test
either. If the model form is wrong, or the fitted covariance is not representative, the
recommended points need not be the best ones. A range that extends beyond the data is
extrapolation, and the predicted standard error is extrapolated with it.

## 13. Statistics tools

The **Statistics page** on the desktop and the **Statistics mode** on the web run the same
tools, in eleven families, on a dataset's columns. On the desktop open it from the
**Statistics** menu (Statistics page) or the dock's Statistics button; on the web switch the
workspace to Statistics. Pick a tool from the catalogue, choose the dataset it reads, fill in
its fields and press **Run**; the command line runs the same tools with
`curvestudio stats --list` and `curvestudio stats <tool> <file> …`.

Above the form, one line says what the chosen tool answers and which family it belongs to, so
a tool can be judged before it runs; a family filter narrows the tool list when the catalogue
is long. The controls are grouped under **Data** (the columns the tool reads) and **Options**
(a confidence level, a post-hoc test, a number of bins, a flag). Each column control asks a
plain question — "Which column holds the values to analyse?" — and its list names every
column's type and how many cells are missing, so the choice can be made without opening the
table. A group column's list is labelled with its number of groups. The description under
each field says what it expects, and a "What this will do" line names the choices so far. A
required field left empty stops the run with its reason rather than guessing a column.

**What a result holds.** Every tool returns the same shape of result, and the desktop and web
apps show it in the same order:

- **Estimates** — a label, the value, its standard error and the interval the level names.
- **Tests** — the test's name, its statistic, its degrees of freedom, its p-value and, where
  several comparisons were made, the adjusted p-value.
- **Assumptions** — one card per check the tool could make: what was read, the statistic, the
  rule it was judged by, and what to do when it is flagged.
- **Warnings** — anything the data forced, such as a column that does not vary.
- **Tables and plots** — the extra tables and pictures the tool draws.
- **Interpretation** — one to three plain sentences on what the result says.
- **Methods** — a paragraph that can be carried into a paper as it stands; copy it with
  **Copy methods text** on the desktop and on the web.
- **Counts and excluded rows** — how many rows were offered, used and excluded, with each
  excluded row's position and the reason it was left out (the web lists it under **Rows**).
  Nothing is dropped without being counted.

**Exporting a result.** **Export PDF** above the result writes the standard report for that
run — the inputs it was given, the estimates, tests, assumption checks, warnings, tables, the
plot as drawn, the interpretation, the methods fragment and the excluded rows — with the same
footer and disclaimer as the fit report. The web button is labelled **Export PDF** in the
result panel; the desktop page has the same button above its result.

**Keeping results.** On the web, statistics results are kept in a history list, newest first:
a click reopens a stored result, and a delete asks before it removes anything. Each stored
result exports as PDF.

**Reading a verdict.** The assumption cards use four words. **Pass**: nothing in the data
contradicts the assumption at the usual level. **Caution**: evidence that would turn up by
chance in about 1 such check in 20 if the assumption held. **Fail**: evidence that would turn
up in about 1 in 1,000. **Not applicable**: the check could not be made, and the card says
why. A verdict is evidence, not proof: a caution is a prompt to look, and a pass does not
prove the assumption holds. The same reading applies to every p-value: a small one is evidence
against the null hypothesis, and a large one is not evidence that the null is true.

Points outside **Tukey's fences** are flagged in their own table and kept in every statistic:
a summary describes the data it was given and does not decide which points to believe. No tool
removes a point for being unusual.

## 14. Summarising columns

The **Summarise** family describes one column: where its values sit and how far they spread.
Both tools read a single numeric column, and the rows the column cannot use are counted and
listed.

### Descriptive statistics

Reads one column, optionally split by a group column. It reports the mean, the sample
standard deviation, the quartiles, the coefficient of variation, the bias-corrected skewness
and the excess kurtosis, and a t interval around each mean. A group column summarises each of
its levels separately. Points beyond Tukey's fences (1.5 interquartile ranges past the
quartiles) appear in their own table and are kept in every number above: the summary describes
the data it was given. The methods fragment writes each definition once.

### Distribution analysis

Reads one column and reports its mean with an interval and its standard deviation, then tests
whether the values look normal with the Shapiro–Wilk and Anderson–Darling tests. A histogram
with the fitted normal's expected count in each bin and a normal Q-Q plot show the shape the
tests are reading; leave **Bins** empty and the Freedman–Diaconis rule picks the number. A
small p-value is evidence that the values are not normal; a large one is not evidence that
they are.

## 15. Comparing means

The **Compare means** family asks whether groups share a mean, by the t test and the analysis
of variance. Every test reports the difference or the effect size with an interval beside its
p-value, and every assumption the data can show is checked.

### t tests

One tool with three kinds. **one_sample** tests a column's mean against the hypothesised
value. **independent** compares two groups' means, given either two columns or one column and
a group column with exactly two levels; Welch's test is the default and **Equal variances**
switches to Student's test. **paired** compares the difference of two columns, or one column
of differences, against the hypothesised difference. Each reports Hedges' g (Cohen's dz for
the paired test) with its interval. Shapiro–Wilk checks normality, Levene's median-centred
test checks equal variances under Student's test, and the paired test checks that every pair
is complete.

### Equivalence test (TOST)

Asks whether a difference is small enough to call equivalent, not whether it is zero. Give
**Kind** (one sample against zero, paired, or two independent groups), the columns that kind
reads, the **Margin** — the largest difference still counted as equivalent on the difference's
own scale — and the confidence level. Two one-sided t tests are run against the margin
(Welch's standard error and denominator degrees of freedom for independent groups); the larger
p-value is the TOST p-value, and equivalence is established when it is below 1 − the level.
The result shows the difference, its interval, the one-sided tests and the interval whose
position against the margin matches the decision. A margin at or below zero is refused.

### One-way analysis of variance

Compares the mean of one column across the levels of a group column, and reports eta squared
and omega squared for how much of the variation the groups account for. With more than two
groups a post-hoc test follows: **Tukey** compares every pair, and **Dunnett** compares every
group against the **Control** level; each p-value is already adjusted for the family. Welch's
analysis of variance, which does not assume equal variances, is reported beside the ordinary
one. Shapiro–Wilk checks each group's normality and Levene's test their equal variances. A
group that holds one value repeated makes Welch's weights infinite, so the ordinary test is
shown alone with a warning; an input whose every group is constant is refused.

### Two-way analysis of variance

Splits a column's mean by two group columns and their interaction, and reports the main
effects, the interaction and partial eta squared. An unbalanced design is read by Type II
sums of squares, so the order the factors are given in does not change the table.

### Repeated-measures analysis of variance

Compares the same subjects measured under two to twenty conditions, given one column per
condition in wide form and optional condition **Names**. A row missing in any condition is
left out of all of them. The F test assumes sphericity — that the conditions are equally
correlated — so Mauchly's test checks it, and the Greenhouse–Geisser and Huynh–Feldt
corrections scale the degrees of freedom when it is doubtful. Generalised eta squared is the
effect size.

## 16. Rank-based comparisons

The **Rank-based comparisons** family reads the order of the values, never their size, so an
outlier moves a rank no further than the next value would. None of them assumes the values
are normally distributed; each reports an effect size or an interval beside its p-value. It
holds the two-sample, paired and several-group comparisons.

### Mann-Whitney U test

Compares two independent samples, given as two columns or as one column split by a group
column with exactly two levels. It reports the Hodges–Lehmann shift with a distribution-free
interval and the rank-biserial correlation. It answers whether one sample tends to be larger,
not whether the means are equal.

### Wilcoxon signed-rank test

Compares paired differences against the **Null value**: give two columns, or one column of
differences. Zero differences are left out, as Wilcoxon's original rule does. It reports the
pseudo-median — the median of the Walsh averages — with its interval and the matched-pairs
rank-biserial correlation.

### Sign test

Counts how many differences fall above and below the **Null value** and tests that count. It
asks only that the differences mostly fall on one side, so it is used when their sizes are not
trustworthy and only their direction is. It reports the median with the interval the sign test
itself gives.

### Kruskal–Wallis test

Compares the groups' mean ranks across the levels of a group column, gives tied values their
average rank, and corrects for the ties. Dunn's test compares the pairs when there are more
than two groups, with Holm's method adjusting its p-values. It makes no assumption of
normality.

### Friedman test

The rank-based counterpart of the repeated-measures analysis: it ranks each subject's
conditions together and asks whether the mean ranks differ, with Kendall's W as its effect
size. Durbin–Conover comparisons follow when there are more than two conditions, with Holm's
method adjusting them. It needs at least three conditions.

None of these tests whether the groups share a shape; read the box plot for that. A small
p-value is evidence that they differ in their typical value, and it does not prove by how
much or why.

## 17. Relationships between columns

The **Relationships between columns** family asks whether one column moves with another: the
correlation coefficient for a pair, a regression line for a model, the components or factors
behind a set of columns, and the odds of a two-level outcome.

### Correlation

Takes two to twenty numeric columns and reports the coefficient between every pair, on the
rows complete in both of that pair. **Pearson** measures a linear association; **Spearman**
measures a monotone one and uses the t approximation; **Kendall** reports tau-b with the
normal approximation. Each pair gets a test and an interval, and the whole matrix is shown
with 1 on its diagonal. A pair with fewer than three complete rows, or with a column that
does not vary, has no coefficient: the result says why and warns rather than showing a
number. Scatter plots are drawn when there are at most four pairs. A strong curved
relationship can read near 0, so a scatter plot is the first thing to read.

**Control** columns hold their association constant: **Part** = *partial* reports each pair's
correlation once the controls are accounted for, and *semipartial* correlates the first
column's residual with the second; both are Pearson only and state their degrees of freedom.
**Correction** adjusts the pairwise p-values for the number of pairs — *holm*,
*bonferroni* or *fdr_bh* (Benjamini–Hochberg) — and leaves the coefficients and intervals
alone; *none* is the default, so a run that does not ask for it is unchanged.

### Linear regression

Explains one **Outcome** column from one to twenty **Predictors** by ordinary least squares.
It reports each coefficient with its standard error, t statistic, p-value and interval, the
standardised coefficients, each predictor's variance inflation factor, and prediction
intervals at predictor values you give (up to 1,000 rows). One predictor is drawn as a
scatter plot with the fitted line and the confidence band of the mean response; the residuals
against the fitted values and a normal Q-Q plot of the residuals are always drawn.
Shapiro–Wilk checks the residuals' normality, the studentized Breusch–Pagan test a constant
variance, and the exact Durbin–Watson test independence in the order of the rows. Linearity is
not one number: read the residuals against each predictor. A predictor that does not vary, or
that is exactly collinear with the others, is refused, and so is a model with fewer than one
residual degree of freedom.

### Mediation analysis

Asks whether one column's effect on another runs through a third: **Predictor** (X),
**Mediator** (M) and **Outcome** (Y). Three ordinary-least-squares fits give the a path
(M on X), the b path (Y on M and X), the direct effect (c′) and the total effect (c); their
product a·b is the indirect effect, with a percentile bootstrap interval at the chosen level
from **Draws** resamples under a stated **Seed**, and the proportion mediated when c is not
near zero. The coefficients' own t tests are reported. Nothing here establishes causation:
the paths are associations in these rows, the model assumes no unmeasured confounding and no
reverse causation, and a cross-sectional table cannot test either.

### Principal component analysis

Reads two to thirty numeric columns on the rows complete in all of them and turns them into
components — orthogonal linear combinations, ordered by the variance they explain.
**Standardise the columns**, the default, decomposes the correlation matrix, so a column in
large units does not drown the others; turning it off decomposes the covariance matrix of the
centred columns. **Most components to show** limits the tables and the plots, never the
percentages, which are computed over every component. The estimates give the variance the
first component and the first two components explain, and how many components reach 80 %. The
components table carries each eigenvalue, its share of the variance, the cumulative share and
its loadings; the scores table summarises the rows' scores. A scree plot shows the eigenvalues,
and the scores on the first two components are drawn as a scatter plot when both are shown.
Bartlett's test of sphericity asks whether the columns are uncorrelated at all, and the
Kaiser-Meyer-Olkin measure how much variance they share: a small p-value and a high measure are
what make the components worth reading. A constant column is refused under standardisation and
left out with a warning otherwise, and fewer than four complete rows are refused. A component
is a direction in the data, not a cause, and a loading is not proof that a column belongs to it.

### Factor analysis

Reads three to thirty numeric columns and factors their correlation matrix by principal-axis
factoring, with the communalities iterated from the squared multiple correlations. **Number of
factors** runs from one to the smaller of 10 and one fewer than the columns, and **Rotation**
turns them by Kaiser's normalised varimax or leaves them unrotated. The estimates give the
Kaiser-Meyer-Olkin measure with its reading, the share of the variance the factors explain and
Kaiser's criterion, the number of factors with an eigenvalue above one; Bartlett's test of
sphericity is reported as a test. The loadings table carries each column's loadings, its
communality and its uniqueness, the variance table each factor's share, and the scores table
summarises the regression-method scores; the first two factors are drawn as a scatter plot when
there are two or more. Each column's outliers are checked against Tukey's fences, and linearity
is left to the scatter plots because no single number reads it. A communality at or above one
is a Heywood case: it is warned about and the numbers are still shown, and an iteration or
rotation that reaches its limit without settling is warned about rather than passed off as
final. Fewer than ten complete
rows, a constant column, a singular correlation matrix or a factor count the columns cannot
carry is refused. A factor is a direction in the data, not a latent cause.

### Logistic regression

Explains a two-level **Outcome** from one to twenty numeric **Predictors** by the log odds of
the event, which is the outcome label that appears second, in the order of first appearance;
the result names both labels. It reports each coefficient with its standard error, z statistic,
p-value, Wald interval and odds ratio, the likelihood ratio test of the model, McFadden's and
Nagelkerke's pseudo R squared, the AIC, the area under the ROC curve, and sensitivity,
specificity and accuracy at the 0.5 cut-off. The coefficients table shows the fit, the
classification table its agreement with the observed labels, and the calibration plot the
fitted probabilities against the observed rates; predictions can be made at predictor values
you give (up to 1,000 rows). The Hosmer-Lemeshow test checks calibration, while linearity of
the logit and independence of the rows are stated as things no single number can read.
Complete or quasi-complete separation is warned about with the coefficients still shown, and a
fit that did not converge says so. A predictor that does not vary, or is exactly collinear with
the others, is refused. An odds ratio measures association in these rows; it does not show that
a predictor causes the outcome.

## 18. Counts

The **Counts** family tabulates two label columns and tests whether they are associated, and
tests one or two proportions.

### Contingency table

Pairs a **Rows** label with a **Columns** label by row position and counts every combination.
It reports the Pearson chi-square test of independence, Cramér's V as the effect size, and
for a 2 x 2 table the odds ratio and the risk ratio with their intervals. The exact test
replaces the chi-square test whenever a table's smallest expected count is below 5. Four
tables show the counts, the row percentages, the column percentages and each cell's share of
the total. A row without a label in either column is left out and listed.

### McNemar's test

Reads the same subjects' two-level labels **Before** and **After** a change, paired by row
position, and tests whether the two marginal proportions are equal. It uses the exact
binomial distribution when the discordant pairs number at most 25, and the chi-square
distribution with a continuity correction otherwise. The effect is the difference in the two
marginal proportions, with Newcombe's method 10 interval for paired proportions. A level that
the paired rows leave empty is dropped with a warning.

### Proportion tests

**Kind** chooses the test. The **one-sample** test reads one column of 0/1 values and asks
whether its proportion differs from the **Null proportion**, using the exact two-sided
binomial test and reporting the proportion with its Clopper–Pearson interval. The
**independent** test compares two groups' proportions, given a **Group** column with exactly
two levels: it reports both proportions, their difference with a Newcombe interval, the
pooled two-sided z test, and the odds and risk ratios with their intervals, warning when an
expected count is below 5 makes the normal approximation doubtful. A cell that is neither 0
nor 1 is refused; a blank or non-numeric cell is left out and listed. A p-value is evidence
about the proportions, not proof of a cause.

A small p-value is evidence of an association (or of a change), not proof of its cause, and a
large one is not evidence that the columns are independent.

## 19. Comparing two methods

The **Method comparison** family asks whether two methods that measure the same quantity agree
closely enough to be used interchangeably. All three tools pair **Method A**'s readings with
**Method B**'s by row position on the rows complete in both, and count and list every row
left out.

### Bland–Altman agreement

Takes the difference of each pair (method A minus method B) against the pair's mean, and
reports the bias, the standard deviation of the differences and the limits of agreement at
the bias plus or minus 1.96 standard deviations, each with an interval at the chosen level;
the limits themselves stay at 95 %. Points beyond the
limits are listed, never removed: they are where the methods disagree most. A slope away from
zero in the regression of the difference on the mean is proportional bias — the difference
changes with the size of the reading. Shapiro–Wilk checks the differences' normality and the
studentized Breusch–Pagan test a constant variance. The difference-against-mean plot carries
the bias, both limits and zero; a second plot puts method A against method B with the line of
equality.

### Deming regression

Fits the line relating method B to method A while allowing for measurement error in both,
weighted by the **Error ratio** of their error variances. One means both methods carry the
same error variance; a larger value means method B is the noisier one. That ratio is an
assumption the fit makes, not a quantity these data estimate, and the result says so. The
standard errors come from the delete-one jackknife.

### Passing–Bablok regression

Fits the same line with no assumption about the distribution of the errors: the slope is the
shifted median of the slopes between every pair of points, and the intercept the median of
the intercepts through that slope. Its intervals are the rank-based intervals of Passing and
Bablok. A straight-line relation is still assumed, and the plot against the line of identity
is where a departure shows.

For all three, a slope away from one or an intercept away from zero is read at a glance
against the line of identity. Agreement between two methods is evidence about these samples,
not proof that the methods may be used interchangeably in every range.

## 20. Measurement and classification

The **Measurement and classification** family reads a measurement against a standard: how well
a score separates two classes, how consistently a set of items measures one thing, and whether
a process stays inside its limits.

### Receiver operating characteristic curve

Pairs a numeric **Score** with a two-level **Outcome** by row position on the rows complete in
both, and reads the outcome label that appears second, in the order of first appearance, as the
positive class; both labels and their counts are named. A higher score is read as pointing to
the positive class unless **A higher score means positive** is turned off, when the scores are
negated first. The curve is drawn at every distinct score, and the area under it is the
probability that a randomly chosen positive row scores above a randomly chosen negative row,
with ties counted as one half; its interval is DeLong's. **Best cut-off (Youden)** is the
threshold that maximises sensitivity plus specificity minus one, and the sensitivity and
specificity at that cut are reported beside it. A two-sided Mann-Whitney U test of the scores is
reported with the tie-corrected normal approximation, a threshold table lists the curve's
points, and the ROC curve is plotted. Fewer than six rows in either class, or fewer than three
distinct scores, are refused. The curve ranks a score: it says how well the score orders the
positive rows above the negative ones, not that the score diagnoses anything, and a cut chosen
from these rows needs confirming on new ones.

### Reliability (Cronbach's alpha)

Reads two to fifty numeric **Items** measured on the same rows and reports the internal
consistency of their sum: Cronbach's alpha with Feldt's interval at the chosen level, the
standardised alpha and the mean inter-item correlation. An F test of the reliability coefficient
(Feldt) tests alpha against zero. Every item is listed with its mean, standard deviation,
corrected item-total correlation and the alpha the scale would have with that item deleted. An
item named in **Reverse-keyed items** is recoded as max + min − value on its own observed range
and the result says which items were recoded; an item that correlates negatively with the rest
and is not named is warned about. Fewer than three complete rows, a constant item or an item
count outside the tool's range is refused. Alpha is a lower bound on reliability when the items
are not tau-equivalent, and tau-equivalence cannot be tested from these rows; a high alpha is
consistent with a set of items measuring one construct without establishing that they do.

### McDonald's omega

Reads two to fifty numeric **Items** and fits a one-factor principal-axis model, then reports
omega total — the share of the total score's variance that is common to the items — with the
loadings, communalities and uniquenesses. It is the congeneric alternative to Cronbach's
alpha (which assumes tau-equivalence); a negative loading or a Heywood case is warned about.

### Intraclass correlation (ICC)

Reads two to twenty **Raters**' scores for the same rows in order and reports ICC(2,1) — a
two-way random-effects model, absolute agreement, a single rater — with the Shrout–Fleiss
closed-form interval with McGraw–Wong degrees of freedom and the F test, from the
subjects-by-raters mean squares.
It measures agreement, not consistency: a systematic shift between raters lowers it. Rows
missing any rater are left out and listed; a constant rater or fewer than three subjects is
refused.

### Cohen's kappa

Reads two raters' labels for the same rows and reports observed and expected agreement and
Cohen's kappa with its standard error and interval, plus the agreement table. The conventional
Landis–Koch bands are stated as a convention, not a law. A row labelled by only one rater is
left out and listed.

### ROC curve comparison

Compares two scores' areas under the ROC curve on the same rows (a **Score A** and a
**Score B** against one two-level **Outcome**), by DeLong's test for two correlated curves:
both areas with their intervals, the difference with its interval, the z test and both curves
on one plot. It needs at least five rows of each class for each score, and a constant score is
refused.

### Control chart and process capability

Reads one column of **Values** in row order as an individuals chart, or as an X-bar and R chart
when **Chart** says so. The X-bar and R chart reads the **Subgroups** label column, takes each
maximal run of one label in order and cuts it into consecutive subgroups of **Subgroup size**
(two to ten, five when empty); a piece shorter than that size is left out, counted and listed.
The individuals chart sets its centre line at the mean and its limits at the mean plus or minus
2.66 times the mean moving range, from d2 = 1.128; the X-bar and R chart sets its centre line at
the grand mean and its limits from A2, D3 and D4 times the mean range, with the constants for
subgroup sizes 2 to 10 taken from Montgomery's *Introduction to Statistical Quality Control*.
The estimates give the centre line, both control limits and the mean moving range (or the mean
range), and the chart statistics table repeats them with the range chart's limits and the other
figures; the control chart plot draws the points with the centre line and both limits. The
Western Electric rules 1 (a point beyond a limit), 2 (two of three consecutive points beyond
two standard deviations on the same side) and 4 (eight consecutive points on one side) name
their points in a special-causes table when they fire, and a stability check reads the chart
for special causes. At least 20 points are needed for the individuals chart and ten complete
subgroups for the X-bar and R chart, and a constant series is refused. Both **Lower
specification limit** and **Upper specification limit** add Cp, Cpk, Pp, Ppk and the estimated
percentage of values outside the limits, after Shapiro-Wilk's W test checks normality. A
capability index needs a stable, normal process: it describes the process the data came from
only while the chart shows it in control and the values are close enough to normal. When the
chart flags a special cause the indices stay in the result but a failed stability check and a
warning beside them say they are not interpretable until it is removed.

## 21. Sample size and power

The **Sample size and power** family needs no data. It answers one of two questions about a
design: how many observations per group a target power needs, or what power a given number of
observations reaches.

### Sample size and power

Choose the **Design**: the one-sample, independent or paired t test, the one-way analysis of
variance, the Pearson correlation, or the difference of two proportions. Give exactly one of
**Power** and **N per group**, and the other is solved, with the sample size the smallest
whole number that reaches the target. **Effect size** is Cohen's d for the one-sample and
independent t tests, dz for the paired test, Cohen's f for the analysis of variance, and the
correlation itself for the correlation test; the proportions design takes **First
proportion** and **Second proportion** instead. **Alpha** is the significance level of the
two-sided test. **Group size ratio** handles unequal groups, and **Number of groups** sets the
groups of the analysis of variance. A table scans the power over sample size, from the first
size that reaches 0.05 to the first that reaches 0.99, so you can see how quickly the design
becomes useful.

Every number is a statement about the design and significance level you stated. It is not a
p-value, and it does not prove that the study will find an effect or that the effect is real.

## 22. Advanced models

The **Advanced models** family fits models for data whose structure one line cannot hold:
measurements that share a group effect, and time until an event that some rows never reach.

### Linear mixed model

Explains a numeric **Outcome** from one to twenty **Predictors** with a fixed line, and gives
every level of the **Group** column its own random intercept — an amount drawn from one normal
distribution with mean zero and one shared variance, added to that group's rows. The fixed
effects are estimated by restricted maximum likelihood (REML), each coefficient with its
standard error, t statistic, p-value and interval, on Satterthwaite's denominator degrees of
freedom computed for each fixed effect from the REML information matrix of the two variance
parameters; when the between-group variance sits at its zero boundary the test falls back to
the number of groups minus one for a term constant within groups and the residual degrees of
freedom otherwise. The
random intercept is tested against an ordinary least-squares line by a likelihood-ratio test
whose null distribution is half chi-square with zero degrees of freedom and half with one. The
estimates give the residual and between-group variances, the intraclass correlation, and
Nakagawa and Schielzeth's marginal and conditional R squared; a group-effects table and a plot
show each group's intercept shift, and predictions can be made at predictor values you give (up
to 1,000 rows). A predictor that does not vary or is exactly collinear with the others is
refused, as is a constant outcome, fewer than six rows or fewer than three groups, and every
row left out is counted and listed.

A random intercept is not a random slope: the model assumes each predictor acts the same way in
every group, and a group whose slope differs is not described by it. REML assumes the group
effects and the errors are normally distributed, and whether the group effects are normal is
something these data cannot show; with few groups, treat the group as a fixed factor instead.
A random effect the test finds is evidence that the groups differ, not a measurement of how
much of the variation lies between them.

### Survival analysis

Reads one numeric **Time** column — the follow-up time to the event or to censoring — and a
two-level **Event** column, whose level second in order of first appearance is the event unless
**Event level** names it. A **Groups** column draws each group's Kaplan–Meier curve and reports
its median with the Brookmeyer–Crowley interval and its restricted mean survival to the largest
observed time with its standard error, and the log-rank test compares the groups' survival,
with Holm's adjustment for the pairwise comparisons. **Predictors** fit a Cox model by
Newton–Raphson on the partial likelihood with Breslow's handling of tied event times: each
hazard ratio carries its Wald interval, the model a likelihood-ratio test, and Harrell's
concordance index how well the risks order the event times. Proportional hazards is checked
approximately by the correlation of the scaled Schoenfeld residuals with the event time, from
ten events; a fit that does not converge is reported with its last change, never returned as if
it had. If a group is never at risk the log-rank covariance cannot be inverted, so the test is
not computed and the result says why instead of reporting a pseudo-inverse p-value. A time
must not be below zero, and at least five events and two distinct times are
needed.

Censoring is assumed independent of the event time, and that is an assumption these data cannot
show: it is argued from how the follow-up ended. A Cox hazard ratio is meaningful only while
the hazards stay proportional, so read a coefficient the check finds changing as an average
over the follow-up. A survival curve describes these rows; it does not predict any one
person's time.

## 23. Evidence synthesis

The **Evidence synthesis** family combines the results of several studies into one estimate and
says how much the studies disagree.

### Meta-analysis

Reads one **Effects** column and its **Standard errors**, one row per study, or, for a ratio
measure, the four columns of each study's two-by-two table; **Study labels** name the rows and
**Measure** says what the effects are — a generic effect, a mean difference, a standardised
mean difference, a correlation, an odds ratio or a risk ratio. The studies are pooled by
inverse variance, both as a fixed-effect mean and as a random-effects mean whose weights add
the DerSimonian and Laird estimate of the between-study variance, each with its interval.
Cochran's Q and I squared say how much of the variation between the studies is more than
sampling error, and from three studies a prediction interval says where a new study's effect
might fall. From ten studies Egger's test bears on publication bias. A forest plot draws the
studies and both pools, a funnel plot sets each effect against its standard error with that
axis inverted, and a two-by-two table with a zero or complete cell is refused rather than
continuity-corrected. A row missing a value is left out and listed.

Pooling assumes the studies measure one quantity on the scale the measure names, and that they
are independent, which a column cannot record. A pooled estimate cannot rule out publication
bias: a funnel plot and Egger's test can suggest asymmetry, and only from ten studies, but
neither establishes that small studies reporting nothing are absent. A high I squared says the
studies disagree more than chance explains, and the random-effects pool averages that
disagreement rather than resolving it.

## 24. Bayesian tests

The **Bayesian tests** family answers the questions the t tests ask in the currency of evidence:
how much more likely the data are under an alternative than under a null, and what the
posterior says about the size of the effect.

### Bayesian test

Choose the **Design**: one sample against a hypothesised mean, paired observations, two
independent groups, or a single proportion from counts; a field the design does not take is
refused. The three effect designs report the JZS Bayes factor of Rouder and colleagues, which
integrates the likelihood ratio against a Cauchy prior on the standardised effect whose
**Prior scale** is 0.707 unless you set another, and the posterior of that prior: its mean, its
credible interval at **Level**, and the probability the effect falls inside **Null region**,
the range you count as no practical effect. The proportion design takes **Successes** and
**Trials** under a **Prior alpha** and **Prior beta**, and reports the beta posterior, the
probability the proportion exceeds the hypothesised value, and its Bayes factor by the
Savage–Dickey ratio. A posterior density plot is drawn.

A Bayes factor is evidence under the stated prior, not the probability that either hypothesis
is true, and it is not a p-value: change the prior and the number moves, so report the prior
with it. A credible interval is a statement about the effect given these data and that prior,
and the null region is a choice of what counts as no practical effect, not a fact found in the
data.

## 25. The command line

The same engine runs as a command-line tool called `curvestudio`. It needs Python 3.14 and
[uv](https://docs.astral.sh/uv/); from a checkout of the repository, `uv sync` installs the
dependencies and `uv run curvestudio <command>` runs a command.

The commands:

- `fit` — fit one chosen model, by `--model` id from the catalogue or a `--poly` degree;
  `--json OUT` also writes the full result to a file.
- `autofit` — fit every applicable model and rank them.
- `models` — list the catalogue.
- `audit` — the fit audit: it fits a curve and prints the same checks as the apps, check by
  check (`--cv` adds cross-validation, `--ranking` lets the simpler-model check run).
- `methods` — the methods text.
- `stats` — one subcommand per statistical tool; `curvestudio stats --list` lists them.
- `discern`, `simulate`, `advise` — the three tools that start from a fit.

The `autofit` options used most:

| Option | Meaning |
|---|---|
| `--x` and `--y` | The columns to fit; both are required. |
| `--top` | Show only the N best rows. |
| `--rank-by` | The order of the ranking: `best_overall`, `r2`, `adj_r2`, `rmse`, `aicc`, `bic` or `cv_rmse`. |
| `--weights` | A column of non-negative weights. |
| `--seed` | The seed of the run; the same seed reproduces the same ranking. |
| `--json` | Print the whole result as JSON instead of the table. |

For example: `uv run curvestudio autofit examples/decay.csv --x x --y y --top 5`.

`curvestudio --help` lists every command and its options. Each tool's options are generated
from the same catalogue the apps use, so the command line, the desktop and the web take the
same ones.

## 26. About, licence, projects and policy

CurveStudio is built by **ConcreteInfo** — <https://www.concreteinfo.in> · amit@concreteinfo.in.
The About window and the About page list the other tools we build and maintain, in two groups —
open source (PC Power Calculator, Markdown Converter, GitHub Desktop for Linux) and commercial
software (ConcreteInfo Mix Design Platform, CAMS2) — explain why the desktop app is free and
AGPL, and carry the disclaimer and the privacy/fair-use policy in full. Three example datasets
ship with the app: `example.csv` (age against strength), `example-decay.csv` (first-order decay)
and `example-kinetics.csv` (enzyme kinetics), so no single discipline leads. In short:

- A fit describes agreement with *your* sample. It is not proof of a physical law, code
  compliance or safety — verify anything that matters against the standard and a second method.
- Desktop data stays on your machine: the app works fully offline with no account, and on
  first launch and after an upgrade it sends one anonymous install record (version,
  operating system, package type) so we know how many installations exist — Edit →
  Preferences → Privacy turns it off. Nothing else ever leaves your computer. On the web
  your datasets are stored as the whole table you uploaded, and your fits too, in your
  account only to provide the service; deleting a dataset, a fit or your account
  removes them. Activating a licence sends the account id and the licence key to
  ConcreteInfo's licensing service, which stores nothing else about the account.

### Feedback

Help → Send feedback… (desktop) and Give feedback in the web app's profile open a short
form: what works, what is wrong or missing, and an optional contact address. Sending it
e-mails the message to the team — nothing else leaves your machine or your account, and
the app keeps working offline without it.

### Costs

The desktop app is free, and it stays free. It is AGPL-3.0-licensed, needs no account, and
runs offline.
The hosted web app is free to use until 26 January 2027. From 27 January 2027 it costs ₹99 a
month, which covers hosting. Your datasets stay in your account either way, and they are not
sold or shared for advertising.
Subscriptions are handled by Razorpay's own checkout page (UPI, cards, netbanking): the
profile's manage-subscription page hands you the link and reads the subscription's state.
Self-hosting the web app under the same AGPL licence costs nothing; the fee applies only to
the hosted service.

### Your profile

The profile page shows your plan and its quota meters — datasets, storage, stored fits and
Auto-fit runs per day — and lets you activate or release a licence key. It also carries the
error-report toggle that decides whether the web app sends captured error reports.

### Licences

- CurveStudio: AGPL-3.0-or-later.
- Qt / PySide6 (desktop): LGPL-3.0.
- NumPy, SciPy, SymPy, pandas: BSD-3-Clause.
- pyqtgraph: MIT.
- Inter and JetBrains Mono typefaces: SIL Open Font License 1.1.
- Lucide icons: ISC.
- The model library follows the published forms of the equations it implements; the details
  report names the source for each family.

Version and source-code links are on the About page.

### The admin console

A self-hosted or hosted deployment has an admin console at /admin for its operator: an
overview of the service, the user and install records, the captured error reports, the audit
log, the system settings and plan management.
