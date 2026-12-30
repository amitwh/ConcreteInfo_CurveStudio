"""Request and response bodies. Timestamps serialise as ISO 8601 with the +05:30 offset."""

import re
import uuid
from typing import Annotated, Any, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from curvestudio.discovery import AutoFitResult, CustomModelDefinition, RankBy, RankedFit
from curvestudio.tools.stats import ToolInfo, ToolResult
from curvestudio.workflow.spec import MAX_SEED
from curvestudio_api.passwords import weakness
from curvestudio_api.timeutil import IstDatetime

_LOGIN_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s.]+")
_REGISTER_EMAIL = re.compile(r"[^@\s<>]+@[^@\s<>]+\.[^@\s<>]{2,}")


def _require_utf8(value: str) -> str:
    """Reject text that cannot be encoded (a lone surrogate from a JSON ``\\ud800`` escape)."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("contains characters that are not valid text") from exc
    return value


def _normalise(value: str, pattern: re.Pattern[str]) -> str:
    email = _require_utf8(value).strip().lower()
    if len(email) > 254 or not pattern.fullmatch(email):
        raise ValueError("not a valid email address")
    return email


Email = Annotated[str, AfterValidator(lambda v: _normalise(v, _LOGIN_EMAIL))]
RegisterEmail = Annotated[str, AfterValidator(lambda v: _normalise(v, _REGISTER_EMAIL))]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _secret_utf8(value: SecretStr) -> SecretStr:
    _require_utf8(value.get_secret_value())
    return value


def password_problem(password: SecretStr, email: str) -> str | None:
    """The shared password policy (registration and reset must never drift apart)."""
    _secret_utf8(password)
    return weakness(password.get_secret_value(), email)


class RegisterIn(_Body):
    email: RegisterEmail
    password: SecretStr = Field(min_length=10, max_length=128)
    name: Annotated[str, AfterValidator(_require_utf8)] = Field(default="", max_length=100)

    @field_validator("password")
    @classmethod
    def _password_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)

    @model_validator(mode="after")
    def _password_policy(self) -> RegisterIn:
        problem = password_problem(self.password, self.email)
        if problem is not None:
            raise ValueError(problem)
        return self


class LoginIn(_Body):
    email: Email
    password: SecretStr = Field(min_length=1, max_length=128)

    @field_validator("password")
    @classmethod
    def _password_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)


class RefreshIn(_Body):
    refresh_token: str = Field(min_length=1, max_length=512)


class OAuthProvidersOut(BaseModel):
    providers: list[str]


class OAuthExchangeIn(_Body):
    code: str = Field(min_length=1, max_length=512)


class TokenOut(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class VerifyEmailIn(_Body):
    token: str = Field(min_length=1, max_length=512)


class ResendVerificationIn(_Body):
    email: Email


class ForgotPasswordIn(_Body):
    email: Email


class ResetPasswordIn(_Body):
    """The token names the account, so the weakness check runs in the handler, where the
    address is known; the length floor is enforced here."""

    token: str = Field(min_length=1, max_length=512)
    new_password: SecretStr = Field(min_length=10, max_length=128)

    @field_validator("new_password")
    @classmethod
    def _password_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)


class MeUpdateIn(_Body):
    name: str

    @field_validator("name")
    @classmethod
    def _name_text(cls, value: str) -> str:
        """Spaces are dropped; the rest may be empty (clears the name), at most 100 chars."""
        value = _require_utf8(value).strip()
        if len(value) > 100:
            raise ValueError("the name must be at most 100 characters")
        return value


class PreferencesUpdateIn(_Body):
    """The preferences to change; a key that is not named keeps its value."""

    error_reports: bool | None = None
    report_byline: bool | None = None

    @model_validator(mode="after")
    def _names_a_preference(self) -> PreferencesUpdateIn:
        if self.error_reports is None and self.report_byline is None:
            raise ValueError("at least one preference is required")
        return self


class PasswordChangeIn(_Body):
    """The current password proves who is asking; ``refresh_token`` names the one session
    that stays signed in once the password has changed. The policy on ``new_password`` runs
    in the handler, where the address is known."""

    current_password: SecretStr = Field(min_length=1, max_length=128)
    new_password: SecretStr = Field(min_length=10, max_length=128)
    refresh_token: str = Field(min_length=1, max_length=512)

    @field_validator("current_password", "new_password")
    @classmethod
    def _password_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)


class DeleteMeIn(_Body):
    """Deleting the account needs both the typed phrase and the account password."""

    confirm: str
    password: SecretStr = Field(min_length=1, max_length=128)

    @field_validator("password")
    @classmethod
    def _password_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)


class EmailVerificationOut(BaseModel):
    email: str
    verified: bool


class MessageOut(BaseModel):
    message: str


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    name: str
    created_at: IstDatetime
    email_verified: bool


class PlanOut(BaseModel):
    name: str
    max_datasets: int
    max_dataset_bytes: int
    max_fits: int
    # Reported beside the three limits above, which come from the plan row; this one also
    # comes from a setting, so the handler fills it in.
    max_autofits_per_day: int


class UsageOut(BaseModel):
    datasets: int
    dataset_bytes: int
    fits: int
    # Auto-fit runs started today (IST), the count the daily allowance is compared with.
    autofits_today: int


class PreferencesOut(BaseModel):
    error_reports: bool
    report_byline: bool


LicenceStatus = Literal["active", "expired", "released"]
"""Where an entitlement stands: live, lapsed past its grace, or given back."""


class LicenceOut(BaseModel):
    """The account's licence entitlement (``licences.py``). ``plan_code`` is what the portal
    sold (the plan's feature flag) and ``plan`` the CurveStudio plan it maps to;
    ``expires_at`` is ``None`` on a lifetime licence, and ``portal_url`` is where another
    one can be bought (empty when unset)."""

    id: uuid.UUID
    plan_code: str
    plan: str
    status: LicenceStatus
    expires_at: IstDatetime | None
    grace_until: IstDatetime | None
    last_checked_at: IstDatetime | None
    portal_url: str


class LicenceActivateIn(_Body):
    """A licence key bought in the AppLicense portal, pasted into the profile."""

    key: SecretStr = Field(min_length=1, max_length=200)

    @field_validator("key")
    @classmethod
    def _key_text(cls, value: SecretStr) -> SecretStr:
        return _secret_utf8(value)


class LicenceActivatedOut(LicenceOut):
    """What activating answers: the entitlement, and what the activation had to release."""

    message: str = ""


class BillingOut(BaseModel):
    """Whether this installation sells plans, and where. ``/me`` carries it only while the
    licence connector is configured, so the profile knows the Upgrade link's target (empty
    when no portal is set)."""

    portal_url: str


class MeOut(UserOut):
    role: Literal["member", "admin"]
    preferences: PreferencesOut
    last_login_at: IstDatetime | None
    plan: PlanOut
    usage: UsageOut
    # The account's licence entitlement; ``None`` while billing is off or none was activated.
    licence: LicenceOut | None = None
    # The connector's presence; ``None`` hides the licence controls on the profile.
    billing: BillingOut | None = None


class HealthOut(BaseModel):
    status: Literal["ok"]
    database: Literal["ok"]
    version: str


class ReadyOut(BaseModel):
    status: Literal["ready"]


class IssueOut(BaseModel):
    code: str
    severity: Literal["error", "warning"]
    message: str
    rows: list[int] = []


class DatasetOut(BaseModel):
    id: uuid.UUID
    name: str
    n_rows: int
    columns: list[str]
    x_column: str
    y_column: str
    weight_column: str | None
    issues: list[IssueOut]
    created_at: IstDatetime


class PointsOut(BaseModel):
    """Stride-sampled points; ``w`` is ``None`` when the dataset has no weights."""

    n_total: int
    x: list[float]
    y: list[float]
    w: list[float] | None


class TableColumnOut(BaseModel):
    """One column of a dataset's table.

    ``kind`` is ``number`` or ``text``; ``n_missing`` counts the column's blank cells (empty
    or spaces only). The x, y and weight column are always ``number`` with none missing.
    """

    name: str
    kind: Literal["number", "text"]
    n_missing: int


class DatasetDetailOut(DatasetOut):
    points: PointsOut | None
    # Whether the dataset keeps its table's other columns, and every column of the table with
    # its kind. A dataset stored before the table was kept says ``false`` and lists its x, y
    # and weight column alone.
    table_stored: bool
    table_columns: list[TableColumnOut]


class StatsToolsOut(BaseModel):
    """The statistics catalogue: every family, and every tool as the core describes it."""

    families: list[tuple[str, str]]
    tools: list[ToolInfo]


class StatResultSummaryOut(BaseModel):
    """One stored statistical result as a listing shows it: no result body."""

    id: uuid.UUID
    tool: str
    title: str
    dataset_id: uuid.UUID | None
    created_at: IstDatetime


class StatResultOut(BaseModel):
    """One stored statistical result: the choices as sent and the result the core returned."""

    id: uuid.UUID
    tool: str
    title: str
    dataset_id: uuid.UUID | None
    request: dict[str, Any]
    result: ToolResult
    created_at: IstDatetime


class ProgressOut(BaseModel):
    """A running Auto-fit job's progress: counts, and the best rows found so far."""

    done: int
    total: int
    converged: int
    failed: int
    skipped: int
    elapsed_s: float
    top: list[RankedFit]
    partial: bool = False


class JobOut(BaseModel):
    """A job. ``result_ref`` is set when the job succeeds: the fit it stored (``fit``,
    ``open_row``), the Auto-fit run (``autofit``), the statistical result (``discern``,
    ``simulate``, ``advise``) or, for a cross-validation (``audit``), the dataset it ran on:
    its result is stored on the fit, which is then ``result_id``."""

    id: uuid.UUID
    kind: Literal["fit", "autofit", "open_row", "audit", "discern", "simulate", "advise"]
    status: Literal["queued", "running", "succeeded", "failed", "cancelled"]
    dataset_id: uuid.UUID
    spec: dict[str, Any]
    result_ref: uuid.UUID | None
    result_id: uuid.UUID | None = None
    progress: ProgressOut | None = None
    error_code: str | None
    error_message: str | None
    created_at: IstDatetime
    started_at: IstDatetime | None
    finished_at: IstDatetime | None


class JobCreatedOut(BaseModel):
    job_id: uuid.UUID


class FitSummaryOut(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    status: str
    spec: dict[str, Any]
    created_at: IstDatetime


class PredictIn(_Body):
    x: list[float] = Field(max_length=100_000)
    band: Literal["confidence", "prediction"] | None = None


Verdict = Literal["pass", "caution", "fail", "not_applicable"]
"""What a check's evidence says. ``not_applicable``: the check had no number to read."""


class AuditCheckOut(BaseModel):
    """One check of a fit's audit. ``title`` states what was found; ``statistic`` is the number
    the verdict turned on and ``threshold`` the rule that turned it, both as text;
    ``next_step`` is set for a check that needs a look."""

    id: str
    title: str
    verdict: Verdict
    statistic: str | None
    threshold: str | None
    evidence: str
    explanation: str
    next_step: str | None


class SimplerModelOut(BaseModel):
    """A ranked model that fits as well with fewer parameters. ``delta_aicc`` is its distance
    from the best model's AICc."""

    model_id: str
    name: str
    n_parameters: int
    delta_aicc: float | None
    cv_rmse: float | None


class ExcludedRowOut(BaseModel):
    """A row of the fit's data that takes part in no check, and why (``index`` is 0-based)."""

    index: int
    reason: str


class FitAuditOut(BaseModel):
    """The audit of one stored fit. ``checks`` come in a fixed order and ``overall`` is the
    worst of their verdicts; ``summary`` is a sentence or two for a banner and
    ``methods_fragment`` what a methods paragraph can carry as it stands. ``simpler_model`` is
    set only when that check reads ``caution``; ``n_observations`` counts the rows that took
    part and ``excluded`` lists the rest."""

    checks: list[AuditCheckOut]
    overall: Verdict
    summary: str
    methods_fragment: str
    simpler_model: SimplerModelOut | None
    n_observations: int
    n_parameters: int
    excluded: list[ExcludedRowOut]


class MethodsTextOut(BaseModel):
    """The methods text of one fit in one style. ``citation_curvestudio`` cites the software and
    ``citation_model`` the model's sources, one per string. ``to_complete`` lists what only the
    author can write and ``missing`` what the text needed and did not get: each entry is a
    code, a colon and a sentence."""

    paragraph: str
    equation: str
    table: str
    citation_curvestudio: str
    citation_model: list[str]
    to_complete: list[str]
    missing: list[str]


class FitMethodsOut(BaseModel):
    """The methods text of one fit in three styles: the paragraph is the same in each (escaped
    for LaTeX in that one); the equation and the table are laid out for each."""

    text: MethodsTextOut
    markdown: MethodsTextOut
    latex: MethodsTextOut


class CrossValidationIn(_Body):
    """How to cross-validate a fit: in ``folds`` folds (5 by default), or ``"loo"`` to leave one
    point out at a time. A count below 2 is refused before a job is queued, with the code the
    tools use (``INVALID_FOLDS``); one the data cannot bear (more folds than points) fails the
    job with the same code."""

    folds: int | Literal["loo"] = 5


class AutoFitRequest(_Body):
    """Settings of one Auto-fit run. The server sets the time limits and the worker count."""

    rank_by: RankBy = RankBy.BEST_OVERALL
    families: list[Annotated[str, Field(min_length=1, max_length=100)]] | None = Field(
        default=None, min_length=1, max_length=50
    )
    exhaustive: bool = False
    max_parameters: int | None = Field(default=None, ge=1, le=10)
    n_starts: int = Field(default=8, ge=1, le=8)
    cv_folds: int = Field(default=5, ge=2, le=10)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)
    curve_top_n: int = Field(default=5, ge=1, le=10)
    custom_models: list[CustomModelDefinition] = Field(default_factory=list, max_length=10)


class AutofitSummaryOut(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    created_at: IstDatetime
    best_model_id: str | None
    n_candidates: int
    rank_by: RankBy


class AutofitOut(AutofitSummaryOut):
    """A stored Auto-fit run. ``result.ranked`` follows ``rank_by``; ``partial`` is true when
    the run was stopped at its time budget, so some candidates were never fitted."""

    partial: bool
    result: AutoFitResult


class OpenRowOut(JobCreatedOut):
    """``fit_id`` is set when the row was opened before: the fit already exists."""

    fit_id: uuid.UUID | None = None
