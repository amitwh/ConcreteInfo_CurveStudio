/**
 * The anonymous home page at `/`.
 *
 * One long marketing page in the CMDApp landing language: a two-column hero with
 * the rotating showcase stage, the trust strip, the way the analysis is done today
 * beside the way it can be done, the three pillars, how it works, who it is for, the
 * model library, the fits you can reproduce, the fit audit and the methods text, the
 * statistics that matter, the auto-fit ranking, the research requirements, the use
 * cases, the desktop/web split, the other ConcreteInfo projects, the source and
 * releases, the FAQ, the sign-in card, and a closing CTA and footer. The public header
 * that frames it all lives in `App.tsx`.
 *
 * Every illustration is a hand-authored inline SVG (no Plotly, no downloaded images) so
 * the page stays still, same-origin and cheap. Equations use the mono font; the single
 * accent colour is reserved for emphasis, leaves and buttons.
 */

import {
  Fragment,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactElement,
  type ReactNode,
  type RefObject,
  type SubmitEvent,
} from "react";
import { Layers, ListChecks, MonitorSmartphone, ScrollText } from "lucide-react";
import { Link, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../api/auth";
import { api, ApiError } from "../api/client";
import { GitHubIcon, LinkedInIcon } from "../components/BrandIcons";
import { Modal } from "../components/Modal";
import { OAuthButtons } from "../components/OAuthButtons";
import { errorText } from "../components/States";
import { FeedbackForm } from "./FeedbackPanel";
import otherProjects from "../content/other-projects.json";
import {
  COMPARISON_HEADINGS,
  CONTACT_EMAIL,
  CURVESTUDIO_ITEMS,
  DESKTOP_APP_POINTS,
  EQUATIONS,
  FAQ,
  FIT_AUDIT_SENTENCE,
  FIT_AUDIT_TITLE,
  FIT_CHART,
  FIT_MODELS,
  FIT_NOISE,
  FIT_TOOLS_SENTENCE,
  GALLERY_LEDE,
  GITHUB_EYEBROW,
  GITHUB_HEADING,
  GITHUB_LEDE,
  GITHUB_RELEASES_BUTTON,
  GITHUB_REPO_BUTTON,
  HERO_EYEBROW,
  HERO_HEADLINE,
  HERO_LEDE,
  HERO_RELEASES_LINK,
  HERO_REPO_LINK,
  HERO_STATS,
  ISSUES_URL,
  LATEST_RELEASE,
  LICENCE_URL,
  METHODS_TEXT_SENTENCE,
  METHODS_TEXT_TITLE,
  MODEL_CATEGORIES,
  MORE_EQUATIONS_CHIP,
  PERSONAS,
  PILLARS,
  PRIOR_ART_SENTENCE,
  PRIOR_ART_URL,
  PRODUCT_LINE,
  RANK_ROWS,
  RELEASE_CARD_NOTE,
  RELEASE_CARD_TITLE,
  RELEASE_CHECKSUMS_NOTE,
  RELEASE_PAGE_LINK,
  releaseAssetUrl,
  RELEASES_URL,
  REPO_CARD_NOTE,
  REPO_CARD_TITLE,
  REPO_CONTENTS,
  REPO_CLONE,
  REPO_FACTS,
  REPO_ISSUES_LINK,
  REPO_LICENCE_LINK,
  REPO_SOURCE_LINK,
  REPO_URL,
  REQUIREMENTS,
  SPLIT_HEADINGS,
  STEPS,
  STATISTICS_FAMILIES,
  STATISTICS_TOOLS_SENTENCE,
  STATISTICS_TOOLS_TITLE,
  STAT_ROWS,
  TODAY_ITEMS,
  USE_CASES,
  WEB_APP_POINTS,
  type FitModel,
} from "../content/homepage";
import { BrochureButton } from "../lib/brochure/BrochureButton";
import { SHOWCASE_SLIDES, Showcase } from "./home/showcase";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const RESEND_NOTE = "if an unverified account exists, a new verification email has been sent.";

/** ConcreteInfo's company page, as the footer's social row links it. */
const LINKEDIN_URL = "https://in.linkedin.com/company/concreteinfo";

/** The short name each release build is listed under in the footer's Downloads column. */
const DOWNLOAD_LABELS: Record<string, string> = {
  installer: "Windows installer",
  "portable zip": "Windows portable zip",
  AppImage: "Linux AppImage",
  tarball: "Linux tarball",
  "Debian package": "Linux .deb",
};

/** The API redirects failed social sign-ins back with ?oauth_error=<reason>. */
const OAUTH_ERRORS: Record<string, string> = {
  state: "your sign-in session expired or was opened in another tab — please try again",
  provider: "the provider could not complete sign-in — please try again",
  email_in_use:
    "An account with this e-mail already exists. Sign in the way you created it, or reset its password.",
  email_unverified:
    "Microsoft could not confirm this e-mail address. Confirm it with Microsoft, or sign in another way.",
};

const OAUTH_ERROR_FALLBACK = "social sign-in could not be completed; try again";

/** Client-side checks mirroring the server, so obvious mistakes never reach the API. */
function clientSideAuthErrors(email: string, password: string): string | null {
  if (!EMAIL_RE.test(email)) return "enter a valid email address";
  if (password.length < 10 || password.length > 128)
    return "the password must be between 10 and 128 characters";
  return null;
}

/** The API rejects an unverified sign-in with 403 + detail.code (see openapi.json). */
function isEmailNotVerified(error: unknown): error is ApiError {
  return (
    error instanceof ApiError &&
    error.status === 403 &&
    (error.detail as { code?: string } | null)?.code === "EMAIL_NOT_VERIFIED"
  );
}

function SectionHead({
  eyebrow,
  title,
  lede,
}: {
  eyebrow: string;
  title: ReactNode;
  lede?: ReactNode;
}): ReactElement {
  return (
    <div className="hp-sec-head">
      <p className="hp-eyebrow">{eyebrow}</p>
      <h2>{title}</h2>
      {lede !== undefined && <p className="hp-lede">{lede}</p>}
    </div>
  );
}

function Sketch({ kind }: { kind: "upload" | "rank" | "inspect" | "export" }): ReactElement {
  if (kind === "upload") {
    return (
      <svg className="hp-sketch" viewBox="0 0 160 96" aria-hidden="true" focusable="false">
        <rect x="20" y="18" width="62" height="62" rx="6" fill="none" stroke="var(--border-strong)" />
        <path d="M34 34h34M34 46h34M34 58h22" stroke="var(--border-strong)" strokeWidth="2" strokeLinecap="round" />
        <path d="M124 64V30M114 40l10-10 10 10" fill="none" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
        <path d="M104 72h40" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" />
      </svg>
    );
  }
  if (kind === "rank") {
    return (
      <svg className="hp-sketch" viewBox="0 0 160 96" aria-hidden="true" focusable="false">
        {[0, 1, 2, 3, 4].map((row) => (
          <g key={row}>
            <circle cx="24" cy={20 + row * 14} r="5" fill={row === 0 ? "var(--accent)" : "var(--accent-weak)"} />
            <text x={24} y={23 + row * 14} textAnchor="middle" fontSize="6" fill={row === 0 ? "#fff" : "var(--accent)"}>
              {row + 1}
            </text>
            <rect x="38" y={16 + row * 14} width={86 - row * 12} height="8" rx="4" fill={row === 0 ? "var(--accent)" : "var(--border)"} opacity={row === 0 ? 1 : 0.9} />
          </g>
        ))}
      </svg>
    );
  }
  if (kind === "inspect") {
    return (
      <svg className="hp-sketch" viewBox="0 0 160 96" aria-hidden="true" focusable="false">
        <path d="M24 14v66h122" fill="none" stroke="var(--border-strong)" strokeWidth="1.5" />
        <path d="M28 66 C56 62 74 46 96 34 C112 26 126 22 142 20" fill="none" stroke="var(--accent)" strokeWidth="2" />
        <path d="M28 74 C56 68 74 50 96 40 C112 33 126 30 142 28" fill="none" stroke="var(--accent)" strokeWidth="1" opacity="0.55" />
        <path d="M28 58 C56 56 74 42 96 28 C112 20 126 16 142 14" fill="none" stroke="var(--accent)" strokeWidth="1" opacity="0.55" />
        <g fill="var(--accent)">
          <circle cx="44" cy="64" r="2.4" />
          <circle cx="68" cy="52" r="2.4" />
          <circle cx="92" cy="38" r="2.4" />
          <circle cx="116" cy="27" r="2.4" />
          <circle cx="138" cy="21" r="2.4" />
        </g>
      </svg>
    );
  }
  return (
    <svg className="hp-sketch" viewBox="0 0 160 96" aria-hidden="true" focusable="false">
      <rect x="28" y="14" width="62" height="68" rx="6" fill="none" stroke="var(--border-strong)" />
      <path d="M40 30h38M40 42h38M40 54h26" stroke="var(--border-strong)" strokeWidth="2" strokeLinecap="round" />
      <path d="M124 26v40M114 56l10 10 10-10" fill="none" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M104 80h40" stroke="var(--accent)" strokeWidth="2.5" strokeLinecap="round" />
    </svg>
  );
}

/* ---- "Fits you can reproduce" gallery ------------------------------------------------ */

interface FitChart {
  curve: string;
  band: string;
  points: Array<{ cx: number; cy: number }>;
  xTicks: Array<{ x: number; label: string }>;
  yTicks: Array<{ y: number; label: string }>;
  axisX: number;
  axisY: number;
}

function buildFitChart(model: FitModel): FitChart {
  const [x0, x1] = model.domain;
  const samples = 72;
  const xs = Array.from({ length: samples + 1 }, (_, i) => x0 + ((x1 - x0) * i) / samples);
  const ys = xs.map((x) => model.f(x));
  const span = Math.max(...ys) - Math.min(...ys) || 1;

  const pointXs = FIT_NOISE.map((_, i) => x0 + ((x1 - x0) * (i + 0.5)) / FIT_NOISE.length);
  const pointYs = pointXs.map((x, i) => model.f(x) + FIT_NOISE[i]! * span);
  const bandHalf = (x: number): number =>
    span * (0.028 + (0.02 * Math.abs(x - (x0 + x1) / 2)) / ((x1 - x0) / 2));
  const lower = xs.map((x, i) => ys[i]! - bandHalf(x));
  const upper = xs.map((x, i) => ys[i]! + bandHalf(x));

  const yMin = Math.min(...ys, ...pointYs, ...lower);
  const yMax = Math.max(...ys, ...pointYs, ...upper);
  const pad = (yMax - yMin) * 0.08 || 1;
  const lo = yMin - pad;
  const hi = yMax + pad;

  const plotW = FIT_CHART.width - FIT_CHART.left - FIT_CHART.right;
  const plotH = FIT_CHART.height - FIT_CHART.top - FIT_CHART.bottom;
  const px = (x: number): number => FIT_CHART.left + ((x - x0) / (x1 - x0)) * plotW;
  const py = (y: number): number =>
    FIT_CHART.height - FIT_CHART.bottom - ((y - lo) / (hi - lo)) * plotH;
  const command = (x: number, y: number, first: boolean): string =>
    `${first ? "M" : "L"}${px(x).toFixed(1)} ${py(y).toFixed(1)}`;

  const curve = xs.map((x, i) => command(x, ys[i]!, i === 0)).join(" ");
  const band = [
    ...xs.map((x, i) => command(x, upper[i]!, i === 0)),
    ...xs
      .map((x, i) => ({ x, y: lower[i]! }))
      .reverse()
      .map((point) => command(point.x, point.y, false)),
    "Z",
  ].join(" ");

  const xTicks = [0, 1, 2, 3, 4, 5].map((step) => {
    const x = x0 + ((x1 - x0) * step) / 5;
    return { x: px(x), label: String(Math.round(x)) };
  });
  const yTicks = [0, 1, 2, 3, 4].map((step) => {
    const y = lo + ((hi - lo) * step) / 4;
    return { y: py(y), label: String(Math.round(y)) };
  });

  return {
    curve,
    band,
    points: pointXs.map((x, i) => ({ cx: px(x), cy: py(pointYs[i]!) })),
    xTicks,
    yTicks,
    axisX: FIT_CHART.height - FIT_CHART.bottom,
    axisY: FIT_CHART.left,
  };
}

const AICC_ROWS = [
  { name: "Exp. decay", delta: 0, aicc: "−182.4" },
  { name: "Logistic", delta: 10.6, aicc: "−171.8" },
  { name: "Langmuir", delta: 14.2, aicc: "−168.2" },
  { name: "Gaussian", delta: 27.7, aicc: "−154.7" },
  { name: "Power law", delta: 41.1, aicc: "−141.3" },
] as const;

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/** `inView` starts true when there is no IntersectionObserver (tests, very old
 *  browsers), so nothing is ever left hidden without JS. */
function useInView<T extends HTMLElement>(): [RefObject<T | null>, boolean] {
  const ref = useRef<T>(null);
  const [inView, setInView] = useState(typeof IntersectionObserver === "undefined");

  useEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    const element = ref.current;
    if (element === null) return;
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((entry) => entry.isIntersecting)) {
          setInView(true);
          observer.disconnect();
        }
      },
      { threshold: 0.35 },
    );
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  return [ref, inView];
}

/** Counts from zero to `target` once `active`; reduced motion (and environments without
 *  IntersectionObserver or rAF) shows the final value immediately. */
function useCountUp(target: number, active: boolean): number {
  const animate =
    typeof IntersectionObserver !== "undefined" &&
    typeof requestAnimationFrame === "function" &&
    !prefersReducedMotion();
  const [value, setValue] = useState(animate ? 0 : target);

  useEffect(() => {
    if (!animate) {
      setValue(target);
      return;
    }
    if (!active) return;
    const start = performance.now();
    let frame = 0;
    const step = (now: number): void => {
      const progress = Math.min(1, (now - start) / 900);
      const eased = 1 - (1 - progress) ** 3;
      setValue(Math.round(target * eased));
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, active, animate]);

  return value;
}

function CountUp({
  target,
  prefix = "",
  suffix = "",
}: {
  target: number;
  prefix?: string;
  suffix?: string;
}): ReactElement {
  const [ref, inView] = useInView<HTMLSpanElement>();
  const value = useCountUp(target, inView);
  return (
    <span ref={ref}>
      {prefix}
      {value.toLocaleString("en-IN")}
      {suffix}
    </span>
  );
}

function FitGallery(): ReactElement {
  const fallback = FIT_MODELS[0]!;
  const [selected, setSelected] = useState(fallback.id);
  const model = FIT_MODELS.find((item) => item.id === selected) ?? fallback;
  const chart = useMemo(() => buildFitChart(model), [model]);

  return (
    <>
      <div className="hp-chips" role="group" aria-label="Model families">
        {FIT_MODELS.map((item) => {
          const active = item.id === model.id;
          return (
            <button
              key={item.id}
              type="button"
              className={active ? "hp-chip hp-chip--active" : "hp-chip"}
              aria-pressed={active}
              onClick={() => setSelected(item.id)}
            >
              {item.name}
            </button>
          );
        })}
      </div>

      <div className="hp-fits">
        <figure className="hp-card hp-fits__figure">
          <svg
            viewBox={`0 0 ${FIT_CHART.width} ${FIT_CHART.height}`}
            aria-hidden="true"
            focusable="false"
          >
            <g stroke="var(--border)" strokeWidth="1">
              {chart.yTicks.map((tick) => (
                <line
                  key={`gy-${tick.label}`}
                  x1={FIT_CHART.left}
                  x2={FIT_CHART.width - FIT_CHART.right}
                  y1={tick.y}
                  y2={tick.y}
                />
              ))}
              {chart.xTicks.map((tick) => (
                <line
                  key={`gx-${tick.label}`}
                  x1={tick.x}
                  x2={tick.x}
                  y1={FIT_CHART.top}
                  y2={chart.axisX}
                />
              ))}
            </g>
            <g fill="var(--muted)" fontSize="11">
              {chart.xTicks.map((tick) => (
                <text
                  key={`tx-${tick.label}`}
                  x={tick.x}
                  y={chart.axisX + 18}
                  textAnchor="middle"
                >
                  {tick.label}
                </text>
              ))}
              {chart.yTicks.map((tick) => (
                <text
                  key={`ty-${tick.label}`}
                  x={FIT_CHART.left - 8}
                  y={tick.y + 4}
                  textAnchor="end"
                >
                  {tick.label}
                </text>
              ))}
            </g>
            <line
              x1={FIT_CHART.left}
              x2={FIT_CHART.width - FIT_CHART.right}
              y1={chart.axisX}
              y2={chart.axisX}
              stroke="var(--border-strong)"
            />
            <line
              x1={chart.axisY}
              x2={chart.axisY}
              y1={FIT_CHART.top}
              y2={chart.axisX}
              stroke="var(--border-strong)"
            />
            <path
              key={`band-${model.id}`}
              className="hp-fits__band"
              d={chart.band}
              fill="var(--accent)"
              fillOpacity="0.1"
            />
            <g key={`points-${model.id}`} className="hp-fits__points" fill="var(--accent)">
              {chart.points.map((point) => (
                <circle
                  key={`${point.cx}-${point.cy}`}
                  cx={point.cx}
                  cy={point.cy}
                  r="3"
                  opacity="0.85"
                />
              ))}
            </g>
            <path
              key={`curve-${model.id}`}
              className="hp-fits__curve"
              d={chart.curve}
              pathLength={1}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.2"
              strokeLinecap="round"
            />
          </svg>
        </figure>

        <div className="hp-card hp-fits__detail">
          <h3 className="hp-fits__name">{model.name}</h3>
          <code className="hp-fits__equation">{model.equation}</code>
          <dl className="hp-fits__stats">
            <div>
              <dt>R²</dt>
              <dd>{model.r2}</dd>
            </div>
            <div>
              <dt>RMSE</dt>
              <dd>{model.rmse}</dd>
            </div>
          </dl>
          <p>
            <strong>Where you meet it:</strong> {model.note}
          </p>
        </div>
      </div>
    </>
  );
}

function AiccChart(): ReactElement {
  const labelW = 86;
  const maxBar = 190;
  const maxDelta = AICC_ROWS[AICC_ROWS.length - 1]?.delta ?? 1;
  return (
    <figure className="hp-card hp-figure hp-aicc">
      <svg viewBox="0 0 340 170" aria-hidden="true" focusable="false">
        {AICC_ROWS.map((row, index) => {
          const y = 14 + index * 32;
          const width = Math.max(2, (row.delta / maxDelta) * maxBar);
          return (
            <g key={row.name}>
              <text x="0" y={y + 12} fontSize="10.5" fill="var(--muted)">
                {row.name}
              </text>
              <rect
                x={labelW}
                y={y}
                width={maxBar}
                height="16"
                rx="4"
                fill="var(--border)"
                opacity="0.35"
              />
              <rect
                className="hp-aicc__bar"
                x={labelW}
                y={y}
                width={width}
                height="16"
                rx="4"
                fill="var(--accent)"
                opacity={row.delta === 0 ? 1 : 0.45}
              />
              <text
                x={labelW + maxBar + 6}
                y={y + 12}
                fontSize="10"
                fill="var(--muted)"
                fontFamily="var(--font-mono)"
              >
                {row.aicc}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>ΔAICc against the best model. Lower is better.</figcaption>
    </figure>
  );
}

export function HomePage(): ReactElement {
  const { login } = useAuth();
  const navigate = useNavigate();
  const { hash, search } = useLocation();
  const oauthError = new URLSearchParams(search).get("oauth_error");
  const oauthMessage =
    oauthError === null ? null : (OAUTH_ERRORS[oauthError] ?? OAUTH_ERROR_FALLBACK);
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [unverified, setUnverified] = useState<string | null>(null);
  const [feedbackOpen, setFeedbackOpen] = useState(false);
  const [resendNote, setResendNote] = useState<string | null>(null);
  const [resendError, setResendError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  /** The showcase slide the hero's claim line follows. */
  const [slide, setSlide] = useState(0);
  const mainRef = useRef<HTMLElement>(null);

  // Reveal each band once as it scrolls into view. The `hp-reveal` class is only applied
  // when IntersectionObserver exists, so tests and no-observer browsers never start with
  // hidden content. Respects prefers-reduced-motion in CSS.
  useLayoutEffect(() => {
    if (typeof IntersectionObserver === "undefined") return;
    // Every band, including the trust strip, which sits in its own wrapper.
    const sections = Array.from(
      mainRef.current?.querySelectorAll<HTMLElement>("section") ?? [],
    );
    for (const section of sections) section.classList.add("hp-reveal");
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (!entry.isIntersecting) continue;
          entry.target.classList.add("is-visible");
          observer.unobserve(entry.target);
        }
      },
      { threshold: 0.08, rootMargin: "0px 0px -48px 0px" },
    );
    for (const section of sections) observer.observe(section);
    return () => observer.disconnect();
  }, []);

  // The header links carry a hash; scroll to it whenever it changes.
  useEffect(() => {
    if (hash === "") return;
    const target = document.getElementById(hash.slice(1));
    target?.scrollIntoView?.({
      behavior: prefersReducedMotion() ? "auto" : "smooth",
      block: "start",
    });
  }, [hash]);

  // A failed social sign-in lands back here with ?oauth_error=<reason>. Show it once,
  // then take it (and any spent exchange code) out of the address bar so a reload does
  // not repeat the message.
  useEffect(() => {
    const params = new URLSearchParams(search);
    if (!params.has("oauth_error") && !params.has("code")) return;
    params.delete("oauth_error");
    params.delete("code");
    const query = params.toString();
    const next = `${window.location.pathname}${query === "" ? "" : `?${query}`}${window.location.hash}`;
    window.history.replaceState(window.history.state, "", next);
  }, [search]);

  const onSubmit = async (event: SubmitEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    setError(null);
    setUnverified(null);
    setResendNote(null);
    setResendError(null);
    const invalid = clientSideAuthErrors(email, password);
    if (invalid !== null) {
      setError(invalid);
      return;
    }
    setBusy(true);
    try {
      await login(email, password);
      navigate("/", { replace: true });
    } catch (err) {
      if (isEmailNotVerified(err)) {
        setUnverified(err.message);
      } else {
        setError(
          err instanceof ApiError ? err.message : errorText(err, "sign-in failed; try again"),
        );
      }
    } finally {
      setBusy(false);
    }
  };

  const onResend = async (): Promise<void> => {
    if (!EMAIL_RE.test(email)) return;
    setResendNote(null);
    setResendError(null);
    setBusy(true);
    try {
      await api.resendVerification(email);
      setResendNote(RESEND_NOTE);
    } catch (err) {
      setResendError(errorText(err, "could not resend the verification email; try again"));
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <main className="hp-main" id="top" ref={mainRef}>
        {/* 1 — the hero: the figures, the claim, the actions and the rotating stage */}
        <div className="hp-trust">
          <section className="hp-hero">
            <div className="hp-wrap hp-hero__grid">
              <div className="hp-hero__copy">
                <p className="hp-eyebrow">{HERO_EYEBROW}</p>
                <h1 className="hp-display">
                  <span className="hp-display__line">{HERO_HEADLINE.lead} </span>
                  <span className="hp-display__line">{HERO_HEADLINE.middle} </span>
                  <span className="hp-display__line">
                    <span className="hp-display__accent">{HERO_HEADLINE.accent}</span>
                  </span>
                </h1>
                <p className="hp-lede">{HERO_LEDE}</p>
                <div className="hp-trust__stats">
                  {HERO_STATS.map((stat) => (
                    <div className="hp-trust__stat" key={stat.caption}>
                      <strong className="hp-kpi__num">
                        <CountUp target={stat.target} prefix={stat.prefix} />
                      </strong>
                      <span className="hp-kpi__label">{stat.caption}</span>
                    </div>
                  ))}
                </div>
                <div className="hp-claim">
                  {SHOWCASE_SLIDES.map((item, index) => (
                    <p
                      key={item.title}
                      className={
                        index === slide
                          ? "hp-claim__item hp-claim__item--on"
                          : "hp-claim__item"
                      }
                    >
                      {item.claim}
                    </p>
                  ))}
                </div>
                <div className="hp-actions">
                  <Link to="/register" className="btn btn--primary btn--pill">
                    Create an account
                  </Link>
                  <Link to="/#login-card" className="btn btn--accent-outline btn--pill">
                    Sign in
                  </Link>
                </div>
                <BrochureButton variant="quiet" />
                <div className="hp-hero__links">
                  <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
                    {HERO_REPO_LINK}
                  </a>
                  <a href={LATEST_RELEASE.url} target="_blank" rel="noopener noreferrer">
                    {HERO_RELEASES_LINK}
                  </a>
                </div>
              </div>

              <div className="hp-hero__stage">
                <Showcase onSlideChange={setSlide} />
              </div>
            </div>
          </section>

          {/* 2 — the pill band: what is in the box today */}
          <section className="hp-ship">
            <div className="hp-wrap hp-pills">
              <span className="hp-pill">NIST StRD reference sets</span>
              <span className="hp-pill">~200 models</span>
              <span className="hp-pill">AICc / BIC ranking</span>
              <span className="hp-pill">Confidence &amp; prediction bands</span>
              <span className="hp-pill">AGPL-3.0</span>
              <span className="hp-pill">Offline desktop app</span>
            </div>
          </section>
        </div>

        {/* 3 — the way the analysis is done today, and the way it can be done */}
        <section className="hp-sec">
          <div className="hp-wrap">
            <div className="hp-sec-head">
              <p className="hp-eyebrow">THE WAY IT IS DONE TODAY</p>
              <h2>The spreadsheet, the script and the guess.</h2>
              <p className="hp-lede">
                What a paired-measurement analysis costs you when the model choice is a matter of
                taste.
              </p>
            </div>
            <div className="hp-cmp">
              <div className="hp-cmp__col hp-cmp__col--before">
                <h3>{COMPARISON_HEADINGS.before}</h3>
                <ul className="hp-cmp__list">
                  {TODAY_ITEMS.map((item) => (
                    <li className="hp-cmp__item" key={item}>
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
              <div className="hp-cmp__col hp-cmp__col--after">
                <h3>{COMPARISON_HEADINGS.after}</h3>
                <ul className="hp-cmp__list">
                  {CURVESTUDIO_ITEMS.map((item) => (
                    <li className="hp-cmp__item" key={item}>
                      {item}
                    </li>
                  ))}
                </ul>
              </div>
            </div>
          </div>
        </section>

        {/* 4 — the three pillars */}
        <section className="hp-sec" id="features">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="WHY CURVESTUDIO"
              title="Fit the data. Defend the result."
              lede="One workflow from raw pairs to a model you can put your name on."
            />
            <div className="hp-grid-3">
              {PILLARS.map(({ icon: Icon, title, body }) => (
                <article className="hp-card" key={title}>
                  <span className="hp-icon-tile" aria-hidden="true">
                    <Icon />
                  </span>
                  <h3>{title}</h3>
                  <p>{body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 5 — how it works */}
        <section className="hp-sec hp-sec--alt" id="how-it-works">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="HOW IT WORKS"
              title="Four steps from raw data to a reported model."
              lede="No scripts and no spreadsheet workarounds; the same sequence every time."
            />
            <div className="hp-grid-4">
              {STEPS.map((step, index) => (
                <article className="hp-card hp-step" key={step.title}>
                  <span className="hp-step__num">{String(index + 1).padStart(2, "0")}</span>
                  <Sketch kind={step.kind} />
                  <h3>{step.title}</h3>
                  <p>{step.body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 6 — who it is for */}
        <section className="hp-sec" id="who">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="WHO IT IS FOR"
              title="For the analysis behind a paper, a thesis or a lab report."
              lede="CurveStudio is a general fitting workbench. These are the people it is for."
            />
            <div className="hp-grid-3">
              {PERSONAS.map(({ icon: Icon, title, body }) => (
                <article className="hp-card" key={title}>
                  <span className="hp-icon-tile" aria-hidden="true">
                    <Icon />
                  </span>
                  <h3>{title}</h3>
                  <p>{body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 7 — the model library */}
        <section className="hp-sec" id="models">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="MODEL LIBRARY"
              title="A library that covers the shapes you actually measure."
              lede="Pick a family or let Auto-fit try them all; every fit is reported with its assumptions."
            />
            <div className="hp-eq-grid">
              {EQUATIONS.map((eq) => (
                <code className="hp-eq" key={eq}>
                  {eq}
                </code>
              ))}
              <span className="hp-eq hp-eq--more">{MORE_EQUATIONS_CHIP}</span>
            </div>
            <div className="hp-categories">
              {MODEL_CATEGORIES.map((category) => (
                <span key={category}>{category}</span>
              ))}
            </div>
          </div>
        </section>

        {/* 8 — fits you can reproduce */}
        <section className="hp-sec" id="fits">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="MODEL GALLERY"
              title="Fits you can reproduce."
              lede={GALLERY_LEDE}
            />
            <FitGallery />
          </div>
        </section>

        {/* 9 — the fit audit and the methods text */}
        <section className="hp-sec" id="statistics">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="FIT AUDIT AND METHODS TEXT"
              title="Checked after the fit. Written up for the paper."
            />
            <div className="hp-grid-2">
              <article className="hp-card">
                <span className="hp-icon-tile" aria-hidden="true">
                  <ListChecks />
                </span>
                <h3>{FIT_AUDIT_TITLE}</h3>
                <p>{FIT_AUDIT_SENTENCE}</p>
              </article>
              <article className="hp-card">
                <span className="hp-icon-tile" aria-hidden="true">
                  <ScrollText />
                </span>
                <h3>{METHODS_TEXT_TITLE}</h3>
                <p>{METHODS_TEXT_SENTENCE}</p>
              </article>
            </div>
            <h3>{STATISTICS_TOOLS_TITLE}</h3>
            <p>{STATISTICS_TOOLS_SENTENCE}</p>
            <ul className="hp-tools">
              {STATISTICS_FAMILIES.map((family) => (
                <li key={family.title}>
                  <strong className="hp-tools__family hp-stats-tools__family">
                    {family.title}
                  </strong>
                  <div>
                    {family.tools.map((tool) => (
                      <span className="hp-tools__tool hp-stats-tools__tool" key={tool}>
                        {tool}
                      </span>
                    ))}
                  </div>
                </li>
              ))}
            </ul>
            <p className="hp-note">{FIT_TOOLS_SENTENCE}</p>
            <p className="hp-note">
              <span>{PRIOR_ART_SENTENCE}</span>{" "}
              <a href={PRIOR_ART_URL} target="_blank" rel="noopener noreferrer">
                How we checked
              </a>
              .
            </p>
          </div>
        </section>

        {/* 10 — statistics */}
        <section className="hp-sec hp-sec--alt">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="STATISTICS THAT MEAN SOMETHING"
              title="Numbers you can explain to a reviewer."
              lede="R² is agreement, not proof. The report shows how the model earns that agreement."
            />
            <div className="hp-stats-grid">
              <div className="hp-card">
                <table className="hp-table">
                  <caption className="sr-only">Fit statistics for the example model</caption>
                  <thead>
                    <tr>
                      <th scope="col">Statistic</th>
                      <th scope="col">Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {STAT_ROWS.map(([label, value]) => (
                      <tr key={label}>
                        <th scope="row">{label}</th>
                        <td>
                          <code>{value}</code>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="hp-note">
                  Adjusted R² penalises extra parameters; AICc compares models while accounting
                  for small samples; the confidence interval belongs to the fitted line, not to a
                  future measurement; that is the prediction band.
                </p>
              </div>
              <div className="hp-plot-stack">
                <figure className="hp-card hp-figure">
                  <svg viewBox="0 0 320 150" aria-hidden="true" focusable="false">
                    <path d="M30 12v116h272" fill="none" stroke="var(--border-strong)" />
                    <path d="M30 70h272" stroke="var(--border)" strokeDasharray="4 4" />
                    <g fill="var(--accent)">
                      <circle cx="56" cy="82" r="3" />
                      <circle cx="86" cy="60" r="3" />
                      <circle cx="118" cy="76" r="3" />
                      <circle cx="152" cy="54" r="3" />
                      <circle cx="188" cy="68" r="3" />
                      <circle cx="222" cy="62" r="3" />
                      <circle cx="260" cy="80" r="3" />
                      <circle cx="288" cy="58" r="3" />
                    </g>
                  </svg>
                  <figcaption>Residuals: no visible pattern</figcaption>
                </figure>
                <figure className="hp-card hp-figure">
                  <svg viewBox="0 0 320 150" aria-hidden="true" focusable="false">
                    <path d="M30 12v116h272" fill="none" stroke="var(--border-strong)" />
                    <path
                      d="M38 112 C92 104 128 72 168 52 C208 32 250 24 292 22 L292 54 C250 56 208 66 168 84 C128 104 92 122 38 128 Z"
                      fill="var(--accent)"
                      opacity="0.12"
                    />
                    <path
                      d="M38 120 C92 113 128 82 168 64 C208 46 250 38 292 38"
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth="2"
                    />
                    <g fill="var(--accent)">
                      <circle cx="58" cy="112" r="2.6" />
                      <circle cx="104" cy="96" r="2.6" />
                      <circle cx="150" cy="76" r="2.6" />
                      <circle cx="198" cy="58" r="2.6" />
                      <circle cx="246" cy="46" r="2.6" />
                      <circle cx="284" cy="40" r="2.6" />
                    </g>
                  </svg>
                  <figcaption>95% confidence band around the fit</figcaption>
                </figure>
                <AiccChart />
              </div>
            </div>
          </div>
        </section>

        {/* 11 — the auto-fit ranking */}
        <section className="hp-sec">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="AUTO-FIT RANKING"
              title="The ranking is the result."
              lede="174 candidates ranked in one run. AICc sets the order, not a hunch."
            />
            <div className="hp-card hp-rank">
              <div className="hp-rank__head" aria-hidden="true">
                <span>Rank</span>
                <span>Model</span>
                <span>R²</span>
                <span>Status</span>
              </div>
              <ol className="hp-rank__list">
                {RANK_ROWS.map((row) => (
                  <li className={row.best ? "hp-rank__row hp-rank__row--best" : "hp-rank__row"} key={row.rank}>
                    <span className="hp-rank__pill">{row.rank}</span>
                    <code className="hp-rank__name">{row.name}</code>
                    <code className="hp-rank__r2">{row.r2}</code>
                    <span className={row.best ? "hp-badge hp-badge--accent" : "hp-badge"}>{row.status}</span>
                  </li>
                ))}
              </ol>
              <p className="hp-note">
                Rows continue past rank five. The export keeps the full ranking, so a reviewer can
                see what was rejected and why.
              </p>
            </div>
          </div>
        </section>

        {/* 12 — the research requirements */}
        <section className="hp-sec hp-sec--alt" id="requirements">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="RESEARCH REQUIREMENTS"
              title="What an analysis has to survive, and how CurveStudio answers."
              lede="Each requirement, and what the software does about it."
            />
            <div className="hp-split">
              <p>
                <strong>Research requirement</strong>
              </p>
              <p>
                <strong>What CurveStudio does</strong>
              </p>
              {REQUIREMENTS.map(([requirement, answer]) => (
                <Fragment key={requirement}>
                  <p>
                    <strong>{requirement}</strong>
                  </p>
                  <p>{answer}</p>
                </Fragment>
              ))}
            </div>
          </div>
        </section>

        {/* 13 — use cases */}
        <section className="hp-sec hp-sec--alt" id="use-cases">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="USE CASES"
              title="Built for measured data, in every discipline."
              lede="The same engine works wherever a pair of measurements needs a defensible shape."
            />
            <div className="hp-grid-3">
              {USE_CASES.map(({ icon: Icon, title, body }) => (
                <article className="hp-card hp-usecase" key={title}>
                  <span className="hp-icon-tile" aria-hidden="true">
                    <Icon />
                  </span>
                  <h3>{title}</h3>
                  <p>{body}</p>
                </article>
              ))}
            </div>
          </div>
        </section>

        {/* 14 — desktop and web */}
        <section className="hp-sec">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="DESKTOP + WEB"
              title="One engine. Two ways to run it."
              lede="Start in the browser; take the same fits to a machine that never sees a network."
            />
            <div className="hp-split">
              <article className="hp-card hp-split__card">
                <span className="hp-icon-tile" aria-hidden="true">
                  <MonitorSmartphone />
                </span>
                <h3>{SPLIT_HEADINGS.desktop}</h3>
                <ul className="hp-list">
                  {DESKTOP_APP_POINTS.map((point) => (
                    <li key={point}>{point}</li>
                  ))}
                </ul>
              </article>
              <article className="hp-card hp-split__card">
                <span className="hp-icon-tile" aria-hidden="true">
                  <Layers />
                </span>
                <h3>{SPLIT_HEADINGS.web}</h3>
                <ul className="hp-list">
                  {WEB_APP_POINTS.map((point) => (
                    <li key={point}>{point}</li>
                  ))}
                </ul>
              </article>
            </div>
          </div>
        </section>

        {/* 15 — more from ConcreteInfo */}
        <section className="hp-sec" id="projects">
          <div className="hp-wrap">
            <SectionHead
              eyebrow="MORE FROM CONCRETEINFO"
              title="Other tools we build and maintain."
              lede="Open source you can self-host, and the commercial platforms we run."
            />
            <div className="hp-split">
              <article className="hp-card hp-split__card">
                <h3>Open source</h3>
                <ul className="hp-list">
                  {otherProjects.entries
                    .filter((entry) => entry.kind === "open-source")
                    .map((entry) => (
                      <li key={entry.url}>
                        <a href={entry.url} target="_blank" rel="noopener noreferrer">
                          {entry.name}
                        </a>
                        {". "}
                        <span>{entry.summary}</span>
                      </li>
                    ))}
                </ul>
              </article>
              <article className="hp-card hp-split__card">
                <h3>Commercial software</h3>
                <ul className="hp-list">
                  {otherProjects.entries
                    .filter((entry) => entry.kind === "commercial")
                    .map((entry) => (
                      <li key={entry.url}>
                        <a href={entry.url} target="_blank" rel="noopener noreferrer">
                          {entry.name}
                        </a>
                        {". "}
                        <span>{entry.summary}</span>
                      </li>
                    ))}
                </ul>
              </article>
            </div>
            <p className="hp-note">
              The full list of ConcreteInfo&apos;s tools lives at{" "}
              <a
                href="https://www.concreteinfo.in"
                target="_blank"
                rel="noopener noreferrer"
              >
                www.concreteinfo.in
              </a>
              .
            </p>
          </div>
        </section>

        {/* 16 — the source and releases */}
        <section className="hp-sec" id="github">
          <div className="hp-wrap">
            <SectionHead eyebrow={GITHUB_EYEBROW} title={GITHUB_HEADING} lede={GITHUB_LEDE} />
            <div className="hp-split hp-gh">
              <article className="hp-card hp-split__card hp-gh__card hp-gh__card--repo">
                <span className="hp-icon-tile" aria-hidden="true">
                  <GitHubIcon />
                </span>
                <h3>{REPO_CARD_TITLE}</h3>
                <p>{REPO_CARD_NOTE}</p>
                <ul className="hp-list hp-gh__contents">
                  {REPO_CONTENTS.map((item) => (
                    <li key={item}>{item}</li>
                  ))}
                </ul>
                <dl className="hp-gh__facts">
                  {REPO_FACTS.map((fact) => (
                    <div className="hp-gh__fact" key={fact.label}>
                      <dt>{fact.label}</dt>
                      <dd>{fact.value}</dd>
                    </div>
                  ))}
                </dl>
                <div className="hp-gh__clone">
                  <span className="hp-gh__clone-label">{REPO_CLONE.label}</span>
                  <code>{REPO_CLONE.command}</code>
                </div>
                <p className="hp-gh__meta">
                  <a
                    className="hp-gh__inline-link"
                    href={LICENCE_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {REPO_LICENCE_LINK}
                  </a>
                </p>
                <ul className="hp-list hp-gh__links">
                  <li>
                    <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
                      {REPO_SOURCE_LINK}
                    </a>
                  </li>
                  <li>
                    <a href={ISSUES_URL} target="_blank" rel="noopener noreferrer">
                      {REPO_ISSUES_LINK}
                    </a>
                  </li>
                </ul>
              </article>

              <article className="hp-card hp-split__card hp-gh__card">
                <h3>
                  {RELEASE_CARD_TITLE}{" "}
                  <span className="hp-gh__tag">{LATEST_RELEASE.tag}</span>
                </h3>
                <p className="hp-gh__meta">Published {LATEST_RELEASE.releasedOn}</p>
                <p>{RELEASE_CARD_NOTE}</p>
                <ul className="hp-gh__assets">
                  {LATEST_RELEASE.assets.map((asset) => (
                    <li
                      className={
                        asset.kind === "checksums"
                          ? "hp-gh__asset hp-gh__asset--sums"
                          : "hp-gh__asset"
                      }
                      key={asset.file}
                    >
                      <span className="hp-gh__platform">{asset.platform}</span>
                      <span className="hp-gh__kind">
                        {asset.kind === "checksums" ? "SHA-256 checksums" : asset.kind}
                      </span>
                      <code className="hp-gh__file">{asset.file}</code>
                      <a
                        className="hp-gh__download"
                        href={releaseAssetUrl(asset.file)}
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label={`Download ${asset.file}`}
                      >
                        Download
                      </a>
                    </li>
                  ))}
                </ul>
                <p className="hp-gh__note">{RELEASE_CHECKSUMS_NOTE}</p>
                <p className="hp-gh__meta">
                  <a
                    className="hp-gh__inline-link"
                    href={LATEST_RELEASE.url}
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    {RELEASE_PAGE_LINK}
                  </a>
                </p>
              </article>
            </div>
            <div className="hp-actions hp-actions--center hp-gh__actions">
              <a
                href={REPO_URL}
                className="btn btn--accent-outline btn--pill"
                target="_blank"
                rel="noopener noreferrer"
              >
                {GITHUB_REPO_BUTTON}
              </a>
              <a
                href={RELEASES_URL}
                className="btn btn--primary btn--pill"
                target="_blank"
                rel="noopener noreferrer"
              >
                {GITHUB_RELEASES_BUTTON}
              </a>
            </div>
          </div>
        </section>

        {/* 17 — the FAQ */}
        <section className="hp-sec hp-sec--alt" id="faq">
          <div className="hp-wrap hp-faq">
            <SectionHead eyebrow="FAQ" title="Questions we get asked." />
            {FAQ.map((item) => (
              <details className="hp-faq__item" key={item.q}>
                <summary>{item.q}</summary>
                <p>{item.a}</p>
              </details>
            ))}
          </div>
        </section>

        {/* 18 — open the workbench */}
        <section className="hp-sec" id="signin">
          <div className="hp-wrap">
            <div className="hp-split">
              <div>
                <div className="hp-sec-head">
                  <p className="hp-eyebrow">OPEN THE WORKBENCH</p>
                  <h2>Sign in, or take the app to your own machine.</h2>
                  <ul className="hp-list">
                    <li>The same fitting engine runs in the browser and on the desktop</li>
                    <li>The desktop app works with no network at all</li>
                    <li>Your data is not sold and not shared for advertising</li>
                  </ul>
                </div>
              </div>

              <div className="hp-hero__panel" id="login-card">
                <form className="card auth-card hp-login" onSubmit={(e) => void onSubmit(e)} noValidate>
                  <h2>Sign in</h2>
                  <p className="muted">CurveStudio: curve fitting in your browser.</p>
                  {oauthMessage !== null && (
                    <p className="alert alert--error" role="alert">
                      {oauthMessage}
                    </p>
                  )}
                  {error !== null && (
                    <p className="alert alert--error" role="alert">
                      {error}
                    </p>
                  )}
                  {unverified !== null && (
                    <div className="alert alert--warning">
                      <p role="alert">{unverified}</p>
                      <button
                        type="button"
                        className="btn btn--small"
                        disabled={busy || !EMAIL_RE.test(email)}
                        onClick={() => void onResend()}
                      >
                        Resend verification email
                      </button>
                      {resendNote !== null && <p role="status">{resendNote}</p>}
                      {resendError !== null && <p role="alert">{resendError}</p>}
                    </div>
                  )}
                  <div className="field">
                    <label htmlFor="home-email">Email</label>
                    <input
                      id="home-email"
                      name="email"
                      type="email"
                      autoComplete="email"
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      required
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="home-password">Password</label>
                    <input
                      id="home-password"
                      name="password"
                      type="password"
                      autoComplete="current-password"
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      required
                    />
                  </div>
                  <button type="submit" className="btn btn--primary btn--block" disabled={busy}>
                    {busy ? "Signing in…" : "Sign in"}
                  </button>
                </form>
                <OAuthButtons />
                <p className="muted hp-login__links">
                  <Link to="/register">Create an account</Link> ·{" "}
                  <Link to="/forgot-password">Forgot password?</Link>
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* 19 — the closing call to action */}
        <section className="hp-cta">
          <div className="hp-wrap hp-cta__inner">
            <h2>Start fitting in minutes.</h2>
            <p>Create an account, upload a column pair, and let Auto-fit rank the models for you.</p>
            <div className="hp-actions hp-actions--center">
              <Link to="/register" className="btn btn--white btn--pill">
                Create an account
              </Link>
              <Link to="/#login-card" className="btn btn--on-accent btn--pill">
                Sign in
              </Link>
              <BrochureButton variant="accent" />
            </div>
            <p className="hp-cta__note">
              The web app is free until 26 January 2027, then ₹99 a month to cover hosting.
              The desktop app is free for good.
            </p>
          </div>
        </section>
      </main>

      <footer className="hp-footer">
        <div className="hp-wrap hp-footer__grid">
          <div className="hp-footer__brand">
            <img
              className="hp-footer__logo"
              src="/curvestudio-logo.png"
              alt="ConcreteInfo CurveStudio"
              width={165}
              height={44}
            />
            <p>{PRODUCT_LINE}</p>
            <a
              className="hp-footer__ci"
              href="https://www.concreteinfo.in"
              target="_blank"
              rel="noopener noreferrer"
            >
              <img src="/concreteinfo-logo.png" alt="ConcreteInfo" width={100} height={28} />
            </a>
            <p className="hp-footer__ci-note">A ConcreteInfo product.</p>
            <div className="hp-footer__social">
              <a
                href={REPO_URL}
                target="_blank"
                rel="noopener noreferrer"
                aria-label="CurveStudio on GitHub"
                title="CurveStudio on GitHub"
              >
                <GitHubIcon />
              </a>
              <a
                href={LINKEDIN_URL}
                target="_blank"
                rel="noopener noreferrer"
                aria-label="ConcreteInfo on LinkedIn"
                title="ConcreteInfo on LinkedIn"
              >
                <LinkedInIcon />
              </a>
            </div>
          </div>
          <nav aria-label="Product">
            <h3>Product</h3>
            <ul>
              <li>
                <Link to="/#features">Features</Link>
              </li>
              <li>
                <Link to="/#how-it-works">How it works</Link>
              </li>
              <li>
                <Link to="/#models">Models</Link>
              </li>
              <li>
                <Link to="/#use-cases">Use cases</Link>
              </li>
              <li>
                <Link to="/#faq">FAQ</Link>
              </li>
            </ul>
          </nav>
          <nav aria-label="Downloads">
            <h3>Downloads</h3>
            <ul>
              {LATEST_RELEASE.assets
                .filter((asset) => asset.kind !== "checksums")
                .map((asset) => {
                  const label = DOWNLOAD_LABELS[asset.kind] ?? `${asset.platform} ${asset.kind}`;
                  return (
                    <li key={asset.file}>
                      <a
                        href={releaseAssetUrl(asset.file)}
                        target="_blank"
                        rel="noopener noreferrer"
                        aria-label={`${label} (${LATEST_RELEASE.tag})`}
                      >
                        {label}
                      </a>
                    </li>
                  );
                })}
              <li>
                <a href={LATEST_RELEASE.url} target="_blank" rel="noopener noreferrer">
                  Release {LATEST_RELEASE.tag}
                </a>
              </li>
              <li>
                <a href={RELEASES_URL} target="_blank" rel="noopener noreferrer">
                  All releases
                </a>
              </li>
            </ul>
          </nav>
          <nav aria-label="Resources">
            <h3>Resources</h3>
            <ul>
              <li>
                <Link to="/help">Help</Link>
              </li>
              <li>
                <Link to="/about">About</Link>
              </li>
              <li>
                <button type="button" onClick={() => setFeedbackOpen(true)}>
                  Give feedback
                </button>
              </li>
              <li>
                <a href={`mailto:${CONTACT_EMAIL}`}>Contact</a>
              </li>
              <li>
                <Link to="/about#privacy">Privacy</Link>
              </li>
              <li>
                <a href="https://www.concreteinfo.in">ConcreteInfo</a>
              </li>
            </ul>
          </nav>
          <nav aria-label="Open source">
            <h3>Open source</h3>
            <ul>
              <li>
                <a href={REPO_URL} target="_blank" rel="noopener noreferrer">
                  CurveStudio source
                </a>
              </li>
              <li>
                <a href={ISSUES_URL} target="_blank" rel="noopener noreferrer">
                  Report an issue
                </a>
              </li>
              {otherProjects.entries
                .filter((entry) => entry.kind === "open-source")
                .map((entry) => (
                  <li key={entry.url}>
                    <a href={entry.url} target="_blank" rel="noopener noreferrer">
                      {entry.name}
                    </a>
                  </li>
                ))}
              <li>
                <a href={LICENCE_URL} target="_blank" rel="noopener noreferrer">
                  Licence (AGPL-3.0)
                </a>
              </li>
            </ul>
          </nav>
        </div>
        <div className="hp-wrap hp-footer__legal">
          <div className="hp-footer__legal-copy">
            <p>© {new Date().getFullYear()} ConcreteInfo. CurveStudio is AGPL-3.0 licensed.</p>
            <p>Built for the analysis behind a paper, a thesis or a lab report.</p>
          </div>
          <div className="hp-footer__legal-meta">
            <p className="hp-footer__version">
              <a href={LATEST_RELEASE.url} target="_blank" rel="noopener noreferrer">
                Version {LATEST_RELEASE.tag} · released {LATEST_RELEASE.releasedOn}
              </a>
            </p>
            <a className="hp-footer__top" href="#top">
              Back to top
            </a>
          </div>
        </div>
      </footer>
      {feedbackOpen && (
        <Modal title="Give feedback" onClose={() => setFeedbackOpen(false)}>
          <FeedbackForm accountEmail="" />
        </Modal>
      )}
    </>
  );
}
