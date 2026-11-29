/**
 * The hero's showcase stage: a rotating panel of hand-drawn technical figures with
 * floating chips, the way CMDApp's landing page carries its hero.
 *
 * The six slides are inline SVG drawn against the app's CSS variables, so they read
 * the same in the light and the dark theme. No images, no chart library, nothing to
 * download. The figures are an illustrative run rather than live data, and the stage
 * says so under the dots.
 */

import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
} from "react";

export interface ShowcaseSlide {
  /** The caption's title. */
  title: string;
  /** The caption's path: where in the product the slide sits. */
  path: string;
  /** The one-line claim that travels with the slide in the hero's left column. */
  claim: string;
  /** Exactly two chips for this slide: a small mono label and its value. */
  chips: readonly [string, string];
}

export interface ShowcaseProps {
  /** Called with the new slide index whenever the slide changes, and once with 0 on mount. */
  onSlideChange?: (index: number) => void;
}

export const SHOWCASE_SLIDES: readonly ShowcaseSlide[] = [
  {
    title: "Auto-fit ranking — 174 candidates",
    path: "Discovery · ranking",
    claim: "Every applicable model is fitted and ranked in one run. The order is the result.",
    chips: ["Candidates fitted · 174", "Best by AICc · 1"],
  },
  {
    title: "A fit with its uncertainty",
    path: "Fitting · bands",
    claim: "Adjusted R², AICc, RMSE and the parameter standard errors travel with the fit.",
    chips: ["R² (adj.) · 0.9873", "RMSE · 0.0142"],
  },
  {
    title: "Residual diagnostics",
    path: "Diagnostics · residuals",
    claim: "Residual diagnostics that show what a good R² is hiding.",
    chips: ["Shapiro–Wilk p · 0.24", "Durbin–Watson · 1.97"],
  },
  {
    title: "NIST StRD reference sets",
    path: "Validation · NIST",
    claim: "The NIST StRD certified datasets are the regression test behind every release.",
    chips: ["Certified datasets · 20", "Checks run · every release"],
  },
  {
    title: "The model library",
    path: "Library · ~200 forms",
    claim: "Your own equation, your own weights, your own bounds.",
    chips: ["Model forms · ~200", "Your own equation · yes"],
  },
  {
    title: "One export, everything in it",
    path: "Reporting · exports",
    claim: "One export carries the data, the model and the diagnostics.",
    chips: ["Formats · 6", "Carries · data + fit + stats"],
  },
];

/** How long a slide holds before the stage moves on. */
const ROTATE_MS = 6500;

/** Where a chip sits around the panel. Two chips per slide, four places. */
type ChipSlot = "a" | "b" | "c" | "d";

interface ShowcaseChip {
  /** The slide the chip belongs to. */
  slide: number;
  slot: ChipSlot;
  /** The slide's headline figure, set in the accent. */
  primary: boolean;
  label: string;
  value: string;
}

/**
 * The two places each slide's chips sit, so no two slides in a row wear the same
 * pair of positions around the panel.
 */
const SLIDE_SLOTS: readonly (readonly [ChipSlot, ChipSlot])[] = [
  ["a", "b"],
  ["b", "c"],
  ["c", "d"],
  ["d", "a"],
  ["a", "c"],
  ["b", "d"],
];

/** The twelve chips, two to a slide, split into their label and their value. */
const SHOWCASE_CHIPS: readonly ShowcaseChip[] = SHOWCASE_SLIDES.flatMap((slide, slideIndex) => {
  const slots = SLIDE_SLOTS[slideIndex] ?? (["a", "b"] as const);
  return slide.chips.map((chip, chipIndex) => {
    const split = chip.indexOf(" · ");
    return {
      slide: slideIndex,
      slot: slots[chipIndex] ?? "a",
      primary: chipIndex === 0,
      label: split < 0 ? chip : chip.slice(0, split),
      value: split < 0 ? "" : chip.slice(split + 3),
    };
  });
});

/* ---- the six figures -------------------------------------------------------------- */

const RANKED_CANDIDATES = [
  { form: "exp", r2: "0.9964", width: 186 },
  { form: "exp + c", r2: "0.9949", width: 180 },
  { form: "logistic", r2: "0.9912", width: 165 },
  { form: "power", r2: "0.9871", width: 148 },
  { form: "gauss", r2: "0.9738", width: 95 },
  { form: "quad", r2: "0.9610", width: 44 },
] as const;

const FIT_CURVE = "M40 138 C 96 130 148 104 196 72 C 244 40 286 26 322 22";

const FIT_POINTS = [
  [48, 133],
  [72, 124],
  [98, 116],
  [126, 104],
  [154, 90],
  [182, 74],
  [212, 56],
  [242, 42],
  [272, 32],
  [300, 26],
] as const;

const RESIDUAL_POINTS = [
  [42, 78],
  [54, 96],
  [63, 70],
  [75, 102],
  [86, 84],
  [97, 90],
  [107, 67],
  [118, 98],
  [128, 86],
  [138, 73],
  [149, 94],
  [159, 81],
  [170, 100],
  [181, 77],
  [46, 111],
  [110, 112],
] as const;

const QQ_POINTS = [
  [240, 137],
  [253, 124],
  [266, 110],
  [278, 97],
  [290, 80],
  [301, 62],
  [311, 42],
  [246, 131],
] as const;

/** The measured points on the exported report's plot. */
const REPORT_POINTS = [
  [56, 136],
  [76, 124],
  [96, 106],
  [116, 88],
  [138, 70],
  [156, 56],
  [170, 48],
] as const;

/** The certified datasets, as a grid of small multiples: each a log-scale plot. */
const CERTIFIED_CELLS = [
  { name: "Norris", offsets: [[12, 33], [24, 23], [34, 11]] },
  { name: "Pontius", offsets: [[10, 37], [26, 19], [38, 8]] },
  { name: "Misra1a", offsets: [[14, 31], [22, 25], [36, 9]] },
  { name: "DanWood", offsets: [[9, 38], [23, 22], [33, 14]] },
  { name: "Chwirut2", offsets: [[13, 32], [27, 20], [39, 7]] },
  { name: "Eckerle4", offsets: [[11, 36], [25, 21], [36, 11]] },
] as const;

const SLIDE_ART: readonly ReactElement[] = [
  /* 1 — the candidates, ranked by AICc. */
  <svg key="ranking" viewBox="0 0 340 190" role="img" aria-label="Candidates ranked by AICc; the best fit is highlighted">
    <line x1="62" y1="10" x2="62" y2="166" stroke="var(--border-strong)" strokeWidth="1" />
    {RANKED_CANDIDATES.map((row, index) => {
      const y = 14 + index * 27;
      const best = index === 0;
      return (
        <g key={row.form}>
          <text
            x="4"
            y={y + 9.5}
            fontSize="7"
            fontFamily="var(--hp-mono)"
            fill={best ? "var(--accent)" : "var(--muted)"}
          >
            {row.form}
          </text>
          <rect
            x="66"
            y={y}
            width={row.width}
            height="12"
            rx="3"
            fill={best ? "var(--accent)" : "var(--border-strong)"}
            opacity={best ? 1 : 0.55}
          />
          <text
            x="336"
            y={y + 9.5}
            fontSize="7.5"
            textAnchor="end"
            fontFamily="var(--hp-mono)"
            fill={best ? "var(--heading)" : "var(--text)"}
          >
            {row.r2}
          </text>
        </g>
      );
    })}
    <text x="4" y="180" fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      ordered by AICc
    </text>
    <text
      x="336"
      y="180"
      fontSize="7"
      textAnchor="end"
      fontFamily="var(--hp-mono)"
      fill="var(--muted)"
    >
      174 fitted
    </text>
  </svg>,

  /* 2 — the fit, its confidence band and the wider prediction band. */
  <svg key="bands" viewBox="0 0 340 190" role="img" aria-label="Measured points with the fitted curve, its confidence band and the wider prediction band">
    <g stroke="var(--border-strong)" strokeWidth="0.6" opacity="0.45">
      <line x1="34" y1="46" x2="326" y2="46" />
      <line x1="34" y1="80" x2="326" y2="80" />
      <line x1="34" y1="114" x2="326" y2="114" />
    </g>
    <path d="M34 152 H326" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M34 20 V152" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d={FIT_CURVE} fill="none" stroke="var(--accent)" strokeWidth="18" opacity="0.1" />
    <path d={FIT_CURVE} fill="none" stroke="var(--accent)" strokeWidth="7" opacity="0.18" />
    <g fill="var(--accent)">
      {FIT_POINTS.map(([cx, cy]) => (
        <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="2.8" opacity="0.9" />
      ))}
    </g>
    <path
      d={FIT_CURVE}
      fill="none"
      stroke="var(--accent)"
      strokeWidth="2.2"
      strokeLinecap="round"
    />
    <g fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <text x="30" y="24" textAnchor="end">
        100
      </text>
      <text x="30" y="88" textAnchor="end">
        50
      </text>
      <text x="30" y="152" textAnchor="end">
        0
      </text>
      <text x="40" y="166" textAnchor="middle">
        0
      </text>
      <text x="106" y="166" textAnchor="middle">
        2
      </text>
      <text x="172" y="166" textAnchor="middle">
        4
      </text>
      <text x="238" y="166" textAnchor="middle">
        6
      </text>
      <text x="304" y="166" textAnchor="middle">
        8
      </text>
      <text x="326" y="178" textAnchor="end">
        time (h)
      </text>
    </g>
  </svg>,

  /* 3 — residuals against the fit, and the normal Q-Q plot beside them. */
  <svg key="residuals" viewBox="0 0 340 190" role="img" aria-label="Residuals against the fitted values with a zero line, and a normal Q-Q plot beside it">
    <path d="M30 152 H190" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M30 18 V152" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <line
      x1="30"
      y1="86"
      x2="190"
      y2="86"
      stroke="var(--border-strong)"
      strokeWidth="1"
      strokeDasharray="4 3"
    />
    <g fill="var(--text)">
      {RESIDUAL_POINTS.map(([cx, cy]) => (
        <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="2.4" />
      ))}
    </g>
    <g fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <text x="30" y="13">
        residuals
      </text>
      <text x="27" y="89" textAnchor="end">
        0
      </text>
    </g>
    <path d="M226 152 H326" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M226 18 V152" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M234 144 L318 26" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <g fill="var(--accent)">
      {QQ_POINTS.map(([cx, cy]) => (
        <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="2.4" />
      ))}
    </g>
    <text x="226" y="13" fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      normal Q–Q
    </text>
  </svg>,

  /* 4 — the certified datasets, as small multiples on a log scale. */
  <svg key="certified" viewBox="0 0 340 190" role="img" aria-label="Certified value against computed value for six NIST StRD datasets, on a log scale">
    {CERTIFIED_CELLS.map((cell, index) => {
      const cx = 8 + (index % 3) * 112;
      const cy = index < 3 ? 14 : 108;
      const px = cx + 2;
      const py = cy + 2;
      return (
        <g key={cell.name}>
          <rect
            x={px}
            y={py}
            width="46"
            height="46"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="0.5"
            opacity="0.6"
          />
          <path
            d={`M${px + 4} ${py + 42} L${px + 42} ${py + 4}`}
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="0.8"
          />
          {cell.offsets.map(([dx, dy]) => (
            <circle key={`${cell.name}-${dx}`} cx={px + dx} cy={py + dy} r="1.9" fill="var(--accent)" />
          ))}
          <text
            x={cx + 56}
            y={cy + 30}
            fontSize="7"
            fontFamily="var(--hp-mono)"
            fill="var(--muted)"
          >
            {cell.name}
          </text>
        </g>
      );
    })}
    <text x="8" y="180" fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      certified vs computed, log scale
    </text>
  </svg>,

  /* 5 — decay and growth curves on log axes. */
  <svg key="library" viewBox="0 0 340 190" role="img" aria-label="Decay and growth curves on logarithmic axes: a power law, an exponential and a saturating curve">
    <g stroke="var(--border-strong)" strokeWidth="0.6" opacity="0.45">
      <line x1="129" y1="22" x2="129" y2="152" />
      <line x1="224" y1="22" x2="224" y2="152" />
      <line x1="34" y1="122" x2="320" y2="122" />
      <line x1="34" y1="92" x2="320" y2="92" />
      <line x1="34" y1="62" x2="320" y2="62" />
      <line x1="34" y1="32" x2="320" y2="32" />
    </g>
    <path d="M34 152 H320" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M34 22 V152" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M34 118 L320 44" fill="none" stroke="var(--accent)" strokeWidth="2.2" />
    <path
      d="M34 144 C 130 134 220 82 320 30"
      fill="none"
      stroke="var(--text)"
      strokeWidth="1.8"
      strokeDasharray="5 3"
    />
    <path
      d="M34 122 C 96 84 168 58 250 52 C 280 50 300 49 320 49"
      fill="none"
      stroke="var(--muted)"
      strokeWidth="1.8"
      strokeDasharray="2 3"
    />
    <g fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <text x="30" y="155" textAnchor="end">
        0.1
      </text>
      <text x="30" y="125" textAnchor="end">
        1
      </text>
      <text x="30" y="95" textAnchor="end">
        10
      </text>
      <text x="30" y="65" textAnchor="end">
        100
      </text>
      <text x="30" y="35" textAnchor="end">
        1k
      </text>
      <text x="34" y="166" textAnchor="middle">
        1
      </text>
      <text x="129" y="166" textAnchor="middle">
        10
      </text>
      <text x="224" y="166" textAnchor="middle">
        100
      </text>
      <text x="319" y="166" textAnchor="middle">
        1k
      </text>
    </g>
    <g fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <line x1="222" y1="117" x2="238" y2="117" stroke="var(--accent)" strokeWidth="2" />
      <text x="243" y="120">
        power law
      </text>
      <line
        x1="222"
        y1="129"
        x2="238"
        y2="129"
        stroke="var(--text)"
        strokeWidth="1.6"
        strokeDasharray="5 3"
      />
      <text x="243" y="132">
        exponential
      </text>
      <line
        x1="222"
        y1="141"
        x2="238"
        y2="141"
        stroke="var(--muted)"
        strokeWidth="1.6"
        strokeDasharray="2 3"
      />
      <text x="243" y="144">
        saturating
      </text>
    </g>
  </svg>,

  /* 6 — the exported report: a plot area and the parameters behind it. */
  <svg key="report" viewBox="0 0 340 190" role="img" aria-label="An exported report: a plot of the fitted curve and a table of the fitted parameters">
    <rect
      x="30"
      y="8"
      width="280"
      height="174"
      rx="5"
      fill="none"
      stroke="var(--border-strong)"
      strokeWidth="1"
    />
    <line x1="30" y1="28" x2="310" y2="28" stroke="var(--border-strong)" strokeWidth="0.6" opacity="0.6" />
    <text x="42" y="21" fontSize="7.5" fontFamily="var(--hp-mono)" fill="var(--heading)">
      FIT REPORT
    </text>
    <text x="96" y="21" fontSize="7" fontFamily="var(--hp-mono)" fill="var(--muted)">
      y = a·exp(−b·x)+c
    </text>
    <rect x="272" y="13" width="26" height="12" rx="6" fill="var(--accent)" opacity="0.16" />
    <text
      x="285"
      y="22"
      fontSize="6.5"
      textAnchor="middle"
      fontFamily="var(--hp-mono)"
      fill="var(--accent)"
    >
      PDF
    </text>
    <line x1="44" y1="96" x2="176" y2="96" stroke="var(--border-strong)" strokeWidth="0.6" opacity="0.4" />
    <path d="M44 152 H176" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path d="M44 40 V152" fill="none" stroke="var(--border-strong)" strokeWidth="1" />
    <path
      d="M50 142 C 78 134 104 106 130 78 C 146 62 160 52 172 47"
      fill="none"
      stroke="var(--accent)"
      strokeWidth="2"
    />
    <g fill="var(--accent)">
      {REPORT_POINTS.map(([cx, cy]) => (
        <circle key={`${cx}-${cy}`} cx={cx} cy={cy} r="2.4" />
      ))}
    </g>
    <g fontSize="6.5" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <text x="40" y="46" textAnchor="end">
        y
      </text>
      <text x="174" y="160" textAnchor="end">
        x
      </text>
    </g>
    <g fontSize="6.8" fontFamily="var(--hp-mono)" fill="var(--muted)">
      <text x="192" y="50">
        a
      </text>
      <text x="192" y="70">
        b
      </text>
      <text x="192" y="90">
        R²
      </text>
      <text x="192" y="110">
        RMSE
      </text>
      <text x="192" y="130">
        AICc
      </text>
    </g>
    <g fontSize="7.5" fontFamily="var(--hp-mono)" fill="var(--text)" textAnchor="end">
      <text x="296" y="50">
        1.024e2
      </text>
      <text x="296" y="70">
        4.15e-1
      </text>
      <text x="296" y="90">
        0.9964
      </text>
      <text x="296" y="110">
        1.84
      </text>
      <text x="296" y="130">
        −182.4
      </text>
    </g>
    <g stroke="var(--border-strong)" strokeWidth="0.6" opacity="0.45">
      <line x1="192" y1="58" x2="296" y2="58" />
      <line x1="192" y1="78" x2="296" y2="78" />
      <line x1="192" y1="98" x2="296" y2="98" />
      <line x1="192" y1="118" x2="296" y2="118" />
      <line x1="192" y1="138" x2="296" y2="138" />
    </g>
    <text x="42" y="172" fontSize="6.5" fontFamily="var(--hp-mono)" fill="var(--muted)">
      CurveStudio
    </text>
    <text
      x="298"
      y="172"
      fontSize="6.5"
      textAnchor="end"
      fontFamily="var(--hp-mono)"
      fill="var(--muted)"
    >
      page 1 / 6
    </text>
  </svg>,
];

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/**
 * The rotating stage in the hero's right column.
 *
 * It advances on its own every 6.5 s, holds still while the pointer is over it,
 * moves on the arrow keys and on a click of one of the dots, and keeps still
 * altogether when the visitor has asked for reduced motion.
 */
export function Showcase({ onSlideChange }: ShowcaseProps = {}): ReactElement {
  const [index, setIndex] = useState(0);
  const [paused, setPaused] = useState(false);
  /** Bumped on every manual move, so the auto-advance starts its countdown again. */
  const [cycle, setCycle] = useState(0);
  const stageRef = useRef<HTMLDivElement>(null);
  const changeRef = useRef(onSlideChange);
  const uid = useId().replace(/[^a-zA-Z0-9_-]/g, "");

  useEffect(() => {
    changeRef.current = onSlideChange;
  }, [onSlideChange]);

  // The claim line in the hero's left column follows the slide, starting at 0.
  useEffect(() => {
    changeRef.current?.(index);
  }, [index]);

  const step = useCallback((delta: number) => {
    setIndex((current) => (current + delta + SHOWCASE_SLIDES.length) % SHOWCASE_SLIDES.length);
    setCycle((current) => current + 1);
  }, []);

  const jump = useCallback((target: number) => {
    setIndex(target);
    setCycle((current) => current + 1);
  }, []);

  useEffect(() => {
    if (paused || prefersReducedMotion()) return;
    const timer = window.setInterval(() => {
      setIndex((current) => (current + 1) % SHOWCASE_SLIDES.length);
    }, ROTATE_MS);
    return () => window.clearInterval(timer);
  }, [paused, cycle]);

  // Arrow keys: the stage handles them while it has the focus; the page handles
  // them otherwise, unless the visitor is typing into a field.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      const stage = stageRef.current;
      if (stage !== null && stage.contains(event.target as Node)) return;
      const target = event.target as HTMLElement | null;
      if (target !== null) {
        const tag = target.tagName;
        if (
          target.isContentEditable ||
          tag === "INPUT" ||
          tag === "TEXTAREA" ||
          tag === "SELECT"
        )
          return;
      }
      if (event.key === "ArrowLeft") step(-1);
      else if (event.key === "ArrowRight") step(1);
    };
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [step]);

  const onStageKeyDown = (event: ReactKeyboardEvent<HTMLDivElement>): void => {
    if (event.key === "ArrowLeft") {
      step(-1);
      event.preventDefault();
    } else if (event.key === "ArrowRight") {
      step(1);
      event.preventDefault();
    }
  };

  const current = SHOWCASE_SLIDES[index] ?? SHOWCASE_SLIDES[0]!;

  return (
    <div
      ref={stageRef}
      className="hp-stage"
      role="group"
      aria-roledescription="carousel"
      aria-label="What CurveStudio does"
      tabIndex={0}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onKeyDown={onStageKeyDown}
    >
      {SHOWCASE_SLIDES.map((slide, slideIndex) => (
        <div
          key={slide.title}
          id={`${uid}-panel-${slideIndex}`}
          className={
            slideIndex === index ? "hp-stage__art hp-stage__art--on" : "hp-stage__art"
          }
          role="tabpanel"
          aria-labelledby={`${uid}-tab-${slideIndex}`}
          aria-hidden={slideIndex === index ? undefined : true}
        >
          {SLIDE_ART[slideIndex]}
        </div>
      ))}

      {SHOWCASE_CHIPS.map((chip) => (
        <div
          key={`${chip.slide}-${chip.label}`}
          className={
            chip.slide === index ? "hp-stage__chip" : "hp-stage__chip hp-stage__chip--off"
          }
          data-slot={chip.slot}
          data-primary={chip.primary ? "true" : undefined}
        >
          <span className="hp-stage__chip-label">{chip.label}</span>
          <span className="hp-stage__chip-value">{chip.value}</span>
        </div>
      ))}

      <div className="hp-stage__cap">
        <b className="hp-stage__cap-title">{current.title}</b>
        <span className="hp-stage__cap-path">{current.path}</span>
      </div>

      <div className="hp-stage__dots" role="tablist" aria-label="Showcase slides">
        {SHOWCASE_SLIDES.map((slide, slideIndex) => (
          <button
            key={slide.title}
            id={`${uid}-tab-${slideIndex}`}
            type="button"
            role="tab"
            className={
              slideIndex === index ? "hp-stage__dot hp-stage__dot--on" : "hp-stage__dot"
            }
            aria-label={slide.title}
            aria-selected={slideIndex === index}
            aria-controls={`${uid}-panel-${slideIndex}`}
            onClick={() => jump(slideIndex)}
          />
        ))}
      </div>

      <p className="hp-stage__note">Figures are an illustrative run, not live data.</p>
    </div>
  );
}
