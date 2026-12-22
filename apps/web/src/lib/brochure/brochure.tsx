/**
 * The brochure as a react-pdf document: eleven A4 pages in the home page's design
 * language. Pure in the rendering sense — it fetches nothing, touches no DOM and
 * decides no value: `buildBrochureModel()` in `brochureModel.ts` decides every
 * printed value and this module only draws it.
 *
 * The house style: hairline rules, a mono label over a value, the brand accent used
 * sparingly, no gradients, no shadows, no emoji.
 */

import {
  StyleSheet,
  Document,
  Page,
  View,
  Text,
  Image,
  Svg,
  Path,
  Circle,
  Line,
} from "@react-pdf/renderer";
import type { ReactElement } from "react";
import { BROCHURE_FONT_FAMILIES } from "./fonts";
import type {
  BrochureBar,
  BrochureBlock,
  BrochureCard,
  BrochureColumn,
  BrochureFaq,
  BrochureFamily,
  BrochureFit,
  BrochureFitChart,
  BrochureFormat,
  BrochureModel,
  BrochurePage,
} from "./brochureModel";

export interface BrochureProps {
  model: BrochureModel;
  /** The CurveStudio logo, or null when it could not be loaded. */
  logoDataUrl: string | null;
  /** The ConcreteInfo mark, or null when it could not be loaded. */
  concreteInfoLogoDataUrl: string | null;
}

/* ---- the page geometry ------------------------------------------------------------- */

const A4_WIDTH = 595.28;
const A4_HEIGHT = 841.89;
const PAGE_MARGIN = 44;
const CONTENT_WIDTH = A4_WIDTH - PAGE_MARGIN * 2;
const COLUMN_GAP = 20;
const CARD_GAP = 14;
/** The cards of a `cards` block sit three to a row unless the model says otherwise. */
const DEFAULT_CARD_COLUMNS = 3;

/* ---- the palette ------------------------------------------------------------------- */

const INK = "#0d0b09";
const BODY = "#464646";
const MUTED = "#6e6c6c";
const RULE = "#e3e3e3";
const BAND = "#f1f1f1";
const ACCENT = "#e5461f";
const ACCENT_TINT = "#fbeae4";
const TEAL = "#0f7d80";
const AMBER = "#c07d05";

/** The contact line every page's footer carries: brand, e-mail, phone, site. */
const FOOTER_CONTACT =
  "ConcreteInfo CurveStudio · amit@concreteinfo.in · +91 99309 54848 · curvestudio.concreteinfo.online";

/** How far the contact line starts right of the page margin: the footer logo's width
 *  plus a gap. When the logo cannot load, the line starts at the margin itself. */
const WITH_FOOTER_LOGO_INDENT = 41;

/* ---- the styles -------------------------------------------------------------------- */

const styles = StyleSheet.create({
  page: {
    paddingTop: PAGE_MARGIN,
    paddingHorizontal: PAGE_MARGIN,
    paddingBottom: PAGE_MARGIN,
    fontFamily: BROCHURE_FONT_FAMILIES.body,
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.45,
  },
  logo: {
    width: 138,
    height: 37,
    objectFit: "contain",
  },
  concreteInfoLogo: {
    width: 118,
    height: 33,
    objectFit: "contain",
  },
  eyebrowRow: {
    flexDirection: "row",
    alignItems: "center",
    marginBottom: 7,
  },
  eyebrowRule: {
    width: 16,
    height: 1.5,
    backgroundColor: ACCENT,
    marginRight: 8,
  },
  eyebrow: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7,
    color: ACCENT,
    letterSpacing: 1.1,
  },
  coverTitleBlock: {
    marginTop: 6,
  },
  coverTitle: {
    fontFamily: BROCHURE_FONT_FAMILIES.display,
    fontSize: 38,
    fontWeight: 700,
    color: INK,
    lineHeight: 1.06,
    letterSpacing: -1.1,
  },
  coverAccent: {
    color: ACCENT,
  },
  coverLede: {
    fontSize: 11.5,
    color: BODY,
    lineHeight: 1.6,
    marginTop: 20,
    maxWidth: 400,
  },
  coverStats: {
    flexDirection: "row",
    marginTop: 0,
  },
  galleryName: {
    fontSize: 9.5,
    fontWeight: 700,
    color: INK,
    marginTop: 6,
  },
  galleryEq: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7.5,
    color: MUTED,
    marginTop: 2,
  },
  galleryStats: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7,
    color: BODY,
    marginTop: 3,
  },
  galleryNote: {
    fontSize: 7.5,
    color: BODY,
    marginTop: 4,
    lineHeight: 1.35,
  },
  coverStatsPanel: {
    backgroundColor: ACCENT_TINT,
    borderRadius: 6,
    paddingTop: 16,
    paddingBottom: 14,
    paddingHorizontal: 18,
  },
  coverStat: {
    borderTopWidth: 0.9,
    borderTopColor: ACCENT,
    paddingTop: 9,
  },
  coverStatValue: {
    fontFamily: BROCHURE_FONT_FAMILIES.display,
    fontSize: 32,
    fontWeight: 700,
    color: ACCENT,
    lineHeight: 1,
    letterSpacing: -0.9,
  },
  coverStatCaption: {
    fontSize: 8.5,
    color: BODY,
    marginTop: 5,
    lineHeight: 1.35,
  },
  /* the cover's bottom band: the contact block, filled, edge to edge */
  coverBand: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    backgroundColor: BAND,
    paddingTop: 16,
    paddingBottom: 18,
    paddingHorizontal: PAGE_MARGIN,
    flexDirection: "row",
    justifyContent: "space-between",
  },
  coverBandUrl: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 10,
    color: ACCENT,
  },
  coverBandLine: {
    fontSize: 8.5,
    color: BODY,
    marginTop: 5,
  },
  coverBandRight: {
    alignItems: "flex-end",
    justifyContent: "flex-end",
  },
  coverBandNote: {
    fontSize: 8,
    color: MUTED,
    marginTop: 4,
    textAlign: "right",
  },
  sectionTitle: {
    fontFamily: BROCHURE_FONT_FAMILIES.display,
    fontSize: 20,
    fontWeight: 700,
    color: INK,
    lineHeight: 1.12,
    letterSpacing: -0.6,
    marginTop: 3,
  },
  sectionLede: {
    fontSize: 10.5,
    color: MUTED,
    lineHeight: 1.55,
    marginTop: 8,
    maxWidth: 460,
  },
  block: {
    marginTop: 20,
  },
  blockTight: {
    marginTop: 13,
  },
  /* a small mono label over a value */
  label: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7,
    color: MUTED,
    letterSpacing: 0.9,
    textTransform: "uppercase",
  },
  /* ---- the grids ---- */
  gridRow: {
    flexDirection: "row",
    marginBottom: 18,
  },
  gridCell: {
    flexShrink: 0,
  },
  /* ---- cards ---- */
  card: {
    borderTopWidth: 0.7,
    borderTopColor: RULE,
    paddingTop: 7,
  },
  cardTitle: {
    fontSize: 10.5,
    fontWeight: 700,
    color: INK,
    lineHeight: 1.25,
  },
  cardBody: {
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.5,
    marginTop: 4,
  },
  stepNumber: {
    fontFamily: BROCHURE_FONT_FAMILIES.display,
    fontSize: 18,
    fontWeight: 700,
    color: ACCENT,
    lineHeight: 1,
    letterSpacing: -0.4,
    marginBottom: 5,
  },
  cardLabel: {
    marginBottom: 9,
  },
  /* ---- tables ---- */
  tableHeader: {
    flexDirection: "row",
    borderBottomWidth: 0.9,
    borderBottomColor: INK,
    paddingBottom: 4,
    marginBottom: 2,
  },
  tableHeaderCell: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7,
    color: MUTED,
    letterSpacing: 0.8,
    textTransform: "uppercase",
  },
  tableRow: {
    flexDirection: "row",
    borderBottomWidth: 0.5,
    borderBottomColor: RULE,
    paddingVertical: 5,
  },
  tableCellLabel: {
    fontSize: 9.5,
    fontWeight: 600,
    color: INK,
    lineHeight: 1.35,
  },
  tableCellValue: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 9.5,
    color: INK,
    textAlign: "right",
  },
  tableCellProse: {
    fontSize: 9,
    color: BODY,
    lineHeight: 1.45,
  },
  /* ---- the ranking bars ---- */
  barRow: {
    marginBottom: 10,
  },
  barHead: {
    flexDirection: "row",
    alignItems: "flex-end",
    marginBottom: 4,
  },
  barLabel: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 8.5,
    color: INK,
  },
  barValue: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 8.5,
    color: MUTED,
    marginLeft: 8,
  },
  barTrack: {
    height: 8,
    backgroundColor: BAND,
  },
  barFill: {
    height: 8,
    backgroundColor: TEAL,
  },
  barFillBest: {
    height: 8,
    backgroundColor: ACCENT,
  },
  /* ---- the comparison band ---- */
  compareRow: {
    flexDirection: "row",
  },
  compareColumn: {
    padding: 14,
  },
  compareColumnBefore: {
    backgroundColor: BAND,
  },
  compareColumnAfter: {
    borderLeftWidth: 2.5,
    borderLeftColor: ACCENT,
  },
  compareTitle: {
    fontSize: 10.5,
    fontWeight: 700,
    color: MUTED,
    marginBottom: 9,
  },
  compareTitleAfter: {
    fontSize: 10.5,
    fontWeight: 700,
    color: INK,
    marginBottom: 9,
  },
  compareItem: {
    flexDirection: "row",
    marginBottom: 6,
  },
  compareBullet: {
    width: 10,
    fontSize: 9.5,
    color: MUTED,
    lineHeight: 1.5,
  },
  compareBulletAfter: {
    width: 10,
    fontSize: 9.5,
    color: ACCENT,
    lineHeight: 1.5,
  },
  compareItemText: {
    flexGrow: 1,
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.5,
  },
  /* ---- chips and tags ---- */
  chipRow: {
    flexDirection: "row",
    flexWrap: "wrap",
  },
  chip: {
    borderWidth: 0.7,
    borderColor: RULE,
    borderRadius: 2,
    paddingVertical: 5,
    paddingHorizontal: 8,
    marginRight: 7,
    marginBottom: 7,
  },
  chipText: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 8.5,
    color: INK,
  },
  tagRow: {
    flexDirection: "row",
    flexWrap: "wrap",
  },
  tag: {
    flexDirection: "row",
    alignItems: "center",
    marginRight: 18,
    marginBottom: 7,
  },
  tagDot: {
    width: 4,
    height: 4,
    borderRadius: 2,
    backgroundColor: ACCENT,
    marginRight: 7,
  },
  tagText: {
    fontSize: 9.5,
    fontWeight: 600,
    color: INK,
  },
  /* ---- the model gallery ---- */
  fitName: {
    fontSize: 10.5,
    fontWeight: 700,
    color: INK,
  },
  fitEquation: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 8.5,
    color: TEAL,
    marginTop: 4,
  },
  fitStats: {
    flexDirection: "row",
    marginTop: 6,
  },
  fitStat: {
    marginRight: 18,
  },
  fitStatLabel: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 6.5,
    color: MUTED,
    letterSpacing: 0.8,
    textTransform: "uppercase",
  },
  fitStatValue: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 9.5,
    color: INK,
    marginTop: 2,
  },
  fitNote: {
    fontSize: 8.5,
    color: MUTED,
    lineHeight: 1.45,
    marginTop: 6,
  },
  /* ---- the statistical tools ---- */
  familyTitle: {
    fontSize: 9.5,
    fontWeight: 700,
    color: INK,
    marginBottom: 3,
  },
  familyTools: {
    fontSize: 8.5,
    color: BODY,
    lineHeight: 1.45,
    marginBottom: 10,
  },
  /* ---- the export formats ---- */
  formatRow: {
    flexDirection: "row",
  },
  format: {
    borderWidth: 0.7,
    borderColor: RULE,
    borderRadius: 2,
    paddingVertical: 7,
    paddingHorizontal: 10,
    marginRight: 9,
  },
  formatName: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 12,
    fontWeight: 700,
    color: ACCENT,
  },
  formatKind: {
    fontSize: 7,
    color: MUTED,
    marginTop: 3,
  },
  /* ---- lists ---- */
  listTitle: {
    fontSize: 10.5,
    fontWeight: 700,
    color: INK,
    marginBottom: 8,
  },
  listItem: {
    flexDirection: "row",
    marginBottom: 5,
  },
  listBullet: {
    width: 12,
    fontSize: 9.5,
    color: ACCENT,
    lineHeight: 1.5,
  },
  listText: {
    flexGrow: 1,
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.5,
  },
  /* ---- notes ---- */
  note: {
    borderTopWidth: 0.5,
    borderTopColor: RULE,
    paddingTop: 8,
    marginTop: 12,
    fontSize: 9,
    color: MUTED,
    lineHeight: 1.55,
  },
  noteAmber: {
    borderTopWidth: 0.5,
    borderTopColor: AMBER,
    paddingTop: 8,
    marginTop: 12,
    fontSize: 9,
    color: AMBER,
    lineHeight: 1.55,
  },
  /* ---- the FAQ ---- */
  faqItem: {
    borderBottomWidth: 0.5,
    borderBottomColor: RULE,
    paddingBottom: 9,
    marginBottom: 9,
  },
  faqQuestion: {
    fontSize: 10,
    fontWeight: 700,
    color: INK,
  },
  faqAnswer: {
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.5,
    marginTop: 4,
  },
  /* ---- two columns ---- */
  columnsRow: {
    flexDirection: "row",
  },
  /* ---- the footer: the logo, the contact line and the page number, on every page ---- */
  footerRule: {
    position: "absolute",
    bottom: PAGE_MARGIN,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN,
    height: 0.7,
    backgroundColor: RULE,
  },
  footerLogo: {
    position: "absolute",
    bottom: PAGE_MARGIN - 16,
    left: PAGE_MARGIN,
    width: 34,
    height: 9,
    objectFit: "contain",
  },
  footerContact: {
    position: "absolute",
    bottom: PAGE_MARGIN - 14,
    left: PAGE_MARGIN + (WITH_FOOTER_LOGO_INDENT as number),
    right: PAGE_MARGIN + 40,
    fontSize: 7,
    color: MUTED,
  },
  footerPage: {
    position: "absolute",
    bottom: PAGE_MARGIN - 14,
    right: PAGE_MARGIN,
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7.5,
    color: MUTED,
  },
  /* ---- the back cover ---- */
  backTitle: {
    fontFamily: BROCHURE_FONT_FAMILIES.display,
    fontSize: 26,
    fontWeight: 700,
    color: INK,
    lineHeight: 1.08,
    letterSpacing: -0.7,
    marginTop: 16,
  },
  backUrl: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 12,
    color: ACCENT,
    marginTop: 18,
  },
  backFoot: {
    position: "absolute",
    /* clear of the footer's hairline, which sits one margin above the page's edge */
    bottom: PAGE_MARGIN + 26,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN,
    borderTopWidth: 0.7,
    borderTopColor: RULE,
    paddingTop: 14,
  },
  backContactLabel: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 7,
    color: MUTED,
    letterSpacing: 0.9,
    textTransform: "uppercase",
    marginBottom: 7,
  },
  backContact: {
    fontFamily: BROCHURE_FONT_FAMILIES.numeric,
    fontSize: 10,
    color: INK,
    lineHeight: 1.7,
  },
  backLine: {
    fontSize: 9.5,
    color: BODY,
    lineHeight: 1.5,
    marginTop: 10,
  },
  backBrandRow: {
    flexDirection: "row",
    alignItems: "center",
    marginTop: 14,
  },
  backBrandNote: {
    fontSize: 8.5,
    color: MUTED,
    marginLeft: 14,
  },
});

/* ---- the text rules ----------------------------------------------------------------- */

/**
 * The brochure never hyphenates: react-pdf's dictionary would break a word in the
 * middle ("re-action"), which a designed document should not do. The word moves to
 * the next line instead.
 */
const NO_HYPHENATION = { hyphenationCallback: (word: string): string[] => [word] };

/**
 * The embedded faces cover every codepoint the copy uses — Latin, Greek, math
 * operators (U+2212 minus included), sub/superscripts — since the fonts were
 * rebuilt from the full variable sources by `scripts/build_report_fonts.py`.
 * Nothing is substituted on the way in: the equations print the same minus
 * sign the page shows.
 */

/* ---- the layout arithmetic ----------------------------------------------------------- */

/** The width of `count` cells laid across the page, with the gap after each. */
function cellWidth(count: number, gap: number): number {
  return (CONTENT_WIDTH - gap * count) / count;
}

/** The width of a column that takes `share` of the page, less the gutter. */
function columnWidth(share: number): number {
  return CONTENT_WIDTH * share - COLUMN_GAP / 2;
}

/** Split a list into rows of `size`, so a grid is drawn row by row and never squeezed. */
function rows<T>(items: readonly T[], size: number): T[][] {
  const laidOut: T[][] = [];
  for (let i = 0; i < items.length; i += size) laidOut.push(items.slice(i, i + size));
  return laidOut;
}

/* ---- the blocks --------------------------------------------------------------------- */

function renderGrid<T>(
  items: readonly T[],
  columns: number,
  keyOf: (item: T) => string,
  renderCell: (item: T, index: number) => ReactElement,
): ReactElement {
  const width = cellWidth(columns, CARD_GAP);
  return (
    <View>
      {rows(items, columns).map((row, rowIndex) => (
        <View key={`row-${rowIndex}`} style={styles.gridRow}>
          {row.map((item, index) => (
            <View
              key={keyOf(item)}
              style={[styles.gridCell, { width, marginRight: CARD_GAP }]}
            >
              {renderCell(item, rowIndex * columns + index)}
            </View>
          ))}
        </View>
      ))}
    </View>
  );
}

function renderSteps(cards: readonly BrochureCard[]): ReactElement {
  return renderGrid(cards, 2, (card) => card.title, (card, index) => (
    <View style={styles.card}>
      <Text {...NO_HYPHENATION} style={styles.stepNumber}>
        {String(index + 1).padStart(2, "0")}
      </Text>
      <Text {...NO_HYPHENATION} style={styles.cardTitle}>
        {card.title}
      </Text>
      {card.body !== undefined ? (
        <Text {...NO_HYPHENATION} style={styles.cardBody}>
          {card.body}
        </Text>
      ) : null}
    </View>
  ));
}

function renderCards(
  cards: readonly BrochureCard[],
  label: string | undefined,
  columns: number,
): ReactElement {
  return (
    <View>
      {label !== undefined ? (
        <Text {...NO_HYPHENATION} style={[styles.label, styles.cardLabel]}>
          {label}
        </Text>
      ) : null}
      {renderGrid(cards, columns, (card) => card.title, (card) => (
        <View style={styles.card}>
          <Text {...NO_HYPHENATION} style={styles.cardTitle}>
            {card.title}
          </Text>
          {card.body !== undefined ? (
            <Text {...NO_HYPHENATION} style={styles.cardBody}>
              {card.body}
            </Text>
          ) : null}
        </View>
      ))}
    </View>
  );
}

function renderTable(
  header: readonly string[],
  rows: readonly (readonly string[])[],
  numeric: boolean,
): ReactElement {
  const valueWidth = numeric ? 96 : CONTENT_WIDTH * 0.56;
  return (
    <View>
      <View style={styles.tableHeader}>
        <Text {...NO_HYPHENATION} style={[styles.tableHeaderCell, { flexGrow: 1 }]}>
          {header[0]}
        </Text>
        <Text
          {...NO_HYPHENATION}
          style={[
            styles.tableHeaderCell,
            { width: valueWidth, textAlign: numeric ? "right" : "left" },
          ]}
        >
          {header[1] ?? ""}
        </Text>
      </View>
      {rows.map((row) => (
        <View key={row[0]} style={styles.tableRow}>
          <Text {...NO_HYPHENATION} style={[styles.tableCellLabel, { flexGrow: 1, paddingRight: 10 }]}>
            {row[0]}
          </Text>
          <Text
            {...NO_HYPHENATION}
            style={[numeric ? styles.tableCellValue : styles.tableCellProse, { width: valueWidth }]}
          >
            {row[1] ?? ""}
          </Text>
        </View>
      ))}
    </View>
  );
}

function renderBars(rows: readonly BrochureBar[], note: string, trackWidth: number): ReactElement {
  return (
    <View>
      {rows.map((row) => (
        <View key={row.label} style={styles.barRow}>
          <View style={styles.barHead}>
            <Text {...NO_HYPHENATION} style={styles.barLabel}>
              {row.label}
            </Text>
            <Text {...NO_HYPHENATION} style={styles.barValue}>
              {row.value}
            </Text>
          </View>
          <View style={styles.barTrack}>
            <View
              style={[
                row.best ? styles.barFillBest : styles.barFill,
                { width: Math.max(2, row.fraction * trackWidth) },
              ]}
            />
          </View>
        </View>
      ))}
      <Text {...NO_HYPHENATION} style={[styles.note, { marginTop: 4 }]}>
        {note}
      </Text>
    </View>
  );
}

function renderCompare(before: BrochureColumn, after: BrochureColumn): ReactElement {
  const width = (CONTENT_WIDTH - COLUMN_GAP) / 2;
  return (
    <View style={styles.compareRow}>
      <View style={[styles.compareColumn, styles.compareColumnBefore, { width }]}>
        <Text {...NO_HYPHENATION} style={styles.compareTitle}>
          {before.title}
        </Text>
        {before.items.map((item) => (
          <View key={item} style={styles.compareItem}>
            <Text {...NO_HYPHENATION} style={styles.compareBullet}>
              —
            </Text>
            <Text {...NO_HYPHENATION} style={styles.compareItemText}>
              {item}
            </Text>
          </View>
        ))}
      </View>
      <View style={[styles.compareColumn, styles.compareColumnAfter, { width }]}>
        <Text {...NO_HYPHENATION} style={styles.compareTitleAfter}>
          {after.title}
        </Text>
        {after.items.map((item) => (
          <View key={item} style={styles.compareItem}>
            <Text {...NO_HYPHENATION} style={styles.compareBulletAfter}>
              —
            </Text>
            <Text {...NO_HYPHENATION} style={styles.compareItemText}>
              {item}
            </Text>
          </View>
        ))}
      </View>
    </View>
  );
}

function renderChips(items: readonly string[]): ReactElement {
  return (
    <View style={styles.chipRow}>
      {items.map((item) => (
        <View key={item} style={styles.chip}>
          <Text {...NO_HYPHENATION} style={styles.chipText}>
            {item}
          </Text>
        </View>
      ))}
    </View>
  );
}

function renderTags(items: readonly string[]): ReactElement {
  return (
    <View style={styles.tagRow}>
      {items.map((item) => (
        <View key={item} style={styles.tag}>
          <View style={styles.tagDot} />
          <Text {...NO_HYPHENATION} style={styles.tagText}>
            {item}
          </Text>
        </View>
      ))}
    </View>
  );
}

function renderFits(fits: readonly BrochureFit[]): ReactElement {
  return renderGrid(fits, 2, (fit) => fit.name, (fit) => (
    <View style={styles.card}>
      <Text {...NO_HYPHENATION} style={styles.fitName}>
        {fit.name}
      </Text>
      <Text {...NO_HYPHENATION} style={styles.fitEquation}>
        {fit.equation}
      </Text>
      <View style={styles.fitStats}>
        <View style={styles.fitStat}>
          <Text {...NO_HYPHENATION} style={styles.fitStatLabel}>
            R²
          </Text>
          <Text {...NO_HYPHENATION} style={styles.fitStatValue}>
            {fit.r2}
          </Text>
        </View>
        <View style={styles.fitStat}>
          <Text {...NO_HYPHENATION} style={styles.fitStatLabel}>
            RMSE
          </Text>
          <Text {...NO_HYPHENATION} style={styles.fitStatValue}>
            {fit.rmse}
          </Text>
        </View>
      </View>
      <Text {...NO_HYPHENATION} style={styles.fitNote}>
        {fit.note}
      </Text>
    </View>
  ));
}

function renderFamilies(columns: readonly (readonly BrochureFamily[])[]): ReactElement {
  const width = cellWidth(columns.length, COLUMN_GAP);
  return (
    <View style={styles.gridRow}>
      {columns.map((column, index) => (
        <View
          key={`column-${index}`}
          style={[styles.gridCell, { width, marginRight: COLUMN_GAP }]}
        >
          {column.map((family) => (
            <View key={family.title}>
              <Text {...NO_HYPHENATION} style={styles.familyTitle}>
                {family.title}
              </Text>
              <Text {...NO_HYPHENATION} style={styles.familyTools}>
                {family.tools.join(" · ")}
              </Text>
            </View>
          ))}
        </View>
      ))}
    </View>
  );
}

function renderFormats(formats: readonly BrochureFormat[]): ReactElement {
  return (
    <View style={styles.formatRow}>
      {formats.map((format) => (
        <View key={format.format} style={styles.format}>
          <Text {...NO_HYPHENATION} style={styles.formatName}>
            {format.format}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.formatKind}>
            {format.kind}
          </Text>
        </View>
      ))}
    </View>
  );
}

function renderList(title: string, items: readonly string[]): ReactElement {
  return (
    <View>
      <Text {...NO_HYPHENATION} style={styles.listTitle}>
        {title}
      </Text>
      {items.map((item) => (
        <View key={item} style={styles.listItem}>
          <Text {...NO_HYPHENATION} style={styles.listBullet}>
            —
          </Text>
          <Text {...NO_HYPHENATION} style={styles.listText}>
            {item}
          </Text>
        </View>
      ))}
    </View>
  );
}

function renderFaq(entries: readonly BrochureFaq[]): ReactElement {
  return (
    <View>
      {entries.map((entry) => (
        <View key={entry.question} style={styles.faqItem}>
          <Text {...NO_HYPHENATION} style={styles.faqQuestion}>
            {entry.question}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.faqAnswer}>
            {entry.answer}
          </Text>
        </View>
      ))}
    </View>
  );
}

/**
 * Draw one block. `width` is the width the block may use — the full content width at
 * the top of a page, or a column's own width inside a `columns` block.
 */
/* ---- the charts --------------------------------------------------------------------- */

/**
 * The gallery's chart: the scatter, the fitted curve and the confidence band, drawn
 * from the model's normalised geometry into whatever box the page has. Axes are
 * hairlines; the band is the accent at a whisper; nothing else decorates it.
 */
function FitChartDrawing({
  chart,
  width,
  height,
}: {
  chart: BrochureFitChart;
  width: number;
  height: number;
}): ReactElement {
  const pad = 5;
  const plotW = width - pad * 2;
  const plotH = height - pad * 2;
  const x = (nx: number): number => pad + nx * plotW;
  const y = (ny: number): number => pad + (1 - ny) * plotH;
  const path = (points: readonly (readonly [number, number])[]): string =>
    points.map(([nx, ny], i) => `${i === 0 ? "M" : "L"} ${x(nx).toFixed(2)} ${y(ny).toFixed(2)}`).join(" ");
  const band = `${path(chart.bandUpper)} ${chart.bandLower
    .slice()
    .reverse()
    .map(([nx, ny]) => `L ${x(nx).toFixed(2)} ${y(ny).toFixed(2)}`)
    .join(" ")} Z`;
  return (
    <Svg width={width} height={height}>
      <Line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke={RULE} strokeWidth={0.7} />
      <Line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke={RULE} strokeWidth={0.7} />
      <Path d={band} fill={ACCENT} fillOpacity={0.12} strokeWidth={0} />
      <Path d={path(chart.curve)} stroke={ACCENT} strokeWidth={1.1} fill="none" />
      {chart.points.map(([nx, ny], i) => (
        <Circle key={i} cx={x(nx)} cy={y(ny)} r={1.5} fill={INK} />
      ))}
    </Svg>
  );
}

/** The library page's six fitted shapes, three charts to a row, each in a hairline card.
 *  Three by two fills the page's remaining height exactly: two rows would spill a stub
 *  page, three rows would leave one. */
function renderGallery(charts: readonly BrochureFitChart[], width: number): ReactElement {
  const gap = 12;
  const cellW = (width - gap * 2) / 3;
  const rows: (readonly BrochureFitChart[])[] = [];
  for (let i = 0; i < charts.length; i += 3) rows.push(charts.slice(i, i + 3));
  return (
    <View>
      {rows.map((row, rowIndex) => (
        <View
          key={rowIndex}
          style={{ flexDirection: "row", marginBottom: rowIndex < rows.length - 1 ? gap : 0 }}
        >
          {row.map((chart, cellIndex) => (
            <View
              key={chart.name}
              style={{
                width: cellW,
                marginRight: cellIndex < row.length - 1 ? gap : 0,
                borderWidth: 0.7,
                borderColor: RULE,
                borderRadius: 4,
                paddingTop: 8,
                paddingHorizontal: 9,
                paddingBottom: 7,
              }}
            >
              <FitChartDrawing chart={chart} width={cellW - 18} height={64} />
              <Text {...NO_HYPHENATION} style={styles.galleryName}>
                {chart.name}
              </Text>
              <Text {...NO_HYPHENATION} style={styles.galleryEq}>
                {chart.equation}
              </Text>
              <Text {...NO_HYPHENATION} style={styles.galleryStats}>
                {`R² ${chart.r2} · RMSE ${chart.rmse}`}
              </Text>
              <Text style={styles.galleryNote}>{chart.note}</Text>
            </View>
          ))}
        </View>
      ))}
    </View>
  );
}

/** A miniature fit report, drawn so the reader sees the artefact the exports produce. */
function renderReportPreview(block: Extract<BrochureBlock, { kind: "reportPreview" }>): ReactElement {
  const cardW = 320;
  const innerW = cardW - 28;
  return (
    <View style={{ alignItems: "center", marginTop: 2, marginBottom: 8 }}>
      <View
        style={{
          width: cardW,
          borderWidth: 0.9,
          borderColor: RULE,
          borderRadius: 4,
          paddingTop: 12,
          paddingHorizontal: 14,
          paddingBottom: 10,
        }}
      >
        <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
          <Text {...NO_HYPHENATION} style={{ fontFamily: BROCHURE_FONT_FAMILIES.numeric, fontSize: 7, color: ACCENT, letterSpacing: 1 }}>
            FIT REPORT
          </Text>
          <Text {...NO_HYPHENATION} style={{ fontSize: 7, color: MUTED }}>
            ConcreteInfo CurveStudio
          </Text>
        </View>
        <Text {...NO_HYPHENATION} style={{ fontFamily: BROCHURE_FONT_FAMILIES.numeric, fontSize: 8.5, color: INK, marginTop: 5 }}>
          {block.chart.equation}
        </Text>
        <View style={{ marginTop: 6 }}>
          <FitChartDrawing chart={block.chart} width={innerW} height={92} />
        </View>
        <View style={{ marginTop: 4 }}>
          {block.rows.map(([label, value]) => (
            <View
              key={label}
              style={{
                flexDirection: "row",
                justifyContent: "space-between",
                borderTopWidth: 0.5,
                borderTopColor: RULE,
                paddingTop: 3,
                marginTop: 3,
              }}
            >
              <Text {...NO_HYPHENATION} style={{ fontSize: 7.5, color: BODY }}>
                {label}
              </Text>
              <Text {...NO_HYPHENATION} style={{ fontFamily: BROCHURE_FONT_FAMILIES.numeric, fontSize: 7.5, color: INK }}>
                {value}
              </Text>
            </View>
          ))}
        </View>
      </View>
    </View>
  );
}

function renderBlock(block: BrochureBlock, width: number): ReactElement {
  switch (block.kind) {
    case "steps":
      return renderSteps(block.cards);
    case "cards":
      return renderCards(block.cards, block.label, block.columns ?? DEFAULT_CARD_COLUMNS);
    case "table":
      return renderTable(block.header, block.rows, block.numeric === true);
    case "bars":
      return renderBars(block.rows, block.note, width);
    case "compare":
      return renderCompare(block.before, block.after);
    case "chips":
      return renderChips(block.items);
    case "tags":
      return renderTags(block.items);
    case "fits":
      return renderFits(block.fits);
    case "families":
      return renderFamilies(block.columns);
    case "formats":
      return renderFormats(block.formats);
    case "gallery":
      return renderGallery(block.charts, width);
    case "reportPreview":
      return renderReportPreview(block);
    case "list":
      return renderList(block.title, block.items);
    case "note":
      return (
        <Text {...NO_HYPHENATION} style={block.tone === "amber" ? styles.noteAmber : styles.note}>
          {block.text}
        </Text>
      );
    case "faq":
      return renderFaq(block.entries);
    case "columns": {
      const leftShare = block.share ?? 0.44;
      return (
        <View style={styles.columnsRow}>
          <View style={{ width: CONTENT_WIDTH * leftShare, paddingRight: COLUMN_GAP / 2 }}>
            {block.left.map((child, index) => (
              <View key={`left-${index}`} style={index === 0 ? undefined : styles.blockTight}>
                {renderBlock(child, columnWidth(leftShare))}
              </View>
            ))}
          </View>
          <View
            style={{
              width: CONTENT_WIDTH * (1 - leftShare),
              paddingLeft: COLUMN_GAP / 2,
            }}
          >
            {block.right.map((child, index) => (
              <View key={`right-${index}`} style={index === 0 ? undefined : styles.blockTight}>
                {renderBlock(child, columnWidth(1 - leftShare))}
              </View>
            ))}
          </View>
        </View>
      );
    }
    default:
      return <View />;
  }
}

/* ---- the pages ---------------------------------------------------------------------- */

function CoverPage({
  page,
  logoDataUrl,
}: {
  page: Extract<BrochurePage, { kind: "cover" }>;
  logoDataUrl: string | null;
}): ReactElement {
  const width = cellWidth(page.stats.length, CARD_GAP);
  return (
    <Page size={[A4_WIDTH, A4_HEIGHT]} style={styles.page}>
      {logoDataUrl !== null ? <Image src={logoDataUrl} style={styles.logo} /> : null}
      <View style={[styles.eyebrowRow, { marginTop: logoDataUrl !== null ? 46 : 0 }]}>
        <View style={styles.eyebrowRule} />
        <Text {...NO_HYPHENATION} style={styles.eyebrow}>
          {page.eyebrow}
        </Text>
      </View>
      <View style={styles.coverTitleBlock}>
        {page.headline.map((line) => (
          <Text key={line} {...NO_HYPHENATION} style={styles.coverTitle}>
            {line}
          </Text>
        ))}
        <Text {...NO_HYPHENATION} style={[styles.coverTitle, styles.coverAccent]}>
          {page.headlineAccent}
        </Text>
      </View>
      <Text {...NO_HYPHENATION} style={styles.coverLede}>
        {page.lede}
      </Text>
      {/* the stats sit in the lower half, so the cover reads head → proof → contact */}
      <View style={{ flexGrow: 1 }} />
      <View style={styles.coverStatsPanel}>
        <View style={styles.coverStats}>
          {page.stats.map((stat) => (
            <View
              key={stat.caption}
              style={[styles.gridCell, { width, marginRight: CARD_GAP }]}
            >
              <View style={styles.coverStat}>
                <Text {...NO_HYPHENATION} style={styles.coverStatValue}>
                  {stat.value}
                </Text>
                <Text {...NO_HYPHENATION} style={styles.coverStatCaption}>
                  {stat.caption}
                </Text>
              </View>
            </View>
          ))}
        </View>
      </View>
      <View style={{ height: 30 }} />
      <View style={styles.coverBand}>
        <View>
          <Text {...NO_HYPHENATION} style={styles.coverBandUrl}>
            {page.canonicalUrl}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.coverBandLine}>
            {page.contactEmail}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.coverBandLine}>
            {page.contactPhone}
          </Text>
        </View>
        <View style={styles.coverBandRight}>
          <Text {...NO_HYPHENATION} style={styles.coverBandNote}>
            {page.licence}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.coverBandNote}>
            {page.productLine}
          </Text>
          <Text {...NO_HYPHENATION} style={styles.coverBandNote}>
            {`Generated ${page.generatedAt} · CurveStudio v${page.version}`}
          </Text>
        </View>
      </View>
    </Page>
  );
}

/** The footer every page except the cover carries: the logo, the contact line and the
 *  page number, above one hairline rule. The number is passed in as a literal because
 *  every page of this document is exactly one react-pdf Page, so the model knows it —
 *  the render-prop text refuses to render from inside a nested component. */
function PageFooter({
  logoDataUrl,
  pageNumber,
}: {
  logoDataUrl: string | null;
  pageNumber?: string;
}): ReactElement {
  return (
    <>
      <View fixed style={styles.footerRule} />
      {logoDataUrl !== null ? <Image fixed src={logoDataUrl} style={styles.footerLogo} /> : null}
      <Text
        fixed
        {...NO_HYPHENATION}
        style={[
          styles.footerContact,
          ...(logoDataUrl === null ? [{ left: PAGE_MARGIN }] : []),
        ]}
      >
        {FOOTER_CONTACT}
      </Text>
      {pageNumber !== undefined ? (
        <Text fixed {...NO_HYPHENATION} style={styles.footerPage}>
          {pageNumber}
        </Text>
      ) : null}
    </>
  );
}

function SectionPage({
  page,
  logoDataUrl,
  pageNumber,
}: {
  page: Extract<BrochurePage, { kind: "section" }>;
  logoDataUrl: string | null;
  pageNumber: string;
}): ReactElement {
  return (
    <Page size={[A4_WIDTH, A4_HEIGHT]} style={styles.page}>
      <View style={styles.eyebrowRow}>
        <View style={styles.eyebrowRule} />
        <Text {...NO_HYPHENATION} style={styles.eyebrow}>
          {page.eyebrow}
        </Text>
      </View>
      <Text {...NO_HYPHENATION} style={styles.sectionTitle}>
        {page.title}
      </Text>
      {page.lede !== undefined ? (
        <Text {...NO_HYPHENATION} style={styles.sectionLede}>
          {page.lede}
        </Text>
      ) : null}
      {page.blocks.map((block, index) => (
        <View key={`block-${index}`} style={index === 0 ? styles.block : styles.blockTight}>
          {renderBlock(block, CONTENT_WIDTH)}
        </View>
      ))}
      <PageFooter logoDataUrl={logoDataUrl} pageNumber={pageNumber} />
    </Page>
  );
}

function BackPage({
  page,
  logoDataUrl,
  concreteInfoLogoDataUrl,
  pageNumber,
}: {
  page: Extract<BrochurePage, { kind: "back" }>;
  logoDataUrl: string | null;
  concreteInfoLogoDataUrl: string | null;
  pageNumber: string;
}): ReactElement {
  return (
    <Page size={[A4_WIDTH, A4_HEIGHT]} style={styles.page}>
      <Text {...NO_HYPHENATION} style={styles.backTitle}>
        {page.title}
      </Text>
      <Text {...NO_HYPHENATION} style={styles.backUrl}>
        {page.canonicalUrl}
      </Text>
      <View style={styles.backFoot}>
        <Text {...NO_HYPHENATION} style={styles.backContactLabel}>
          Contact
        </Text>
        <Text {...NO_HYPHENATION} style={styles.backContact}>
          {`Write to us — ${page.contactEmail}`}
        </Text>
        <Text {...NO_HYPHENATION} style={styles.backContact}>
          {`Call — ${page.contactPhone}`}
        </Text>
        <Text {...NO_HYPHENATION} style={styles.backContact}>
          {`Online — ${page.canonicalUrl}`}
        </Text>
        <Text {...NO_HYPHENATION} style={styles.backLine}>
          {page.productLine}
        </Text>
        <Text {...NO_HYPHENATION} style={styles.backLine}>
          {page.licence}
        </Text>
        <View style={styles.backBrandRow}>
          {concreteInfoLogoDataUrl !== null ? (
            <Image src={concreteInfoLogoDataUrl} style={styles.concreteInfoLogo} />
          ) : null}
          <Text {...NO_HYPHENATION} style={styles.backBrandNote}>
            {page.brandLine}
          </Text>
        </View>
      </View>
      <PageFooter logoDataUrl={logoDataUrl} pageNumber={pageNumber} />
    </Page>
  );
}

export function Brochure({
  model,
  logoDataUrl,
  concreteInfoLogoDataUrl,
}: BrochureProps): ReactElement {
  return (
    <Document
      title={model.title}
      author={model.author}
      creator="CurveStudio"
      subject={model.subject}
      keywords="curve fitting, statistics, AICc, model ranking, CurveStudio, brochure"
    >
      {model.pages.map((page, index) => {
        if (page.kind === "cover") {
          return <CoverPage key="cover" page={page} logoDataUrl={logoDataUrl} />;
        }
        if (page.kind === "back") {
          return (
            <BackPage
              key="back"
              page={page}
              logoDataUrl={logoDataUrl}
              concreteInfoLogoDataUrl={concreteInfoLogoDataUrl}
              pageNumber={`${model.pages.length} / ${model.pages.length}`}
            />
          );
        }
        return (
          <SectionPage
            key={`section-${index}`}
            page={page}
            logoDataUrl={logoDataUrl}
            pageNumber={`${index + 1} / ${model.pages.length}`}
          />
        );
      })}
    </Document>
  );
}
