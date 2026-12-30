/**
 * The statistics report: the standard CurveStudio PDF chrome (header, brand rule, the
 * standard footer with report number and page count) around one tool's recorded output.
 * It prints exactly the result the screen shows — estimates, tests, assumption checks,
 * warnings, tables, the captured plots, the interpretation, the methods fragment and the
 * rows the tool left out — and closes with the app's disclaimer.
 */

import type { ReactElement } from "react";
import { Document, Image, Page, StyleSheet, Text, View } from "@react-pdf/renderer";
import { REPORT_FONT_FAMILIES } from "./fonts";
import type { StatsReportModel, StatsReportTable } from "./statsModel";
import { STATS_DISCLAIMER_PARAGRAPH } from "./statsModel";

export interface StatsReportProps {
  report: StatsReportModel;
  logoDataUrl: string | null;
  watermarkDataUrl: string | null;
}

const A4_HEIGHT = 841.89;
const PAGE_MARGIN = 36;
const TABLE_CHUNK_ROWS = 28;

const BRAND = "#e5461f";
const INK = "#1a1714";
const MUTED = "#6b625b";
const FAINT = "#8a8078";
const RULE = "#d9d0c9";
const ZEBRA = "#fafbfc";
const BOX = "#f6f7f8";
const RED = "#b91c1c";
const GREEN = "#15803d";

const styles = StyleSheet.create({
  page: {
    paddingTop: 64,
    paddingHorizontal: PAGE_MARGIN,
    paddingBottom: 60,
    fontFamily: REPORT_FONT_FAMILIES.body,
    fontSize: 9,
    color: INK,
    lineHeight: 1.35,
  },
  watermark: {
    position: "absolute",
    top: 0,
    left: 0,
    width: "100%",
    height: "100%",
    opacity: 0.06,
  },
  headerLogo: { position: "absolute", top: 24, left: PAGE_MARGIN, height: 22 },
  headerWordmark: {
    position: "absolute",
    top: 28,
    left: PAGE_MARGIN,
    fontSize: 12,
    fontWeight: 700,
    letterSpacing: 1,
    color: BRAND,
  },
  headerTitle: {
    position: "absolute",
    top: 26,
    right: PAGE_MARGIN,
    fontSize: 9,
    fontWeight: 700,
    letterSpacing: 1,
    color: INK,
  },
  headerSubtitle: {
    position: "absolute",
    top: 39,
    right: PAGE_MARGIN,
    fontSize: 7,
    color: MUTED,
  },
  headerRule: {
    position: "absolute",
    top: 52,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN,
    height: 2.2,
    backgroundColor: BRAND,
  },
  title: { fontSize: 22, fontWeight: 700, color: INK },
  subtitle: { fontSize: 9.5, color: MUTED, marginTop: 3 },
  generated: { fontSize: 7.5, color: FAINT, marginTop: 4 },
  section: { marginTop: 16 },
  sectionHeading: {
    fontSize: 11,
    fontWeight: 700,
    color: INK,
    marginBottom: 5,
    paddingBottom: 3,
    borderBottomWidth: 0.6,
    borderBottomColor: RULE,
  },
  subheading: { fontSize: 9, fontWeight: 700, color: INK, marginTop: 8, marginBottom: 2 },
  body: { fontSize: 9, color: INK, lineHeight: 1.45 },
  hint: { fontSize: 8, color: MUTED, lineHeight: 1.4 },
  metaGrid: { flexDirection: "row", gap: 12, marginTop: 10 },
  metaBox: { flex: 1, backgroundColor: BOX, borderRadius: 3, padding: 8 },
  metaLabel: { fontSize: 6.5, color: MUTED, letterSpacing: 0.4 },
  metaValue: { fontSize: 10, fontWeight: 700, color: INK, marginTop: 1 },
  tableHeaderRow: {
    flexDirection: "row",
    backgroundColor: BRAND,
    borderTopLeftRadius: 2,
    borderTopRightRadius: 2,
  },
  tableHeaderCell: {
    color: "#ffffff",
    fontSize: 7.2,
    fontWeight: 700,
    letterSpacing: 0.3,
    paddingVertical: 4,
    paddingHorizontal: 5,
  },
  tableRow: {
    flexDirection: "row",
    alignItems: "center",
    borderBottomWidth: 0.5,
    borderBottomColor: RULE,
  },
  tableRowAlt: { backgroundColor: ZEBRA },
  tableBlockSpaced: { marginTop: 10 },
  tableCell: {
    fontSize: 8,
    color: INK,
    paddingVertical: 3.4,
    paddingHorizontal: 5,
  },
  tableCellNumeric: { fontFamily: REPORT_FONT_FAMILIES.numeric, textAlign: "right" },
  tableCellRight: { textAlign: "right" },
  colFlex: { flex: 1 },
  verdict: { fontSize: 7.5, fontWeight: 700 },
  verdictPass: { color: GREEN },
  verdictCaution: { color: BRAND },
  verdictFail: { color: RED },
  verdictNa: { color: MUTED },
  warning: { fontSize: 8.5, color: RED, lineHeight: 1.4, marginTop: 2 },
  pre: {
    fontSize: 7.5,
    fontFamily: REPORT_FONT_FAMILIES.numeric,
    color: INK,
    backgroundColor: BOX,
    borderRadius: 3,
    padding: 7,
    lineHeight: 1.5,
  },
  plotImage: { width: "100%", borderRadius: 3, marginTop: 4 },
  plotNote: { fontSize: 7.5, color: MUTED, marginTop: 3 },
  footerRule: {
    position: "absolute",
    top: A4_HEIGHT - PAGE_MARGIN,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN,
    height: 1.2,
    backgroundColor: BRAND,
  },
  footerIdentity: {
    position: "absolute",
    top: A4_HEIGHT - PAGE_MARGIN + 3,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN + 64,
    fontSize: 6.5,
    color: MUTED,
  },
  footerPage: {
    position: "absolute",
    top: A4_HEIGHT - PAGE_MARGIN + 3,
    right: PAGE_MARGIN,
    fontFamily: REPORT_FONT_FAMILIES.numeric,
    fontSize: 6.5,
    color: MUTED,
  },
  footerDisclaimer: {
    position: "absolute",
    top: A4_HEIGHT - PAGE_MARGIN + 13,
    left: PAGE_MARGIN,
    right: PAGE_MARGIN,
    fontSize: 6,
    color: FAINT,
  },
});

function chunk<T>(items: T[], size: number): T[][] {
  const blocks: T[][] = [];
  for (let index = 0; index < items.length; index += size) {
    blocks.push(items.slice(index, index + size));
  }
  return blocks.length === 0 ? [[]] : blocks;
}

function SimpleTable({
  columns,
  rows,
}: {
  columns: string[];
  rows: string[][];
}): ReactElement {
  return (
    <>
      <View style={styles.tableHeaderRow}>
        {columns.map((column, index) => (
          <Text
            key={`${column}-${index}`}
            style={[
              styles.tableHeaderCell,
              styles.colFlex,
              index > 0 ? styles.tableCellRight : {},
            ]}
          >
            {column}
          </Text>
        ))}
      </View>
      {rows.map((row, rowIndex) => (
        <View
          key={`row-${rowIndex}`}
          style={[styles.tableRow, rowIndex % 2 === 1 ? styles.tableRowAlt : {}]}
          wrap={false}
        >
          {row.map((cell, cellIndex) => (
            <Text
              key={`cell-${cellIndex}-${cell}`}
              style={[
                styles.tableCell,
                styles.colFlex,
                cellIndex > 0 ? styles.tableCellNumeric : {},
              ]}
            >
              {cell}
            </Text>
          ))}
        </View>
      ))}
    </>
  );
}

function ChunkedTable({ table }: { table: StatsReportTable }): ReactElement {
  const blocks = chunk(table.rows, TABLE_CHUNK_ROWS);
  return (
    <>
      <Text style={styles.subheading}>{table.title}</Text>
      {table.note != null ? <Text style={styles.hint}>{table.note}</Text> : null}
      {blocks.map((rows, index) => (
        <View key={`${table.title}-${index}`} wrap={false} style={index > 0 ? { marginTop: 6 } : { marginTop: 3 }}>
          <SimpleTable columns={table.columns} rows={rows} />
        </View>
      ))}
    </>
  );
}

function verdictStyle(verdict: string): typeof styles.verdictPass {
  if (verdict === "Pass") return styles.verdictPass;
  if (verdict === "Fail") return styles.verdictFail;
  if (verdict === "Not applicable") return styles.verdictNa;
  return styles.verdictCaution;
}

export function StatsReport({
  report,
  logoDataUrl,
  watermarkDataUrl,
}: StatsReportProps): ReactElement {
  const excludedRows = report.excluded.map((row) => [String(row.index + 1), row.reason]);
  const excludedNote =
    report.excludedUnlisted > 0
      ? `${report.excludedUnlisted} more excluded row(s) are not listed.`
      : null;

  return (
    <Document
      title={`${report.title} — statistics report`}
      author="CurveStudio (ConcreteInfo)"
      creator="CurveStudio"
      subject={`Statistics report: ${report.title}`}
      keywords="statistics, hypothesis test, CurveStudio"
    >
      <Page size="A4" style={styles.page}>
        {watermarkDataUrl !== null ? (
          <Image fixed src={watermarkDataUrl} style={styles.watermark} />
        ) : null}

        {logoDataUrl !== null ? (
          <Image fixed src={logoDataUrl} style={styles.headerLogo} />
        ) : (
          <Text fixed style={styles.headerWordmark}>
            CURVESTUDIO
          </Text>
        )}
        <Text fixed style={styles.headerTitle}>
          CURVESTUDIO_STATS_REPORT
        </Text>
        <Text fixed style={styles.headerSubtitle}>
          Statistics report
        </Text>
        <View fixed style={styles.headerRule} />

        <Text style={styles.title}>{report.title}</Text>
        <Text style={styles.subtitle}>
          {report.datasetName !== null ? `${report.datasetName} · ` : ""}
          {report.level !== null
            ? `${report.tool} · Confidence level ${report.level}`
            : report.tool}
        </Text>
        <Text style={styles.generated}>
          {`Generated ${report.generatedAt} IST · CurveStudio v${report.version}`}
        </Text>

        <View style={styles.metaGrid}>
          <View style={styles.metaBox}>
            <Text style={styles.metaLabel}>ROWS OFFERED</Text>
            <Text style={styles.metaValue}>{String(report.counts.offered)}</Text>
          </View>
          <View style={styles.metaBox}>
            <Text style={styles.metaLabel}>ROWS USED</Text>
            <Text style={styles.metaValue}>{String(report.counts.used)}</Text>
          </View>
          <View style={styles.metaBox}>
            <Text style={styles.metaLabel}>ROWS EXCLUDED</Text>
            <Text style={styles.metaValue}>{String(report.counts.excluded)}</Text>
          </View>
        </View>

        {report.inputs.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Inputs</Text>
            <SimpleTable
              columns={["Field", "Value"]}
              rows={report.inputs.map((input) => [input.label, input.value])}
            />
          </View>
        ) : null}

        {report.estimates.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Estimates</Text>
            <SimpleTable
              columns={["Label", "Value", "Std. error", "Lower", "Upper"]}
              rows={report.estimates.map((estimate) => [
                estimate.label,
                estimate.value,
                estimate.se,
                estimate.lower,
                estimate.upper,
              ])}
            />
          </View>
        ) : null}

        {report.tests.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Hypothesis tests</Text>
            {report.tests.map((test, index) => (
              <View key={`${test.name}-${index}`} wrap={false} style={styles.tableRow}>
                <View style={{ flex: 2.2 }}>
                  <Text style={styles.body}>{test.name}</Text>
                  <Text style={styles.hint}>{test.method}</Text>
                  <Text style={styles.hint}>{`H0: ${test.nullHypothesis}`}</Text>
                </View>
                <View style={{ flex: 0.6 }}>
                  <Text style={[styles.hint, styles.tableCellRight]}>statistic</Text>
                  <Text style={[styles.body, styles.tableCellNumeric]}>{test.statistic}</Text>
                </View>
                <View style={{ flex: 0.6 }}>
                  <Text style={[styles.hint, styles.tableCellRight]}>df</Text>
                  <Text style={[styles.body, styles.tableCellNumeric]}>{test.df}</Text>
                </View>
                <View style={{ flex: 0.8 }}>
                  <Text style={[styles.hint, styles.tableCellRight]}>p</Text>
                  <Text style={[styles.body, styles.tableCellNumeric]}>{test.p}</Text>
                </View>
                <View style={{ flex: 1.1 }}>
                  <Text style={[styles.hint, styles.tableCellRight]}>adjusted p</Text>
                  <Text style={[styles.body, styles.tableCellNumeric]}>{test.adjusted}</Text>
                </View>
              </View>
            ))}
          </View>
        ) : null}

        {report.checks.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Assumption checks</Text>
            {report.checks.map((check, index) => (
              <View key={`${check.title}-${index}`} style={styles.tableRow} wrap={false}>
                <View style={{ flex: 1 }}>
                  <View style={{ flexDirection: "row", justifyContent: "space-between" }}>
                    <Text style={styles.body}>{check.title}</Text>
                    <Text style={[styles.verdict, verdictStyle(check.verdict)]}>
                      {check.verdict}
                    </Text>
                  </View>
                  <Text style={styles.hint}>{check.evidence}</Text>
                  {check.explanation !== check.evidence ? (
                    <Text style={styles.hint}>{check.explanation}</Text>
                  ) : null}
                  {check.nextStep !== null ? (
                    <Text style={styles.hint}>{`Next step: ${check.nextStep}`}</Text>
                  ) : null}
                </View>
              </View>
            ))}
          </View>
        ) : null}

        {report.warnings.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Warnings</Text>
            {report.warnings.map((warning, index) => (
              <Text key={`${warning}-${index}`} style={styles.warning}>
                {warning}
              </Text>
            ))}
          </View>
        ) : null}

        {report.tables.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Tables</Text>
            {report.tables.map((table) => (
              <ChunkedTable key={table.title} table={table} />
            ))}
          </View>
        ) : null}

        {report.plots.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Plots</Text>
            {report.plots.map((plot, index) => (
              <View key={`${plot.title}-${index}`} style={{ marginTop: index === 0 ? 4 : 12 }} wrap={false}>
                <Text style={styles.body}>{plot.title}</Text>
                <Image src={plot.image} style={styles.plotImage} />
                {plot.note !== null ? <Text style={styles.plotNote}>{plot.note}</Text> : null}
              </View>
            ))}
          </View>
        ) : null}

        {report.interpretation !== "" ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Interpretation</Text>
            <Text style={styles.body}>{report.interpretation}</Text>
          </View>
        ) : null}

        {report.methodsFragment !== "" ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Methods fragment</Text>
            <Text style={styles.pre}>{report.methodsFragment}</Text>
          </View>
        ) : null}

        {excludedRows.length > 0 ? (
          <View style={styles.section}>
            <Text style={styles.sectionHeading}>Excluded rows</Text>
            {excludedNote !== null ? <Text style={styles.hint}>{excludedNote}</Text> : null}
            <ChunkedTable
              table={{
                title: "Rows left out",
                note: null,
                columns: ["Row (1-based)", "Reason"],
                rows: excludedRows,
              }}
            />
          </View>
        ) : null}

        <View style={styles.section} wrap={false}>
          <Text style={styles.sectionHeading}>Disclaimer</Text>
          <Text style={styles.body}>{STATS_DISCLAIMER_PARAGRAPH}</Text>
        </View>

        <View fixed style={styles.footerRule} />
        <Text fixed style={styles.footerIdentity}>
          {`ConcreteInfo · ${report.reportNo} · Generated ${report.generatedAt} IST`}
        </Text>
        <Text
          fixed
          style={styles.footerPage}
          render={({ pageNumber, totalPages }) => `Page ${pageNumber} of ${totalPages}`}
        />
        <Text fixed style={styles.footerDisclaimer}>
          Results describe agreement with the sample, not compliance or engineering advice —
          verify before use.
        </Text>
      </Page>
    </Document>
  );
}
