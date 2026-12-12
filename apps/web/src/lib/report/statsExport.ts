/**
 * The statistics report's browser entry point: render the recorded tool result with the
 * same PDF engine and chrome as the fit report, then download it. Loaded lazily by the
 * workspace so the renderer stays in its own chunk.
 */

import { createElement, type ReactElement } from "react";
import type { DocumentProps } from "@react-pdf/renderer";
import type { ToolResult } from "../../api/client";
import { istFileStamp } from "./export";
import { statsReportModel, type StatsReportMeta } from "./statsModel";

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

/** `curvestudio-stats-<tool>-<YYYYMMDD-HHmm>.pdf`. */
export function statsReportFileName(tool: string, date: Date): string {
  const slug =
    tool
      .toLowerCase()
      .replace(/[^a-z0-9._-]+/g, "-")
      .replace(/^[-.]+|[-.]+$/g, "") || "tool";
  return `curvestudio-stats-${slug}-${istFileStamp(date)}.pdf`;
}

/**
 * Render the statistics report in the browser and download it.
 *
 * `@react-pdf/renderer` is the same pinned engine the fit report uses; it is imported
 * dynamically so it only loads when a report is exported.
 */
export async function exportStatsPdf(
  result: ToolResult,
  meta: StatsReportMeta,
): Promise<void> {
  const generatedAt = meta.generatedAt ?? new Date();
  const report = statsReportModel(result, { ...meta, generatedAt });

  const [{ pdf }, { registerReportFonts }, { StatsReport }, assets] = await Promise.all([
    import("@react-pdf/renderer"),
    import("./fonts"),
    import("./statsReport"),
    import("./assets"),
  ]);

  registerReportFonts();

  const [logoDataUrl, watermarkDataUrl] = await Promise.all([
    assets.loadLogoDataUrl(),
    assets.loadWatermarkDataUrl(),
  ]);

  // `StatsReport` only renders a `<Document>`; the cast supplies react-pdf's element type.
  const document = createElement(StatsReport, {
    report,
    logoDataUrl,
    watermarkDataUrl,
  }) as ReactElement<DocumentProps>;

  const blob = await pdf(document).toBlob();
  downloadBlob(blob, statsReportFileName(result.tool, generatedAt));
}
