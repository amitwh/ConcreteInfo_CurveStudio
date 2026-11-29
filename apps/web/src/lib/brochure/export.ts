/**
 * The browser export entry point for the home-page brochure.
 *
 * The brochure is generated in the visitor's browser: no server round trip, no login
 * and no account — the home page is anonymous and the brochure carries no user data.
 *
 * The renderer, the fonts, the document and the images are all imported dynamically,
 * so the heavy PDF engine lives in its own chunk and only loads when a visitor asks
 * for the brochure.
 */

import { createElement, type ReactElement } from "react";
import type { DocumentProps } from "@react-pdf/renderer";
import { istFileStamp } from "../report/export";
import { buildBrochureModel, type BrochureMeta } from "./brochureModel";

export type BrochureExportOptions = BrochureMeta;

/** `curvestudio-brochure-<YYYYMMDD-HHmm>.pdf`, stamped in IST. */
export function brochureFileName(date: Date): string {
  return `curvestudio-brochure-${istFileStamp(date)}.pdf`;
}

function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

/**
 * Render the brochure in the browser and download it.
 *
 * `@react-pdf/renderer` 4.9.0 is already a dependency of this app (the fit report
 * uses it); it is imported dynamically here so the engine is a separate chunk.
 */
export async function exportBrochurePdf(options: BrochureExportOptions): Promise<void> {
  const generatedAt = options.generatedAt ?? new Date();
  const model = buildBrochureModel({ ...options, generatedAt });

  const [{ pdf }, { registerBrochureFonts }, { Brochure }, assets] = await Promise.all([
    import("@react-pdf/renderer"),
    import("./fonts"),
    import("./brochure"),
    import("./assets"),
  ]);

  registerBrochureFonts();

  const [logoDataUrl, concreteInfoLogoDataUrl] = await Promise.all([
    assets.loadLogoDataUrl(),
    assets.loadConcreteInfoLogoDataUrl(),
  ]);

  // `Brochure` only renders a `<Document>`; the cast supplies react-pdf's element type
  // for the component's own props.
  const document = createElement(Brochure, {
    model,
    logoDataUrl,
    concreteInfoLogoDataUrl,
  }) as unknown as ReactElement<DocumentProps>;
  const blob = await pdf(document).toBlob();

  downloadBlob(blob, brochureFileName(generatedAt));
}
