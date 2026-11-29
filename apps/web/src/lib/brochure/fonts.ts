/**
 * The brochure's embedded faces.
 *
 * The body face is Inter (400/600/700) and the numeric/equation face is JetBrains Mono
 * (400) — both registered by the fit report's own font module, which this one reuses
 * rather than re-registers. The display face is Barlow Condensed (700), the condensed
 * face the home page's headlines use, so the brochure carries the same typographic
 * voice as the page.
 *
 * `Font` is imported statically because it is a tiny registry entry point; the heavy
 * renderer is only ever reached through the dynamic import in `export.ts`, so this module
 * is itself part of the lazily-loaded brochure chunk.
 */

import { Font } from "@react-pdf/renderer";
import { registerReportFonts } from "../report/fonts";

export const BROCHURE_FONT_FAMILIES = {
  display: "Barlow Condensed",
  body: "Inter",
  numeric: "JetBrains Mono",
} as const;

let registered = false;

/**
 * Register the brochure's embedded faces. Idempotent: react-pdf keeps a process-global
 * registry, so calling this once per export (or from several exports) is safe.
 *
 * `base` is the public URL prefix in the browser (`/fonts/report`).
 */
export function registerBrochureFonts(base = "/fonts/report"): void {
  if (registered) return;

  // The report's Inter and JetBrains Mono, registered exactly as the fit report does.
  registerReportFonts(base);

  Font.register({
    family: BROCHURE_FONT_FAMILIES.display,
    fonts: [{ src: `${base}/BarlowCondensed-Bold.ttf`, fontWeight: 700 }],
  });

  registered = true;
}
