/**
 * The brochure's embedded faces.
 *
 * The body face is Inter (400/600/700) and the numeric/equation face is JetBrains Mono
 * (400) — both registered by the fit report's own font module, which this one reuses
 * rather than re-registers. The display face is Inter too, at weight 700, so the
 * brochure carries the same typographic voice as the page.
 *
 * The registration itself is lazy: the heavy renderer is only ever reached through the
 * dynamic import in `export.ts`, so this module is part of the lazily-loaded brochure
 * chunk.
 */

import { registerReportFonts } from "../report/fonts";

export const BROCHURE_FONT_FAMILIES = {
  /** The display face: Inter at weight 700, set against the same family's body weight. */
  display: "Inter",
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

  // The report's Inter (400/600/700) and JetBrains Mono, registered exactly as the fit
  // report does. The display face is Inter as well, so there is nothing to add here.
  registerReportFonts(base);

  registered = true;
}
