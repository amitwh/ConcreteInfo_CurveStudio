/**
 * The images the brochure embeds. The CurveStudio logo is the fit report's own loader,
 * reused as it is; the ConcreteInfo mark on the back cover is this module's.
 *
 * Everything here touches `fetch` and `FileReader`, so it is dynamically imported by
 * `export.ts` and never by the pure brochure-model tests. The images are turned into
 * data URLs because react-pdf must be able to render the document without a second
 * network round-trip for every page.
 */

export { loadLogoDataUrl } from "../report/assets";

const CONCRETE_INFO_LOGO_URL = "/concreteinfo-logo.png";

function blobToDataUrl(blob: Blob): Promise<string | null> {
  return new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : null);
    reader.onerror = () => resolve(null);
    reader.readAsDataURL(blob);
  });
}

/** The ConcreteInfo mark printed on the back cover, or null when unavailable. */
export async function loadConcreteInfoLogoDataUrl(): Promise<string | null> {
  try {
    const response = await fetch(CONCRETE_INFO_LOGO_URL);
    if (!response.ok) return null;
    return await blobToDataUrl(await response.blob());
  } catch {
    return null;
  }
}
