/**
 * The button that generates the home-page brochure in the visitor's browser.
 *
 * One component, two placements: the hero's quiet text button and the closing CTA
 * band's button beside "Create an account" and "Sign in". The brochure itself needs no
 * account, so neither placement asks for one.
 *
 * The PDF engine is imported on the click, so the page's first paint never waits for it.
 */

import { useState, type ReactElement } from "react";
import { Download } from "lucide-react";
import { CANONICAL_URL, CONTACT_EMAIL, CONTACT_PHONE } from "../../content/homepage";

export interface BrochureButtonProps {
  /** "quiet" for the hero's text button, "accent" for the closing CTA band. */
  variant: "quiet" | "accent";
}

const FAILURE_NOTE = "The brochure could not be prepared. Please try again.";

export function BrochureButton({ variant }: BrochureButtonProps): ReactElement {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const onClick = async (): Promise<void> => {
    setBusy(true);
    setError(null);
    try {
      const { exportBrochurePdf } = await import("./export");
      await exportBrochurePdf({
        version: __APP_VERSION__,
        canonicalUrl: CANONICAL_URL,
        contactEmail: CONTACT_EMAIL,
        contactPhone: CONTACT_PHONE,
      });
    } catch {
      // A failure is reported inline: the visitor must never be left wondering whether
      // the click did anything.
      setError(FAILURE_NOTE);
    } finally {
      setBusy(false);
    }
  };

  return (
    <span
      className={
        variant === "quiet" ? "hp-brochure__wrap hp-brochure__wrap--quiet" : "hp-brochure__wrap"
      }
    >
      <button
        type="button"
        className={variant === "quiet" ? "hp-brochure" : "btn btn--on-accent btn--pill"}
        onClick={() => void onClick()}
        disabled={busy}
        aria-busy={busy}
      >
        <Download size={15} aria-hidden="true" />
        {busy ? "Preparing…" : "Download the brochure (PDF)"}
      </button>
      {error !== null ? (
        <span className="hp-brochure__error" role="alert">
          {error}
        </span>
      ) : null}
    </span>
  );
}
