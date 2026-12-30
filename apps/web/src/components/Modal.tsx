/**
 * An accessible overlay panel: Help and About open in one, so the workspace underneath
 * stays mounted (looking something up never costs the user their selection or a running
 * analysis). Escape and the backdrop close it; focus enters the panel, Tab and Shift+Tab
 * stay inside it, and focus returns to the trigger afterwards; the page behind does not
 * scroll.
 */

import {
  useEffect,
  useRef,
  type ReactElement,
  type ReactNode,
  type RefObject,
} from "react";
import { X } from "lucide-react";

const FOCUSABLE_SELECTOR = [
  "a[href]",
  "button:not([disabled])",
  "input:not([disabled])",
  "select:not([disabled])",
  "textarea:not([disabled])",
  '[tabindex]:not([tabindex="-1"])',
].join(",");

/** The tabbable controls inside a dialog panel, in document order. */
function focusableElements(panel: HTMLElement): HTMLElement[] {
  return Array.from(panel.querySelectorAll<HTMLElement>(FOCUSABLE_SELECTOR)).filter(
    (element) => !element.hasAttribute("hidden") && element.getAttribute("aria-hidden") !== "true",
  );
}

/**
 * The shared dialog focus contract: focus moves into the panel, Tab and Shift+Tab stay
 * inside it, Escape closes it, the page behind does not scroll, and focus returns to
 * whatever opened it once the panel unmounts.
 */
export function useDialogFocus<T extends HTMLElement>(
  panelRef: RefObject<HTMLElement | null>,
  onClose: () => void,
  initialFocusRef?: RefObject<T | null>,
): void {
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const overflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    (initialFocusRef?.current ?? panelRef.current)?.focus();
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.key === "Escape") {
        event.preventDefault();
        onCloseRef.current();
        return;
      }
      if (event.key !== "Tab") return;
      const panel = panelRef.current;
      if (panel === null) return;
      const focusable = focusableElements(panel);
      if (focusable.length === 0) {
        event.preventDefault();
        panel.focus();
        return;
      }
      const first = focusable[0]!;
      const last = focusable[focusable.length - 1]!;
      const active = document.activeElement as HTMLElement | null;
      const index = active === null ? -1 : focusable.indexOf(active);
      if (index === -1) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
        return;
      }
      if (event.shiftKey && index === 0) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && index === focusable.length - 1) {
        event.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      document.body.style.overflow = overflow;
      previous?.focus?.();
    };
  }, [panelRef, initialFocusRef]);
}

export interface ModalProps {
  title: string;
  onClose: () => void;
  children: ReactNode;
  /** "sheet" is the tall, wide panel Help and About need; "panel" the compact default. */
  variant?: "panel" | "sheet";
  labelledBy?: string;
}

export function Modal({
  title,
  onClose,
  children,
  variant = "panel",
  labelledBy,
}: ModalProps): ReactElement {
  const panelRef = useRef<HTMLDivElement>(null);
  const headingId = labelledBy ?? "modal-title";

  useDialogFocus(panelRef, onClose);

  const className =
    variant === "sheet" ? "modal__panel modal__panel--sheet" : "modal__panel";
  return (
    <div className="modal" role="presentation" onMouseDown={onClose}>
      <div
        ref={panelRef}
        className={className}
        role="dialog"
        aria-modal="true"
        aria-labelledby={headingId}
        tabIndex={-1}
        onMouseDown={(event) => event.stopPropagation()}
      >
        <header className="modal__header">
          <h2 id={headingId}>{title}</h2>
          <button type="button" className="btn btn--small btn--icon" aria-label="Close" onClick={onClose}>
            <X className="icon" aria-hidden="true" focusable="false" />
          </button>
        </header>
        <div className="modal__body">{children}</div>
      </div>
    </div>
  );
}
