/**
 * Recovery from a deployment that replaced the chunks an open tab still points at.
 *
 * The tab holds the old index.html, whose lazy imports name files the new build has
 * deleted — Vite reports the failed `import()` as a `vite:preloadError`. The honest
 * response is to load the new document, not to show "Failed to fetch dynamically
 * imported module". The reload is capped at one per ten seconds so a chunk that is
 * genuinely broken cannot turn into a reload loop.
 */

const KEY = "curvestudio.preloadReloadAt";
const WINDOW_MS = 10_000;

/** Install the handler; returns the listener so tests can drive it directly. */
export function installPreloadRecovery(
  win: Window,
  now: () => number = Date.now,
): (event: Event) => void {
  const onPreloadError = (event: Event): void => {
    event.preventDefault();
    const last = Number(win.sessionStorage.getItem(KEY) ?? "0");
    const at = now();
    if (at - last < WINDOW_MS) return;
    win.sessionStorage.setItem(KEY, String(at));
    win.location.reload();
  };
  win.addEventListener("vite:preloadError", onPreloadError);
  return onPreloadError;
}
