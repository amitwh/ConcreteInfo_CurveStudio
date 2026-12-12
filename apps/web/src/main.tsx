// First, always: it puts the error reporter's hooks in before any other module is evaluated.
import "./lib/errorReporterBoot";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import { AuthProvider } from "./api/auth";
import { API_BASE, api } from "./api/client";
import { ErrorBoundary } from "./components/ErrorBoundary";
import { ErrorReportConsent } from "./components/ErrorReportConsent";
import { installErrorReporter, reportApiError } from "./lib/errorReporter";
import { installPreloadRecovery } from "./lib/preloadRecovery";
// Self-hosted variable fonts: the API serves a strict `default-src 'self'` CSP, so no
// CDN (Google Fonts etc.) may be used. Vite fingerprints and emits the woff2 files.
// Inter carries the home page's display voice as well as its body voice; JetBrains
// Mono carries the numeric and label voice.
import "@fontsource-variable/inter";
import "@fontsource-variable/jetbrains-mono";
import "./styles.css";
// The home page's own design system, after the app stylesheet so it wins on order.
import "./pages/home/home.css";

/**
 * Server state for the screens that read it through TanStack Query. One failed attempt is
 * retried once; the profile is not re-fetched whenever the window regains focus, and is
 * considered fresh for 30 s (a change made on a page writes its answer into the cache).
 */
const queryClient = new QueryClient({
  defaultOptions: {
    queries: { retry: 1, refetchOnWindowFocus: false, staleTime: 30_000 },
  },
});

const root = document.getElementById("root");
if (root === null) throw new Error("no #root element in index.html");

// Anonymous error reports. The hooks went in with the first import above, so this is the
// same installation again and adds nothing; it stands here with the line that follows it.
// Every 5xx the API client gets is passed to the reporter, which knows when the server holds
// the record already. What may leave is settled by ErrorReportConsent below.
installErrorReporter({ apiBase: API_BASE });
api.onServerError = reportApiError;

createRoot(root).render(
  <StrictMode>
    <QueryClientProvider client={queryClient}>
      <AuthProvider>
        <ErrorReportConsent />
        <BrowserRouter>
          <ErrorBoundary>
            <App />
          </ErrorBoundary>
        </BrowserRouter>
      </AuthProvider>
    </QueryClientProvider>
  </StrictMode>,
);

// A tab opened before a deployment holds the old index, whose lazy chunks the new
// build has replaced: the next `import()` fails with "Failed to fetch dynamically
// imported module". Reload onto the new document instead of showing that error. This
// does not need a service worker, so it is installed whatever the browser supports.
if (import.meta.env.PROD) installPreloadRecovery(window);

// The installable app: register the shell service worker in production builds only, so
// development is never served from a cache. The worker itself is network-first for
// navigations and never touches /api.
if (import.meta.env.PROD && "serviceWorker" in navigator) {
  // A new deployment replaces the worker behind the open page: reload once, so the tab
  // never mixes a new document with chunks (or a form) from the build before it.
  let reloaded = false;
  navigator.serviceWorker.addEventListener("controllerchange", () => {
    if (reloaded) return;
    reloaded = true;
    window.location.reload();
  });

  window.addEventListener("load", () => {
    void navigator.serviceWorker.register("/sw.js").catch(() => {
      // A blocked registration (private mode, an old browser) leaves the app fully usable.
    });
  });

  // The browser only looks for a new worker on navigation (and rarely on its own), so
  // a tab left open across deployments would never learn one exists. Check when the tab
  // is brought back, which is when someone is about to click something.
  const checkForUpdate = (): void => {
    void navigator.serviceWorker.getRegistration().then((registration) => {
      void registration?.update();
    });
  };
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") checkForUpdate();
  });
}
