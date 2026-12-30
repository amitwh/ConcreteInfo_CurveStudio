/**
 * Routes and the application shell.
 *
 * Signed in, everything lives under one splat route that mounts the signed-in shell
 * (AuthenticatedApp, its own lazy chunk) so the workspace stays mounted while Help, About
 * or the profile is open — those three open as overlays over the workspace, and their
 * URLs still work for deep links and the back button. The admin console (/admin) is the
 * one exception: a page of its own ahead of the splat, loaded on demand. Signed out,
 * Help and About stay ordinary pages behind the public header (the profile needs a
 * session, so a visitor who opens its URL lands on the home page).
 *
 * Every page but the public home is lazy: the home page is all an anonymous visitor
 * downloads, so it carries none of the workspace's code — neither the workspace page
 * itself nor the signed-in shell that frames it. Each boundary shows the app's own
 * loading state (LazyBoundary), so a page whose chunk is still downloading reads as
 * loading — never as a blank flash.
 */

import { lazy, useEffect, type ReactElement } from "react";
import { Navigate, Route, Routes, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "./api/auth";
import { PublicHeader } from "./components/PublicHeader";
import { LazyBoundary, Loading } from "./components/States";
import { ThemeProvider } from "./components/ThemeToggle";
import { useChartPrefetch } from "./lib/chartPrefetch";
import { HomePage } from "./pages/HomePage";

/**
 * The admin console is loaded only when an administrator opens it: none of its code, the
 * table library included, belongs in the bundle every visitor downloads.
 */
const AdminConsole = lazy(() => import("./admin/AdminConsole"));

/** The signed-in shell: the workspace tab bar, the workspace page and its overlays. */
const AuthenticatedApp = lazy(() =>
  import("./authenticated/AuthenticatedApp").then((m) => ({ default: m.AuthenticatedApp })),
);

/**
 * The rest of the on-demand pages. Each is one chunk fetched at first use; the pages
 * export named components, so each loader picks its name out of the module.
 */
const HelpPage = lazy(() => import("./pages/HelpPage").then((m) => ({ default: m.HelpPage })));
const AboutPage = lazy(() => import("./pages/AboutPage").then((m) => ({ default: m.AboutPage })));
const RegisterPage = lazy(() => import("./pages/RegisterPage").then((m) => ({ default: m.RegisterPage })));
const VerifyEmailPage = lazy(() =>
  import("./pages/VerifyEmailPage").then((m) => ({ default: m.VerifyEmailPage })),
);
const ForgotPasswordPage = lazy(() =>
  import("./pages/ForgotPasswordPage").then((m) => ({ default: m.ForgotPasswordPage })),
);
const ResetPasswordPage = lazy(() =>
  import("./pages/ResetPasswordPage").then((m) => ({ default: m.ResetPasswordPage })),
);
const OAuthCallbackPage = lazy(() =>
  import("./pages/OAuthCallbackPage").then((m) => ({ default: m.OAuthCallbackPage })),
);

/**
 * `/login` is no longer a page of its own. The home card is the only sign-in surface, so
 * an old link (or the API's OAuth error redirect) keeps its query string and lands on
 * that card.
 */
function LoginRedirect(): ReactElement {
  const { search } = useLocation();
  return <Navigate replace to={`/${search}#login-card`} />;
}

/** Where a sign-in that interrupted a protected deep link returns to. */
const NEXT_KEY = "curvestudio.returnTo";
/** Signed-in deep links an anonymous visitor may be sent back to after signing in. */
const PROTECTED_PREFIXES = ["/profile", "/subscribe", "/feedback", "/admin"] as const;

/**
 * A same-origin relative path only: `//host` and absolute URLs are refused, as are
 * backslashes and control characters that a parser might reinterpret as a host.
 */
export function safeNextPath(raw: string | null): string | null {
  if (raw === null || raw === "" || !raw.startsWith("/") || raw.startsWith("//")) return null;
  const hasControl = Array.from(raw).some((char) => {
    const code = char.codePointAt(0) ?? 0;
    return code < 0x20 || code === 0x7f;
  });
  if (raw.includes("\\") || hasControl) return null;
  try {
    const url = new URL(raw, window.location.origin);
    if (url.origin !== window.location.origin) return null;
    return `${url.pathname}${url.search}${url.hash}`;
  } catch {
    return null;
  }
}

function isProtectedPath(pathname: string): boolean {
  return PROTECTED_PREFIXES.some(
    (prefix) => pathname === prefix || pathname.startsWith(`${prefix}/`),
  );
}

/**
 * An anonymous visitor asked for a signed-in page: land on the sign-in card, with a
 * `next` parameter and a session copy of the safe return target. Home's sign-in form
 * drops the query when it lands in the workspace, so the session copy is what App
 * consumes once the session is authenticated.
 */
function AnonymousRedirect(): ReactElement {
  const location = useLocation();
  const target = isProtectedPath(location.pathname)
    ? safeNextPath(`${location.pathname}${location.search}`)
    : null;
  if (target !== null) sessionStorage.setItem(NEXT_KEY, target);
  if (target === null) return <Navigate to="/" replace />;
  return <Navigate to={`/?next=${encodeURIComponent(target)}#login-card`} replace />;
}


export default function App(): ReactElement {
  const { status } = useAuth();
  const location = useLocation();
  const navigate = useNavigate();
  // Once a session is authed, the chart bundle starts downloading at the browser's next
  // idle moment, so the first chart after sign-in waits on its render, not its download.
  useChartPrefetch(status);
  // A sign-in that started from a protected deep link returns there once the session is
  // known: accept `?next=` (OAuth / direct links) or the copy AnonymousRedirect saved.
  useEffect(() => {
    if (status !== "authed") return;
    const queryNext = new URLSearchParams(location.search).get("next");
    const fromQuery = safeNextPath(queryNext);
    const stored = safeNextPath(sessionStorage.getItem(NEXT_KEY));
    const target = fromQuery ?? stored;
    if (target === null) return;
    if (location.pathname !== "/") {
      if (stored !== null && target === stored) sessionStorage.removeItem(NEXT_KEY);
      return;
    }
    sessionStorage.removeItem(NEXT_KEY);
    if (target !== "/") navigate(target, { replace: true });
  }, [status, location.pathname, location.search, navigate]);
  return (
    <ThemeProvider>
      <div className="app-shell">
        {status === "loading" ? (
          <Loading label="Restoring session…" />
        ) : status === "authed" ? (
          <Routes>
            {/* A page of its own before the splat: nothing of the workspace mounts under /admin. */}
            <Route
              path="/admin/*"
              element={
                <LazyBoundary label="Opening the admin console…">
                  <AdminConsole />
                </LazyBoundary>
              }
            />
            {/* One splat route: the signed-in shell keeps the workspace mounted across overlays. */}
            <Route
              path="*"
              element={
                <LazyBoundary label="Opening your workspace…">
                  <AuthenticatedApp />
                </LazyBoundary>
              }
            />
          </Routes>
        ) : (
          <div className="public-shell">
            <PublicHeader />
            <Routes>
              <Route path="/" element={<HomePage />} />
              <Route path="/login" element={<LoginRedirect />} />
              <Route
                path="/register"
                element={
                  <LazyBoundary label="Opening account sign-up…">
                    <RegisterPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/verify-email"
                element={
                  <LazyBoundary label="Opening e-mail verification…">
                    <VerifyEmailPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/forgot-password"
                element={
                  <LazyBoundary label="Opening password recovery…">
                    <ForgotPasswordPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/reset-password"
                element={
                  <LazyBoundary label="Opening password reset…">
                    <ResetPasswordPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/oauth/callback"
                element={
                  <LazyBoundary label="Completing sign-in…">
                    <OAuthCallbackPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/help"
                element={
                  <LazyBoundary label="Opening help…">
                    <HelpPage />
                  </LazyBoundary>
                }
              />
              <Route
                path="/about"
                element={
                  <LazyBoundary label="Opening about…">
                    <AboutPage />
                  </LazyBoundary>
                }
              />
              <Route path="*" element={<AnonymousRedirect />} />
            </Routes>
          </div>
        )}
      </div>
    </ThemeProvider>
  );
}
