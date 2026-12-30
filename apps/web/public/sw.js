/*
 * CurveStudio's service worker: the app shell works offline, the API never does.
 *
 * Navigations are network-first (a fresh deployment is picked up immediately); the
 * cached shell is the offline fallback, kept in step with the last document the browser
 * actually saw, together with the chunks that document referenced — an old shell whose
 * hashed chunks a deployment has deleted boots to a blank page offline. Hashed assets
 * are cache-first, since their URL changes when their content does. /api/ requests are
 * never cached or intercepted — a stale fit or dataset served from a cache would be
 * worse than an honest offline error from the app.
 */

const CACHE = "curvestudio-shell-v3";
const SHELL = ["/manifest.webmanifest", "/favicon-32.png", "/icon-192.png"];

/** The hashed scripts and stylesheets an index.html references. */
function assetUrls(html) {
  const urls = new Set();
  for (const match of html.matchAll(/(?:src|href)="(\/assets\/[^"]+)"/g)) {
    urls.add(match[1]);
  }
  return [...urls];
}

/** Cache the document at "/" plus the chunks it names, so the fallback can boot. */
async function rememberShell(cache, response) {
  await cache.put("/", response.clone());
  const urls = assetUrls(await response.text());
  await Promise.allSettled(urls.map((url) => cache.add(url)));
}

/** A worker installing over an active one is an update; a first install has none. */
let isUpdate = false;

self.addEventListener("install", (event) => {
  isUpdate = self.registration.active !== null;
  event.waitUntil(
    caches
      .open(CACHE)
      .then(async (cache) => {
        await Promise.allSettled(SHELL.map((url) => cache.add(url)));
        // Best effort: a first install offline still activates with what it has.
        try {
          const response = await fetch(new Request("/", { cache: "no-store" }));
          if (response.ok) await rememberShell(cache, response);
        } catch {
          // Offline at install: the next navigation fills the shell in.
        }
      })
      .then(() => self.skipWaiting()),
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE).map((key) => caches.delete(key))))
      // Only an update claims open pages: claiming on the first install would swap the
      // page's controller and make a tab reload while it is being used.
      .then(() => (isUpdate ? self.clients.claim() : undefined)),
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  if (request.method !== "GET") return;
  const url = new URL(request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith("/api/")) return; // the API is always live
  if (url.pathname === "/sw.js") return;

  if (request.mode === "navigate") {
    // Bypass the HTTP cache for the document: a deployment must be seen on the next
    // navigation, not whenever the browser decides the HTML is old enough. The shell
    // kept for the fallback is the last document the browser really loaded, so it
    // names chunks that were cached with it.
    event.respondWith(
      fetch(new Request(request, { cache: "no-store" }))
        .then((response) => {
          if (response.ok) {
            const copy = response.clone();
            void caches.open(CACHE).then((cache) => rememberShell(cache, copy));
          }
          return response;
        })
        .catch(() => caches.match("/")),
    );
    return;
  }

  const cacheable =
    url.pathname.startsWith("/assets/") ||
    /\.(?:png|svg|ico|webmanifest|woff2?|css|js)$/.test(url.pathname);
  if (!cacheable) return;

  event.respondWith(
    caches.match(request).then(
      (hit) =>
        hit ??
        fetch(request).then((response) => {
          if (response.ok) {
            const copy = response.clone();
            void caches.open(CACHE).then((cache) => cache.put(request, copy));
          }
          return response;
        }),
    ),
  );
});
