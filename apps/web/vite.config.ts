/// <reference types="vitest/config" />
import { readFileSync } from "node:fs";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";
import { fontPreloadPlugin } from "./src/lib/fontPreload.ts";

/** The app's own version (package.json), shown on /about and in exports. */
const pkg = JSON.parse(
  readFileSync(new URL("./package.json", import.meta.url), "utf8"),
) as { version: string };

// Dev server proxies /api to the local FastAPI backend; in production the API itself
// serves the built SPA from CURVESTUDIO_WEB_DIST, so every request is same-origin.
export default defineConfig({
  plugins: [react(), fontPreloadPlugin()],
  // React, the router and TanStack Query change far less often than the app code around
  // them. Splitting them into their own chunk keeps their hash (and the browser's copy)
  // across deployments, so a visit after an update re-downloads the app code alone.
  build: {
    rollupOptions: {
      output: {
        advancedChunks: {
          groups: [
            {
              name: "vendor",
              // Only the libraries every page loads. TanStack Query is used by the admin
              // console alone, so it stays in that lazy chunk instead of this one.
              test: /node_modules[\\/](react|react-dom|scheduler|react-router|react-router-dom)[\\/]/,
            },
          ],
        },
      },
    },
  },
  define: {
    __APP_VERSION__: JSON.stringify(pkg.version),
    // The module-built Plotly (lib/plotly-bundle.ts) pulls CJS source modules that read
    // Node's `global` (has-hover does, unguarded); the library's own dist bundles map it
    // to the browser global at webpack time, this build does it at define time.
    global: "globalThis",
  },
  server: {
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8000",
        changeOrigin: false,
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: ["src/test/setup.ts"],
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
