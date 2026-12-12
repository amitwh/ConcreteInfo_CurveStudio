/**
 * The stale-chunk recovery rules: one reload per ten seconds, and the default action
 * suppressed so the console does not also report the import failure it just fixed.
 */

import { describe, expect, it, vi } from "vitest";
import { installPreloadRecovery } from "./preloadRecovery";

function fakeWindow(): {
  win: Window;
  fire: (event: Event) => void;
  reload: ReturnType<typeof vi.fn>;
  store: Map<string, string>;
} {
  const store = new Map<string, string>();
  const reload = vi.fn();
  let listener: ((event: Event) => void) | null = null;
  const win = {
    addEventListener: (type: string, handler: (event: Event) => void) => {
      if (type === "vite:preloadError") listener = handler;
    },
    sessionStorage: {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => {
        store.set(key, value);
      },
    },
    location: { reload },
  } as unknown as Window;
  return {
    win,
    fire: (event: Event) => listener?.(event),
    reload,
    store,
  };
}

function preloadError(): Event {
  const event = new Event("vite:preloadError", { cancelable: true });
  return event;
}

describe("installPreloadRecovery", () => {
  it("reloads once onto the new document and records when", () => {
    const { win, fire, reload, store } = fakeWindow();
    installPreloadRecovery(win, () => 1_000_000);
    const event = preloadError();
    fire(event);
    expect(reload).toHaveBeenCalledTimes(1);
    expect(event.defaultPrevented).toBe(true);
    expect(store.get("curvestudio.preloadReloadAt")).toBe("1000000");
  });

  it("does not reload again within ten seconds", () => {
    const { win, fire, reload } = fakeWindow();
    installPreloadRecovery(win, () => 1_000_000);
    fire(preloadError());
    fire(preloadError());
    fire(preloadError());
    expect(reload).toHaveBeenCalledTimes(1);
  });

  it("reloads again once the window has passed", () => {
    const { win, fire, reload } = fakeWindow();
    let clock = 1_000_000;
    installPreloadRecovery(win, () => clock);
    fire(preloadError());
    clock += 10_001;
    fire(preloadError());
    expect(reload).toHaveBeenCalledTimes(2);
  });
});
