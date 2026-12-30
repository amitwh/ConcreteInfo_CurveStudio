import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { MeOut } from "./client";
import { api } from "./client";
import { AuthProvider, useAuth } from "./auth";

const TOKENS = {
  access_token: "access",
  refresh_token: "refresh",
  expires_in: 900,
  token_type: "bearer" as const,
};

const ME: MeOut = {
  id: "u1",
  email: "analyst@example.test",
  name: "Analyst",
  created_at: "2026-11-01T10:00:00+05:30",
  email_verified: true,
  role: "member",
  preferences: { error_reports: false, report_byline: false },
  last_login_at: null,
  plan: {
    name: "Free",
    max_datasets: 10,
    max_dataset_bytes: 100_000_000,
    max_fits: 1_00_000,
    max_autofits_per_day: 20,
  },
  usage: { datasets: 0, dataset_bytes: 0, fits: 0, autofits_today: 0 },
};

/** Calls `login` from the auth context and exposes the resulting status. */
function Probe(): React.ReactElement {
  const { status, login } = useAuth();
  return (
    <>
      <output data-testid="status">{status}</output>
      <button
        type="button"
        onClick={() => {
          void login("analyst@example.test", "longenoughpass").catch(() => {});
        }}
      >
        sign in
      </button>
    </>
  );
}

/** A login endpoint that stores the pair, as the real API client does. */
function loginStoresTokens(): void {
  vi.spyOn(api, "login").mockImplementation(async () => {
    api.setTokens(TOKENS.access_token, TOKENS.refresh_token, TOKENS.expires_in);
    return TOKENS;
  });
}

afterEach(() => {
  api.resetForTests();
  localStorage.clear();
});

describe("AuthProvider.login", () => {
  it("clears the stored tokens when /me fails, so the session is truly anonymous", async () => {
    loginStoresTokens();
    vi.spyOn(api, "me").mockRejectedValue(new Error("profile unavailable"));
    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );
    const user = userEvent.setup();
    expect(screen.getByTestId("status").textContent).toBe("anon");

    await user.click(screen.getByRole("button", { name: "sign in" }));

    await waitFor(() => expect(api.login).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(api.me).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId("status").textContent).toBe("anon");
    expect(api.hasRefreshToken).toBe(false);
    expect(localStorage.getItem("curvestudio.refresh")).toBeNull();
  });

  it("becomes authenticated when /me answers", async () => {
    loginStoresTokens();
    vi.spyOn(api, "me").mockResolvedValue(ME);
    render(
      <AuthProvider>
        <Probe />
      </AuthProvider>,
    );
    const user = userEvent.setup();

    await user.click(screen.getByRole("button", { name: "sign in" }));

    await waitFor(() => expect(screen.getByTestId("status").textContent).toBe("authed"));
    expect(api.hasRefreshToken).toBe(true);
  });
});
