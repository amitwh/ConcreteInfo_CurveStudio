import { cleanup, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it } from "vitest";
import { PublicHeader } from "./PublicHeader";
import { ThemeProvider } from "./ThemeToggle";

afterEach(() => {
  cleanup();
  delete document.documentElement.dataset.theme;
});

function renderHeader(): void {
  render(
    <ThemeProvider>
      <MemoryRouter>
        <PublicHeader />
      </MemoryRouter>
    </ThemeProvider>,
  );
}

describe("PublicHeader", () => {
  it("names its icon-only links and controls", () => {
    renderHeader();
    const main = screen.getByRole("navigation", { name: "Main" });
    expect(within(main).getAllByRole("link").map((link) => link.textContent)).toEqual([
      "Features",
      "Models",
      "Statistics",
      "Use cases",
      "FAQ",
    ]);
    expect(
      screen.getByRole("link", { name: "CurveStudio on GitHub" }).getAttribute("href"),
    ).toContain("github.com");
    expect(screen.getByRole("button", { name: /switch to dark theme/i })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Open menu" })).toBeTruthy();
  });

  it("opens and closes the mobile menu", async () => {
    const user = userEvent.setup();
    renderHeader();
    const toggle = screen.getByRole("button", { name: "Open menu" });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("navigation", { name: "Main menu" })).toBeNull();

    await user.click(toggle);
    const menu = screen.getByRole("navigation", { name: "Main menu" });
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(within(menu).getAllByRole("link").map((link) => link.textContent)).toEqual([
      "Features",
      "Models",
      "Statistics",
      "Use cases",
      "FAQ",
    ]);

    await user.click(screen.getByRole("button", { name: "Close menu" }));
    expect(screen.queryByRole("navigation", { name: "Main menu" })).toBeNull();
  });

  it("closes the mobile menu on Escape and returns focus to its trigger", async () => {
    const user = userEvent.setup();
    renderHeader();
    const toggle = screen.getByRole("button", { name: "Open menu" });
    await user.click(toggle);
    await user.keyboard("{Escape}");
    expect(screen.queryByRole("navigation", { name: "Main menu" })).toBeNull();
    expect(document.activeElement).toBe(toggle);
  });

  it("toggles the theme from the public header", async () => {
    const user = userEvent.setup();
    renderHeader();
    const button = screen.getByRole("button", { name: /switch to dark theme/i });
    await user.click(button);
    expect(document.documentElement.dataset.theme).toBe("dark");
    expect(screen.getByRole("button", { name: /switch to light theme/i })).toBeTruthy();
  });
});
