import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { API_BASE, api, ApiError } from "../api/client";
import otherProjects from "../content/other-projects.json";
import {
  ISSUES_URL,
  LATEST_RELEASE,
  LICENCE_URL,
  RELEASES_URL,
  REPO_URL,
  releaseAssetUrl,
} from "../content/homepage";
import { HomePage } from "./HomePage";

const { loginMock } = vi.hoisted(() => ({ loginMock: vi.fn() }));
const { submitFeedbackMock } = vi.hoisted(() => ({ submitFeedbackMock: vi.fn() }));

/** Read once so source-level assertions (retired copy really gone) run against the file. */
const HOME_PAGE_SOURCE = readFileSync(
  resolve(dirname(fileURLToPath(import.meta.url)), "./HomePage.tsx"),
  "utf-8",
);

vi.mock("../api/auth", () => ({
  useAuth: () => ({
    status: "anon",
    user: null,
    login: loginMock,
    register: vi.fn(),
    logout: vi.fn(),
    adoptSession: vi.fn(),
  }),
}));

vi.mock("../api/client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api/client")>();
  return {
    ...actual,
    api: {
      ...actual.api,
      oauthProviders: vi.fn(() => Promise.resolve([])),
      resendVerification: vi.fn(),
      login: loginMock,
      submitFeedback: submitFeedbackMock,
    },
  };
});

function renderHome(path = "/start") {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/start" element={<HomePage />} />
        <Route path="/" element={<main>workspace</main>} />
      </Routes>
    </MemoryRouter>,
  );
}

beforeEach(() => {
  loginMock.mockReset();
  loginMock.mockResolvedValue(undefined);
  vi.mocked(api.oauthProviders).mockResolvedValue([]);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("HomePage", () => {
  it("renders the headline, the sign-in card and the section headings", async () => {
    renderHome();

    expect(screen.getByRole("heading", { level: 1 }).textContent).toMatch(
      /best fit, proven/i,
    );
    expect(screen.getByLabelText("Email")).toBeTruthy();
    expect(screen.getByLabelText("Password")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Sign in" })).toBeTruthy();

    expect(screen.getByRole("heading", { name: /fit the data/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /four steps/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /library that covers/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /explain to a reviewer/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /ranking is the result/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /measured data, in every discipline/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /one engine/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /other tools we build and maintain/i })).toBeTruthy();
    expect(screen.getByRole("heading", { name: /questions we get asked/i })).toBeTruthy();

    // Settle the provider discovery so its state update happens inside act().
    await waitFor(() => expect(api.oauthProviders).toHaveBeenCalled());
  });

  it("opens with the research hero copy", () => {
    renderHome();
    const hero = document.querySelector(".hp-hero");
    expect(hero).not.toBeNull();
    expect(hero?.querySelector(".hp-eyebrow")?.textContent).toBe(
      "CURVE FITTING AND STATISTICS · VALIDATED ON NIST STRD DATASETS",
    );
    expect(hero?.querySelector(".hp-lede")?.textContent?.startsWith(
      "CurveStudio fits every applicable model to your data, ranks them on the evidence, and g",
    )).toBe(true);
  });

  it("keeps the trust strip pills and stats", () => {
    renderHome();
    const strip = document.querySelector(".hp-trust");
    expect(strip).not.toBeNull();
    const scoped = within(strip as HTMLElement);
    for (const pill of [
      "NIST StRD reference sets",
      "~200 models",
      "AICc / BIC ranking",
      "Confidence & prediction bands",
      "AGPL-3.0",
      "Offline desktop app",
    ]) {
      expect(scoped.getByText(pill)).toBeTruthy();
    }
    expect(scoped.getByText("174")).toBeTruthy();
    expect(scoped.getByText("~200")).toBeTruthy();
    expect(scoped.getByText("6")).toBeTruthy(); // CSV, JSON, XLSX, PDF, PNG, SVG
    expect(scoped.getByText("export formats")).toBeTruthy();
  });

  it("renders the who-it-is-for section with exactly five persona cards", () => {
    renderHome();
    const section = document.getElementById("who");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(
      scoped.getByRole("heading", {
        level: 2,
        name: "For the analysis behind a paper, a thesis or a lab report.",
      }),
    ).toBeTruthy();
    expect(scoped.getByText("WHO IT IS FOR")).toBeTruthy();
    expect(section?.querySelectorAll("article")).toHaveLength(5);

    const personas: Array<[string, string]> = [
      [
        "Research scientists",
        "Test competing models on equal terms and report the one the data supports.",
      ],
      [
        "Laboratory analysts",
        "Calibration curves, peak fits and method comparisons, with the uncertainty attached.",
      ],
      [
        "Postgraduate students",
        "Learn what R², AICc and a confidence band actually say about your data.",
      ],
      [
        "Engineers in research and test",
        "Fit sensor, materials and reliability data on your own machine.",
      ],
      ["Lecturers", "Show a class why a high R² is not the end of the argument."],
    ];
    for (const [name, body] of personas) {
      expect(scoped.getByRole("heading", { name })).toBeTruthy();
      expect(scoped.getByText(body)).toBeTruthy();
    }
  });

  it("renders the eight research requirements as two-column rows", () => {
    renderHome();
    const section = document.getElementById("requirements");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(
      scoped.getByRole("heading", {
        level: 2,
        name: "What an analysis has to survive, and how CurveStudio answers.",
      }),
    ).toBeTruthy();
    expect(scoped.getByText("RESEARCH REQUIREMENTS")).toBeTruthy();

    for (const requirement of [
      "Choose a model on evidence",
      "Report uncertainty honestly",
      "Show that the fit hides nothing",
      "Trust the arithmetic",
      "Use your own equation",
      "Account for measurement error",
      "Reproduce it next year",
      "Publish and archive",
    ]) {
      expect(scoped.getByText(requirement)).toBeTruthy();
    }
    // Spot-check the answers beside three of the rows.
    expect(scoped.getByText(/AICc, BIC, adjusted R² and cross-validated error/)).toBeTruthy();
    expect(scoped.getByText(/Monte-Carlo uncertainty propagation/)).toBeTruthy();
    expect(scoped.getByText("Weighted least squares.")).toBeTruthy();
    expect(scoped.getByText(/NIST StRD certified datasets/)).toBeTruthy();
  });

  it("renders the More from ConcreteInfo section from the shared project list", () => {
    renderHome();
    const section = document.getElementById("projects");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(
      scoped.getByRole("heading", { level: 2, name: "Other tools we build and maintain." }),
    ).toBeTruthy();
    expect(scoped.getByText("MORE FROM CONCRETEINFO")).toBeTruthy();

    // Open source first, commercial second.
    const groupNames = scoped
      .getAllByRole("heading", { level: 3 })
      .map((heading) => heading.textContent);
    expect(groupNames.indexOf("Open source")).toBeGreaterThanOrEqual(0);
    expect(groupNames.indexOf("Commercial software")).toBeGreaterThan(
      groupNames.indexOf("Open source"),
    );

    for (const entry of otherProjects.entries) {
      expect(scoped.getByText(entry.summary)).toBeTruthy();
      const link = scoped.getByRole("link", { name: entry.name });
      expect(link.getAttribute("href")).toBe(entry.url);
      expect(link.getAttribute("target")).toBe("_blank");
    }
    expect(
      scoped.getByRole("link", { name: "PC Power Calculator" }).getAttribute("href"),
    ).toBe("https://pcpower.concreteinfo.net/");
    expect(
      scoped.getByRole("link", { name: "ConcreteInfo Mix Design Platform" }).getAttribute("href"),
    ).toBe("https://cmdapp.concreteinfo.cloud");
  });

  it("replaces the concrete use cases with the seven research ones", () => {
    renderHome();
    const section = document.getElementById("use-cases");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(
      scoped.getByRole("heading", { level: 2, name: "Built for measured data, in every discipline." }),
    ).toBeTruthy();
    expect(section?.querySelectorAll("article")).toHaveLength(7);
    for (const title of [
      "Reaction kinetics",
      "Enzyme kinetics",
      "Growth curves",
      "Calibration and drift",
      "Spectra and chromatograms",
      "Dose–response",
      "Teaching-lab physics",
    ]) {
      expect(scoped.getByRole("heading", { name: title })).toBeTruthy();
    }

    // The retired concrete framing is gone from the page source entirely.
    expect(HOME_PAGE_SOURCE).not.toContain("Cube strength");
    expect(HOME_PAGE_SOURCE).not.toContain("water-binder");
    expect(HOME_PAGE_SOURCE).not.toContain("Built for the curves engineers actually measure");
  });

  it("answers how to report a fit in a paper with the real exports", () => {
    renderHome();
    const faq = document.getElementById("faq");
    expect(faq).not.toBeNull();
    const scoped = within(faq as HTMLElement);

    expect(scoped.getByText("How do I report a fit in a paper?")).toBeTruthy();
    expect(scoped.getByText(/CSV, JSON, XLSX and PDF/)).toBeTruthy();
    expect(scoped.getByText(/desktop project file records the full analysis/)).toBeTruthy();
  });

  it("submits the login form and navigates to the workspace", async () => {
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "a@b.co");
    await user.type(screen.getByLabelText("Password"), "longenoughpass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect(loginMock).toHaveBeenCalledWith("a@b.co", "longenoughpass");
    await waitFor(() => expect(screen.getByText("workspace")).not.toBeNull());
  });

  it("shows the server error inline when sign-in fails", async () => {
    loginMock.mockRejectedValue(
      new ApiError(401, "UNAUTHORIZED", "invalid email or password", {}),
    );
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "a@b.co");
    await user.type(screen.getByLabelText("Password"), "longenoughpass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect((await screen.findByRole("alert")).textContent).toMatch(/invalid email or password/i);
  });

  it("rejects a malformed email without calling the API", async () => {
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "not-an-email");
    await user.type(screen.getByLabelText("Password"), "longenoughpass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect((await screen.findByRole("alert")).textContent).toMatch(/email/i);
    expect(loginMock).not.toHaveBeenCalled();
  });

  it("rejects a password shorter than 10 characters", async () => {
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "a@b.co");
    await user.type(screen.getByLabelText("Password"), "short");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect((await screen.findByRole("alert")).textContent).toMatch(/10/);
    expect(loginMock).not.toHaveBeenCalled();
  });

  it("shows the verify-your-email note and a resend button on 403 EMAIL_NOT_VERIFIED", async () => {
    loginMock.mockRejectedValue(
      new ApiError(403, "FORBIDDEN", "verify your email before signing in", {
        code: "EMAIL_NOT_VERIFIED",
      }),
    );
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "a@b.co");
    await user.type(screen.getByLabelText("Password"), "longenoughpass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect((await screen.findByRole("alert")).textContent).toMatch(/verify your email/i);
    expect(screen.getByRole("button", { name: "Resend verification email" })).toBeTruthy();
  });

  it("resends the verification email to the address already typed", async () => {
    loginMock.mockRejectedValue(
      new ApiError(403, "FORBIDDEN", "verify your email before signing in", {
        code: "EMAIL_NOT_VERIFIED",
      }),
    );
    const resend = vi.mocked(api.resendVerification).mockResolvedValue({ message: "sent" });
    const user = userEvent.setup();
    renderHome();

    await user.type(screen.getByLabelText("Email"), "a@b.co");
    await user.type(screen.getByLabelText("Password"), "longenoughpass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));
    await user.click(await screen.findByRole("button", { name: "Resend verification email" }));

    expect(resend).toHaveBeenCalledWith("a@b.co");
    expect(
      await screen.findByText(/if an unverified account exists, a new verification email/i),
    ).toBeTruthy();
  });

  it("shows the OAuth error when redirected back with ?oauth_error=provider", () => {
    renderHome("/start?oauth_error=provider");
    expect(screen.getByRole("alert").textContent).toMatch(/provider could not complete sign-in/i);
  });

  it("shows the session-expired message for ?oauth_error=state", () => {
    renderHome("/start?oauth_error=state");
    expect(screen.getByRole("alert").textContent).toMatch(/session expired or was opened/i);
  });

  it("shows the e-mail-in-use message for ?oauth_error=email_in_use", () => {
    renderHome("/start?oauth_error=email_in_use");
    expect(screen.getByRole("alert").textContent).toMatch(
      /an account with this e-mail already exists/i,
    );
  });

  it("shows the unverified-e-mail message for ?oauth_error=email_unverified", () => {
    renderHome("/start?oauth_error=email_unverified");
    expect(screen.getByRole("alert").textContent).toMatch(
      /microsoft could not confirm this e-mail address/i,
    );
  });

  it("falls back to a generic message for an unknown oauth_error", () => {
    renderHome("/start?oauth_error=something-new");
    expect(screen.getByRole("alert").textContent).toMatch(
      /social sign-in could not be completed/i,
    );
  });

  it("clears oauth_error and a spent code from the address bar after showing it", () => {
    const replaceState = vi.spyOn(window.history, "replaceState");
    renderHome("/start?oauth_error=provider&code=abc123");
    expect(replaceState).toHaveBeenCalled();
    const cleaned = String(replaceState.mock.calls.at(-1)?.[2] ?? "");
    expect(cleaned).not.toContain("oauth_error");
    expect(cleaned).not.toContain("code=");
    // The message was already rendered from the redirect before the URL was cleaned.
    expect(screen.getByRole("alert").textContent).toMatch(/provider could not complete sign-in/i);
  });

  it("hides the social buttons when no providers are configured", async () => {
    renderHome();
    await waitFor(() => expect(api.oauthProviders).toHaveBeenCalled());
    expect(screen.queryByRole("button", { name: /continue with google/i })).toBeNull();
  });

  it("shows the social button when a provider is configured", async () => {
    vi.mocked(api.oauthProviders).mockResolvedValue(["google"]);
    renderHome();
    expect(await screen.findByRole("button", { name: /continue with google/i })).toBeTruthy();
  });

  it("orders the sign-in card: fields, Sign in, divider, social buttons, then the links", async () => {
    vi.mocked(api.oauthProviders).mockResolvedValue(["google"]);
    renderHome();
    const card = document.getElementById("login-card");
    expect(card).not.toBeNull();
    const scoped = within(card as HTMLElement);
    const social = await scoped.findByRole("button", { name: /continue with google/i });

    const email = scoped.getByLabelText("Email");
    const password = scoped.getByLabelText("Password");
    const signIn = scoped.getByRole("button", { name: "Sign in" });
    const divider = scoped.getByText("or");
    const createAccount = scoped.getByRole("link", { name: "Create an account" });
    const forgotPassword = scoped.getByRole("link", { name: "Forgot password?" });

    const follows = (earlier: HTMLElement, later: HTMLElement): void => {
      expect(
        earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING,
      ).toBeTruthy();
    };
    follows(email, password);
    follows(password, signIn);
    follows(signIn, divider);
    follows(divider, social);
    follows(social, createAccount);
    follows(createAccount, forgotPassword);
  });

  it("starts the same OAuth flow from the card as the register page does", async () => {
    vi.mocked(api.oauthProviders).mockResolvedValue(["google"]);
    // jsdom will not let `location.assign` be replaced, so stand in a whole `location`
    // to capture where the button would send the visitor.
    const assign = vi.fn();
    vi.stubGlobal("location", { assign });
    renderHome();
    const user = userEvent.setup();
    await user.click(await screen.findByRole("button", { name: /continue with google/i }));
    expect(assign).toHaveBeenCalledWith(`${API_BASE}/auth/oauth/google/start`);
  });

  it("shows the ConcreteInfo product and open-source project links in the footer", () => {
    renderHome();
    const footer = screen.getByRole("contentinfo");

    const logo = within(footer).getByAltText("ConcreteInfo");
    expect(logo.getAttribute("src")).toBe("/concreteinfo-logo.png");
    expect(logo.getAttribute("width")).toBe("100");
    expect(logo.getAttribute("height")).toBe("28");
    const logoLink = logo.closest("a");
    expect(logoLink?.getAttribute("href")).toBe("https://www.concreteinfo.in");
    expect(logoLink?.getAttribute("target")).toBe("_blank");
    expect(logoLink?.getAttribute("rel")).toBe("noopener noreferrer");
    expect(within(footer).getByText("A ConcreteInfo product.")).toBeTruthy();

    expect(within(footer).getByRole("heading", { name: "Open source" })).toBeTruthy();
    const projects: Array<[RegExp, string]> = [
      [/CurveStudio source/i, "https://github.com/amitwh/ConcreteInfo_CurveStudio"],
      [/PC Power Calculator/i, "https://pcpower.concreteinfo.net/"],
      [/Markdown Converter/i, "https://github.com/amitwh/markdown-converter"],
      [/GitHub Desktop for Linux/i, "https://github.com/amitwh/GitHubDesktopLinux"],
    ];
    for (const [name, href] of projects) {
      const link = within(footer).getByRole("link", { name });
      expect(link.getAttribute("href")).toBe(href);
      expect(link.getAttribute("target")).toBe("_blank");
      expect(link.getAttribute("rel")).toBe("noopener noreferrer");
    }
  });

  it("links Contact and Privacy in the footer and mirrors the shared open-source list", () => {
    renderHome();
    const footer = screen.getByRole("contentinfo");

    const contact = within(footer).getByRole("link", { name: "Contact" });
    expect(contact.getAttribute("href")).toBe("mailto:amit@concreteinfo.in");
    expect(within(footer).getByRole("link", { name: "Privacy" }).getAttribute("href")).toBe(
      "/about#privacy",
    );
    expect(
      within(footer).getByRole("link", { name: /licence \(AGPL-3\.0\)/i }).getAttribute("href"),
    ).toBe("https://www.gnu.org/licenses/agpl-3.0.html");
    // The Open source column mirrors the shared list, plus CurveStudio's own source.
    for (const entry of otherProjects.entries.filter((e) => e.kind === "open-source")) {
      expect(
        within(footer).getByRole("link", { name: entry.name }).getAttribute("href"),
      ).toBe(entry.url);
    }
    expect(
      within(footer).getByRole("link", { name: /CurveStudio source/i }).getAttribute("href"),
    ).toBe("https://github.com/amitwh/ConcreteInfo_CurveStudio");
  });

  it("opens a feedback form from the footer and posts it anonymously", async () => {
    const user = userEvent.setup();
    submitFeedbackMock.mockResolvedValue({ received: true });
    renderHome();
    const footer = screen.getByRole("contentinfo");

    await user.click(within(footer).getByRole("button", { name: "Give feedback" }));
    const dialog = screen.getByRole("dialog");
    await user.click(within(dialog).getByRole("radio", { name: "A feature is missing" }));
    await user.type(within(dialog).getByLabelText("Message"), "The CLI needs a plot command.");
    await user.click(within(dialog).getByRole("button", { name: "Send" }));

    expect(submitFeedbackMock).toHaveBeenCalledWith({
      category: "missing",
      message: "The CLI needs a plot command.",
      email: undefined,
      name: undefined,
      page: "web",
    });
    expect(await within(dialog).findByText(/thank you — the feedback reached us/i)).toBeTruthy();
  });

  it("links the repository, its releases and its issue tracker from the GitHub band", () => {
    renderHome();
    const band = document.getElementById("github");
    expect(band).not.toBeNull();
    const scoped = within(band as HTMLElement);

    expect(scoped.getByRole("link", { name: "Browse the source" }).getAttribute("href")).toBe(
      REPO_URL,
    );
    expect(scoped.getByRole("link", { name: "Report an issue" }).getAttribute("href")).toBe(
      ISSUES_URL,
    );
    expect(
      scoped.getByRole("link", { name: "View the source on GitHub" }).getAttribute("href"),
    ).toBe(REPO_URL);
    expect(
      scoped.getByRole("link", { name: "Get the latest release" }).getAttribute("href"),
    ).toBe(RELEASES_URL);
    expect(
      scoped.getByRole("link", { name: "Read the AGPL-3.0 licence" }).getAttribute("href"),
    ).toBe(LICENCE_URL);
    expect(
      scoped.getByRole("link", { name: "Open the release page" }).getAttribute("href"),
    ).toBe(LATEST_RELEASE.url);

    // The repository card's quick facts: the languages, the licence and the clone command.
    expect(scoped.getByText("Python and TypeScript")).toBeTruthy();
    expect(scoped.getByText("Open, on GitHub")).toBeTruthy();
    expect(scoped.getByText(`git clone ${REPO_URL}.git`)).toBeTruthy();

    for (const name of [
      "Browse the source",
      "Report an issue",
      "View the source on GitHub",
      "Get the latest release",
    ]) {
      const link = scoped.getByRole("link", { name });
      expect(link.getAttribute("target")).toBe("_blank");
      expect(link.getAttribute("rel")).toBe("noopener noreferrer");
    }
  });

  it("lists every asset of the advertised release and links its download", () => {
    renderHome();
    const band = document.getElementById("github") as HTMLElement;
    const scoped = within(band);

    expect(scoped.getByText(LATEST_RELEASE.tag)).toBeTruthy();
    expect(scoped.getByText(`Published ${LATEST_RELEASE.releasedOn}`)).toBeTruthy();

    for (const asset of LATEST_RELEASE.assets) {
      expect(scoped.getByText(asset.file)).toBeTruthy();
      const download = scoped.getByRole("link", { name: `Download ${asset.file}` });
      expect(download.getAttribute("href")).toBe(releaseAssetUrl(asset.file));
    }
  });

  it("advertises the release the web app is versioned as, with matching file names", () => {
    const pkg = JSON.parse(
      readFileSync(
        resolve(dirname(fileURLToPath(import.meta.url)), "../../package.json"),
        "utf-8",
      ),
    ) as { version: string };

    expect(LATEST_RELEASE.tag).toBe(`v${pkg.version}`);
    for (const asset of LATEST_RELEASE.assets) {
      // The checksum files are named per platform, not per version; every build carries it.
      if (asset.kind === "checksums") continue;
      expect(asset.file).toContain(pkg.version);
    }
  });

  it("renders the six reproducible-fit chips and switches the displayed equation", async () => {
    const user = userEvent.setup();
    renderHome();
    const section = document.getElementById("fits");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(scoped.getAllByRole("button")).toHaveLength(6);
    const decay = scoped.getByRole("button", { name: "Exponential decay" });
    expect(decay.getAttribute("aria-pressed")).toBe("true");
    expect(scoped.getByText("y = a·exp(−b·x)+c", { selector: "code" })).toBeTruthy();
    expect(scoped.getByText("0.9964")).toBeTruthy();

    const firstCurve = section?.querySelector(".hp-fits__curve")?.getAttribute("d") ?? "";
    expect(firstCurve).toMatch(/^M[\d.]+ [\d.]+ L/);
    expect(firstCurve).not.toMatch(/NaN|undefined/);
    expect(section?.querySelector(".hp-fits__band")?.getAttribute("d") ?? "").not.toMatch(
      /NaN|undefined/,
    );
    expect(section?.querySelectorAll(".hp-fits__points circle")).toHaveLength(12);

    const logistic = scoped.getByRole("button", { name: "Logistic growth" });
    await user.click(logistic);

    expect(logistic.getAttribute("aria-pressed")).toBe("true");
    expect(decay.getAttribute("aria-pressed")).toBe("false");
    expect(scoped.getByText("y = L/(1+exp(−k(x−x₀)))", { selector: "code" })).toBeTruthy();
    expect(scoped.queryByText("y = a·exp(−b·x)+c", { selector: "code" })).toBeNull();
    expect(section?.querySelector(".hp-fits__curve")?.getAttribute("d")).not.toBe(firstCurve);
  });

  it("renders the five-model AICc comparison in the statistics section", () => {
    renderHome();
    expect(document.querySelectorAll(".hp-aicc__bar")).toHaveLength(5);
    expect(screen.getByText(/ΔAICc against the best model/i)).toBeTruthy();
  });

  it("renders the Statistics section with its three sentences and the record of the check", () => {
    renderHome();
    const section = document.getElementById("statistics");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    expect(
      scoped.getByRole("heading", {
        level: 2,
        name: "Checked after the fit. Written up for the paper.",
      }),
    ).toBeTruthy();

    const sentences = [
      "After every fit, a fit audit checks the evidence for you: each check gets a verdict, the numbers behind it and what to do next.",
      "A methods text writes the fit up for you: the model, the estimator, the estimates with their standard errors and the citations, as plain text, Markdown or LaTeX.",
      "We looked for these two in the public documentation of CurveExpert and CurveExpert Pro, Origin, GraphPad Prism, LabPlot, SciDAVis, QtiPlot, jamovi and JASP in November 2026, and did not find either offered in its own right; those tools offer residual plots and tests, rankings, pairwise comparisons and equation export.",
    ];
    for (const sentence of sentences) {
      expect(scoped.getByText(sentence)).toBeTruthy();
    }

    // The record of that check is a file of this repository, on the address the footer's
    // source link uses.
    const record = scoped.getByRole("link", { name: "How we checked" });
    expect(record.getAttribute("href")).toBe(
      "https://github.com/amitwh/ConcreteInfo_CurveStudio/blob/main/docs/prior-art.md",
    );
    expect(record.getAttribute("target")).toBe("_blank");
    expect(record.getAttribute("rel")).toBe("noopener noreferrer");
  });

  it("lists the thirty-six statistical tools by family in the Statistics section", () => {
    renderHome();
    const section = document.getElementById("statistics");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    // One sentence says what the tools are for and where they run.
    expect(
      scoped.getByText(
        "Thirty-six statistical tools, from summarising the columns of a dataset to planning " +
          "the sample a study needs, compare means and ranks, trace relationships, count " +
          "associations, compare two methods, check a score's discrimination, a scale's " +
          "consistency and a process's stability, combine the effects of several studies, " +
          "weigh a hypothesis against its alternative under a stated prior, and model grouped " +
          "or time-to-event data — in the web app, the desktop app and the command line.",
      ),
    ).toBeTruthy();

    // Every family's title, in the catalogue's order, and every tool under its family.
    const families: Array<[string, readonly string[]]> = [
      ["Summarise", ["Descriptive statistics", "Distribution analysis"]],
      [
        "Compare means",
        [
          "Analysis of variance",
          "Two-way analysis of variance",
          "Repeated-measures analysis of variance",
          "t tests",
          "Equivalence test (TOST)",
        ],
      ],
      [
        "Rank-based comparisons",
        [
          "Kruskal–Wallis test",
          "Friedman test",
          "Mann-Whitney U test",
          "Wilcoxon signed-rank test",
          "Sign test",
        ],
      ],
      [
        "Relationships between columns",
        [
          "Correlation",
          "Principal component analysis",
          "Factor analysis",
          "Logistic regression",
          "Linear regression",
          "Mediation analysis",
        ],
      ],
      ["Counts", ["Contingency table", "McNemar's test", "Proportion tests"]],
      [
        "Method comparison",
        ["Bland–Altman agreement", "Deming regression", "Passing–Bablok regression"],
      ],
      [
        "Measurement and classification",
        [
          "Control chart and process capability",
          "Reliability (Cronbach's alpha)",
          "McDonald's omega",
          "Intraclass correlation (ICC)",
          "Cohen's kappa",
          "Receiver operating characteristic curve",
          "ROC curve comparison",
        ],
      ],
      ["Sample size and power", ["Sample size and power"]],
      ["Advanced models", ["Linear mixed model", "Survival analysis"]],
      ["Evidence synthesis", ["Meta-analysis"]],
      ["Bayesian tests", ["Bayesian test"]],
    ];

    const element = section as HTMLElement;
    const familyTitles = Array.from(element.querySelectorAll(".hp-stats-tools__family")).map(
      (family) => family.textContent,
    );
    expect(familyTitles).toEqual(families.map(([title]) => title));

    const toolTitles = Array.from(element.querySelectorAll(".hp-stats-tools__tool")).map(
      (tool) => tool.textContent,
    );
    expect(toolTitles).toEqual(families.flatMap(([, tools]) => tools));
    expect(toolTitles).toHaveLength(36);
  });

  it("says three more tools start from a fit, outside the catalogue", () => {
    renderHome();
    const section = document.getElementById("statistics");
    expect(section).not.toBeNull();
    const scoped = within(section as HTMLElement);

    // The three fit-centric tools are described beside the catalogue sentence, not listed
    // as picker tools: the count above stays the catalogue's exact thirty-one.
    const sentence = scoped.getByText(
      "Three more tools start from a fit: a model discernibility report, an experiment " +
        "feasibility simulator and a next-measurement advisor — in the web app, the desktop " +
        "app and the command line.",
    );
    expect(sentence).toBeTruthy();
    for (const tool of ["Model discernibility", "Experiment feasibility", "Next-measurement"]) {
      expect(scoped.queryByText(tool)).toBeNull();
    }
  });

  it("claims no absence in the Statistics section: what was not found is not proof", () => {
    renderHome();
    const text = (document.getElementById("statistics")?.textContent ?? "").toLowerCase();
    for (const banned of ["nowhere else", "unique", "only tool"]) {
      expect(text).not.toContain(banned);
      // and it is not written anywhere else on the page either
      expect(HOME_PAGE_SOURCE.toLowerCase()).not.toContain(banned);
    }
  });

  it("keeps the hero stat row: four numerals with their captions", () => {
    renderHome();
    // Scoped to the stats row: the strip's pills and the stage's figures repeat
    // some of these numerals ("~200 models", the "174 candidates" caption).
    const row = document.querySelector(".hp-trust .hp-trust__stats");
    expect(row).not.toBeNull();
    const stats = Array.from(row?.querySelectorAll(".hp-trust__stat") ?? []).map((stat) => [
      stat.querySelector(".hp-kpi__num")?.textContent,
      stat.querySelector(".hp-kpi__label")?.textContent,
    ]);
    expect(stats).toEqual([
      ["174", "candidates ranked in one run"],
      ["~200", "models in the library"],
      ["36", "statistical tools"],
      ["6", "export formats"],
    ]);
  });

  it("renders the before/now comparison band in full", () => {
    renderHome();
    const band = document.querySelector(".hp-cmp");
    expect(band).not.toBeNull();
    const before = band?.querySelector(".hp-cmp__col--before") ?? null;
    const after = band?.querySelector(".hp-cmp__col--after") ?? null;
    expect(before).not.toBeNull();
    expect(after).not.toBeNull();

    expect(
      within(before as HTMLElement).getByRole("heading", {
        level: 3,
        name: "What the analysis looks like now",
      }),
    ).toBeTruthy();
    expect(
      within(after as HTMLElement).getByRole("heading", {
        level: 3,
        name: "What it looks like with CurveStudio",
      }),
    ).toBeTruthy();

    const items = (column: Element | null): Array<string | undefined> =>
      Array.from(column?.querySelectorAll(".hp-cmp__item") ?? []).map(
        (item) => item.textContent,
      );
    expect(items(before)).toEqual([
      "a spreadsheet of pasted values",
      "a script copied from a forum",
      "whichever model happened to look best",
      "R² on its own",
      "parameters with no uncertainty",
      "a reviewer asking how the model was chosen",
      "the whole analysis redone for the next paper",
    ]);
    expect(items(after)).toEqual([
      "the pairs uploaded once",
      "every applicable form enumerated",
      "candidates ranked by AICc, then BIC, then cross-validated error",
      "adjusted R², RMSE and confidence intervals side by side",
      "parameter standard errors and confidence bands",
      "residual tests for normality, autocorrelation and heteroscedasticity",
      "one export carrying the data, the fit and the diagnostics",
    ]);
  });

  it("carries the travelling claim and the illustrative note with slide 0", () => {
    renderHome();
    const claim = document.querySelector(".hp-claim");
    expect(claim).not.toBeNull();
    const paragraphs = Array.from(claim?.querySelectorAll(".hp-claim__item") ?? []);
    expect(paragraphs).toHaveLength(6);

    // Exactly one claim is on: slide 0's. The other five carry no --on class.
    const onClaims = paragraphs.filter((paragraph) =>
      paragraph.classList.contains("hp-claim__item--on"),
    );
    expect(onClaims).toHaveLength(1);
    expect(onClaims[0]?.textContent).toBe(
      "Every applicable model is fitted and ranked in one run. The order is the result.",
    );
    expect(
      paragraphs.filter((paragraph) => !paragraph.classList.contains("hp-claim__item--on")),
    ).toHaveLength(5);

    expect(document.querySelector(".hp-stage__cap-title")?.textContent).toBe(
      "174 models fitted, ranked in one run",
    );
    expect(document.querySelector(".hp-stage__note")?.textContent).toBe(
      "Figures are an illustrative run, not live data.",
    );
  });

  it("rotates the showcase stage, holds on hover, and follows manual moves", () => {
    vi.useFakeTimers();
    try {
      const { container } = renderHome();
      const stage = container.querySelector(".hp-stage");
      const dots = within(container.querySelector(".hp-stage__dots") as HTMLElement).getAllByRole(
        "tab",
      );
      const caption = (): string =>
        container.querySelector(".hp-stage__cap-title")?.textContent ?? "";
      const claims = (): Element[] => Array.from(container.querySelectorAll(".hp-claim__item"));
      const onClaim = (): string | undefined =>
        claims().find((paragraph) => paragraph.classList.contains("hp-claim__item--on"))
          ?.textContent;
      const selected = (): number =>
        dots.findIndex((dot) => dot.getAttribute("aria-selected") === "true");

      // The stage opens on slide 0: its tab is the selected one, its panel the
      // only one that is not hidden.
      expect(dots).toHaveLength(6);
      expect(selected()).toBe(0);
      expect(caption()).toBe("174 models fitted, ranked in one run");
      const panels = container.querySelectorAll("[role='tabpanel']");
      expect(panels).toHaveLength(6);
      expect(panels[0]?.getAttribute("aria-hidden")).toBeNull();
      for (const panel of Array.from(panels).slice(1)) {
        expect(panel.getAttribute("aria-hidden")).toBe("true");
      }

      // One interval tick auto-advances to slide 1, and the claim travels with it.
      act(() => {
        vi.advanceTimersByTime(6500);
      });
      expect(selected()).toBe(1);
      expect(caption()).toBe("The winner, with its uncertainty");
      expect(onClaim()).toBe(
        "Adjusted R², AICc, RMSE and the parameter standard errors travel with the fit.",
      );
      expect(claims()[0]?.classList.contains("hp-claim__item--on")).toBe(false);

      // Hovering the stage pauses the rotation: two full ticks hold slide 1.
      fireEvent.mouseEnter(stage as HTMLElement);
      act(() => {
        vi.advanceTimersByTime(13_000);
      });
      expect(selected()).toBe(1);

      // Leaving the stage resumes from where it holds: the next tick moves on.
      fireEvent.mouseLeave(stage as HTMLElement);
      act(() => {
        vi.advanceTimersByTime(6500);
      });
      expect(selected()).toBe(2);

      // Clicking the sixth dot jumps straight to the last slide.
      fireEvent.click(dots[5]!);
      expect(selected()).toBe(5);
      expect(caption()).toBe("One export, everything in it");
      expect(onClaim()).toBe("One export carries the data, the model and the diagnostics.");

      // Arrow keys outside the stage step it, wrapping around both ends of six.
      fireEvent.keyDown(window.document.body, { key: "ArrowRight" });
      expect(selected()).toBe(0);
      expect(caption()).toBe("174 models fitted, ranked in one run");
      fireEvent.keyDown(window.document.body, { key: "ArrowLeft" });
      expect(selected()).toBe(5);
      expect(caption()).toBe("One export, everything in it");
    } finally {
      vi.useRealTimers();
    }
  });

  it("pauses the showcase on focus and with its button, and roves the dot tablist", () => {
    vi.useFakeTimers();
    try {
      const { container } = renderHome();
      const stage = container.querySelector(".hp-stage") as HTMLElement;
      const dots = within(
        container.querySelector(".hp-stage__dots") as HTMLElement,
      ).getAllByRole("tab");
      const selected = (): number =>
        dots.findIndex((dot) => dot.getAttribute("aria-selected") === "true");

      // Focusing the carousel holds the rotation; leaving it resumes.
      act(() => stage.focus());
      expect(document.activeElement).toBe(stage);
      act(() => {
        vi.advanceTimersByTime(13_000);
      });
      expect(selected()).toBe(0);
      act(() => stage.blur());
      act(() => {
        vi.advanceTimersByTime(6500);
      });
      expect(selected()).toBe(1);

      // The pause button stops the rotation until resumed.
      fireEvent.click(screen.getByRole("button", { name: /pause automatic slide rotation/i }));
      act(() => {
        vi.advanceTimersByTime(13_000);
      });
      expect(selected()).toBe(1);
      fireEvent.click(screen.getByRole("button", { name: /resume automatic slide rotation/i }));
      act(() => {
        vi.advanceTimersByTime(6500);
      });
      expect(selected()).toBe(2);

      // The dots are a roving tablist: only the selected dot is in the tab order.
      expect(dots[2]?.getAttribute("tabindex")).toBe("0");
      expect(dots[0]?.getAttribute("tabindex")).toBe("-1");
      dots[2]?.focus();
      fireEvent.keyDown(dots[2] as HTMLElement, { key: "ArrowRight" });
      expect(document.activeElement).toBe(dots[3]);
      expect(selected()).toBe(3);
      fireEvent.keyDown(dots[3] as HTMLElement, { key: "End" });
      expect(document.activeElement).toBe(dots[5]);
      fireEvent.keyDown(dots[5] as HTMLElement, { key: "ArrowRight" });
      expect(document.activeElement).toBe(dots[0]);
      expect(selected()).toBe(0);
      fireEvent.keyDown(dots[0] as HTMLElement, { key: "ArrowLeft" });
      expect(document.activeElement).toBe(dots[5]);
    } finally {
      vi.useRealTimers();
    }
  });
});
