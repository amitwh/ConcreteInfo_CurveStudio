import { fireEvent, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { api, ApiError, type FeedbackReceivedOut, type MeOut } from "../api/client";
import { renderWithQuery } from "../test/render";
import { FeedbackPanel } from "./FeedbackPanel";

const PLAN = {
  name: "Free",
  max_datasets: 10,
  max_dataset_bytes: 100_000_000,
  max_fits: 1_00_000,
  max_autofits_per_day: 20,
};

const ME: MeOut = {
  id: "u1",
  email: "amit.h@example.test",
  name: "Amit Haridas",
  created_at: "2026-11-01T10:00:00+05:30",
  email_verified: true,
  role: "member",
  preferences: { error_reports: true, report_byline: false },
  last_login_at: "2026-11-20T09:30:00+05:30",
  plan: PLAN,
  usage: { datasets: 3, dataset_bytes: 25_000_000, fits: 80_000, autofits_today: 0 },
};

const RECEIVED: FeedbackReceivedOut = { received: true };

const CHOICES = [
  "It works well",
  "Something is wrong or incorrect",
  "A feature is missing",
  "Something else",
] as const;

function messageBox(): HTMLTextAreaElement {
  return screen.getByLabelText("Message") as HTMLTextAreaElement;
}

function emailField(): HTMLInputElement {
  return screen.getByLabelText("Contact e-mail (optional)") as HTMLInputElement;
}

function sendButton(): HTMLButtonElement {
  return screen.getByRole("button", { name: "Send" }) as HTMLButtonElement;
}

/** Mocks the profile the prefill reads and a succeeding send, renders the panel and
 *  returns the user-event driver. A test overrides a mock it is about. The form is up
 *  at once; the prefill lands a tick later, so the address is waited for. */
async function opened(me: MeOut = ME): Promise<ReturnType<typeof userEvent.setup>> {
  vi.spyOn(api, "me").mockResolvedValue(me);
  vi.spyOn(api, "submitFeedback").mockResolvedValue(RECEIVED);
  renderWithQuery(<FeedbackPanel />);
  await screen.findByRole("heading", { name: "Give feedback" });
  if (me.email !== "") await screen.findByDisplayValue(me.email);
  return userEvent.setup();
}

describe("FeedbackPanel", () => {
  it("offers the four categories with Something else chosen, and an empty counter", async () => {
    await opened();

    for (const label of CHOICES) {
      expect(screen.getByRole("radio", { name: label })).toBeTruthy();
    }
    expect(
      (screen.getByRole("radio", { name: "Something else" }) as HTMLInputElement).checked,
    ).toBe(true);
    for (const label of CHOICES.slice(0, 3)) {
      expect((screen.getByRole("radio", { name: label }) as HTMLInputElement).checked).toBe(
        false,
      );
    }
    expect(screen.getByText("0 / 4000")).toBeTruthy();
  });

  it("prefills the contact address from the signed-in account", async () => {
    await opened();
    expect(emailField().value).toBe("amit.h@example.test");
  });

  it("caps the message at 4000 characters, however much was pasted", async () => {
    await opened();
    // fireEvent, not userEvent: the cap has to hold for a pasted-over-long text too.
    fireEvent.change(messageBox(), { target: { value: "x".repeat(4100) } });

    expect(messageBox().value).toHaveLength(4000);
    expect(screen.getByText("4000 / 4000")).toBeTruthy();
  });

  it("keeps Send disabled while the message is blank, and sends nothing", async () => {
    const user = await opened();
    expect(sendButton().disabled).toBe(true);

    await user.type(messageBox(), "   "); // spaces only still counts as blank
    expect(sendButton().disabled).toBe(true);
    await user.click(sendButton());
    expect(api.submitFeedback).not.toHaveBeenCalled();
  });

  it("sends the chosen category, the message, page web and the typed address, then thanks", async () => {
    const user = await opened();
    await user.click(screen.getByRole("radio", { name: "A feature is missing" }));
    await user.type(messageBox(), "The CSV import drops the weight column.");
    await user.clear(emailField()); // replace the prefill with an address typed afresh
    await user.type(emailField(), "writer@example.test");
    await user.click(sendButton());

    expect(api.submitFeedback).toHaveBeenCalledTimes(1);
    expect(api.submitFeedback).toHaveBeenCalledWith({
      category: "missing",
      message: "The CSV import drops the weight column.",
      email: "writer@example.test",
      name: undefined,
      page: "web",
    });
    const note = await screen.findByRole("status");
    expect(note.textContent).toBe("Thank you — the feedback reached us. We read every report.");
    expect(screen.queryByRole("button", { name: "Send" })).toBeNull();
  });

  it("sends no address once the prefilled one is cleared out", async () => {
    const user = await opened();
    await user.type(messageBox(), "Works well overall.");
    await user.clear(emailField());
    await user.click(sendButton());

    expect(api.submitFeedback).toHaveBeenCalledWith({
      category: "other",
      message: "Works well overall.",
      email: undefined,
      name: undefined,
      page: "web",
    });
    await screen.findByRole("status");
  });

  it("rejects an invalid contact address in the page, with the field marked invalid", async () => {
    const user = await opened();
    await user.type(messageBox(), "The export page is blank.");
    await user.clear(emailField());
    await user.type(emailField(), "writer@example");
    await user.click(sendButton());

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toMatch(/valid email/i);
    expect(emailField().getAttribute("aria-invalid")).toBe("true");
    expect(emailField().getAttribute("aria-describedby")).toBe(`${emailField().id}-error`);
    expect(document.getElementById(`${emailField().id}-error`)?.textContent).toBe(
      "enter a valid email address",
    );
    expect(api.submitFeedback).not.toHaveBeenCalled();

    await user.type(emailField(), ".test");
    expect(emailField().getAttribute("aria-invalid")).toBe("false");
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("shows the form busy while the message is on its way", async () => {
    let release!: (out: FeedbackReceivedOut) => void;
    vi.spyOn(api, "me").mockResolvedValue(ME);
    vi.spyOn(api, "submitFeedback").mockReturnValue(
      new Promise<FeedbackReceivedOut>((resolve) => {
        release = resolve;
      }),
    );
    renderWithQuery(<FeedbackPanel />);
    const user = userEvent.setup();
    await user.type(messageBox(), "Still on its way.");
    const send = sendButton();
    await user.click(send);

    // the send is in flight: the button reads Sending… and the fields are locked
    expect(screen.getByRole("button", { name: "Sending…" }).hasAttribute("disabled")).toBe(
      true,
    );
    expect(messageBox().disabled).toBe(true);

    release(RECEIVED);
    expect(await screen.findByRole("status")).toBeTruthy();
  });

  it("shows the server's refusal verbatim and keeps the message for another try", async () => {
    const user = await opened();
    vi.mocked(api.submitFeedback).mockRejectedValue(
      new ApiError(429, "RATE_LIMITED", "too much feedback from here; try again later", null),
    );
    await user.type(messageBox(), "The axis labels overlap on the PDF report.");
    await user.click(sendButton());

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe("too much feedback from here; try again later");
    expect(messageBox().value).toBe("The axis labels overlap on the PDF report.");
    expect(sendButton().disabled).toBe(false);
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("stays usable without an account: an unreadable profile costs only the prefill", async () => {
    vi.spyOn(api, "me").mockRejectedValue(
      new ApiError(0, "NETWORK", "could not reach the server", null),
    );
    vi.spyOn(api, "submitFeedback").mockResolvedValue(RECEIVED);
    renderWithQuery(<FeedbackPanel />);
    const user = userEvent.setup();

    await user.type(messageBox(), "An anonymous note.");
    expect(emailField().value).toBe("");
    await user.click(sendButton());

    expect(api.submitFeedback).toHaveBeenCalledWith({
      category: "other",
      message: "An anonymous note.",
      email: undefined,
      name: undefined,
      page: "web",
    });
    expect(await screen.findByRole("status")).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });
});
