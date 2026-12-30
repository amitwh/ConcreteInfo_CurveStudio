import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import {
  api,
  ApiError,
  type BillingStatusOut,
  type SubscribeOut,
  type SubscriptionOut,
} from "../api/client";
import { renderWithQuery } from "../test/render";
import { SubscribePanel } from "./SubscribePanel";

/** 27 January 2027, the day the hosted app starts charging, in IST. */
const ENABLED_AT = "2027-01-27T00:00:00+05:30";

const STATUS: BillingStatusOut = {
  configured: true,
  currency: "INR",
  enabled_at: ENABLED_AT,
  open: false,
  plan: "CurveStudio hosted",
  price_paise: 9900,
  subscription: null,
};

const OPEN: BillingStatusOut = { ...STATUS, open: true };

/** A subscription row as the server stores one: Razorpay's status mirrored verbatim. */
function subscription(over: Partial<SubscriptionOut> = {}): SubscriptionOut {
  return {
    id: "sub-1",
    plan: "CurveStudio hosted",
    status: "active",
    cancel_at_cycle_end: false,
    current_period_end: "2027-02-27T23:59:59+05:30",
    created_at: "2027-01-27T10:00:00+05:30",
    ...over,
  };
}

const CHECKOUT_URL = "https://checkout.razorpay.example.test/sub/abc123";
const SUBSCRIBED: SubscribeOut = {
  checkout_url: CHECKOUT_URL,
  subscription: subscription({ status: "created", current_period_end: null }),
};

function renderPanel(): void {
  renderWithQuery(<SubscribePanel />);
}

/** Mocks the status the panel loads with, renders it and returns the user-event driver. */
async function loaded(status: BillingStatusOut): Promise<ReturnType<typeof userEvent.setup>> {
  vi.spyOn(api, "getBillingStatus").mockResolvedValue(status);
  renderPanel();
  await screen.findByRole("heading", { name: "Plan" });
  return userEvent.setup();
}

describe("SubscribePanel", () => {
  it("shows the quiet state when the installation does not sell subscriptions", async () => {
    await loaded({ ...STATUS, configured: false, enabled_at: null });
    expect(
      screen.getByText("Subscriptions are not available on this installation."),
    ).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Subscribe" })).toBeNull();
    expect(screen.queryByText(/a month/)).toBeNull();
  });

  it("shows the opening date, the price and a disabled Subscribe button before the day", async () => {
    const subscribe = vi.spyOn(api, "subscribe").mockResolvedValue(SUBSCRIBED);
    const user = await loaded(STATUS);

    expect(screen.getByText(/Subscriptions open on 27 January 2027/)).toBeTruthy();
    expect(screen.getByText("₹99")).toBeTruthy();
    expect(screen.getByText(/paid on Razorpay's hosted page/)).toBeTruthy();

    const button = screen.getByRole("button", { name: "Subscribe" });
    expect((button as HTMLButtonElement).disabled).toBe(true);
    await user.click(button); // a disabled control delivers no event
    expect(subscribe).not.toHaveBeenCalled();
    expect(screen.getByText(/free until then/)).toBeTruthy();
  });

  it("enables Subscribe once subscriptions are open, without an ended one to mention", async () => {
    await loaded(OPEN);
    const button = screen.getByRole("button", { name: "Subscribe" });
    expect((button as HTMLButtonElement).disabled).toBe(false);
    expect(screen.queryByRole("button", { name: "Subscribe again" })).toBeNull();
    expect(screen.queryByText(/previous subscription/)).toBeNull();
  });

  /** A placeholder tab returned by `window.open`: the checkout URL is assigned once it arrives. */
  function fakeTab(): { opener: unknown; location: { href: string }; focus: ReturnType<typeof vi.fn>; close: ReturnType<typeof vi.fn>; closed: boolean } {
    return {
      opener: window,
      location: { href: "" },
      focus: vi.fn(),
      close: vi.fn(),
      closed: false,
    };
  }

  it("opens a placeholder tab synchronously, then sends it to Razorpay's checkout", async () => {
    const tab = fakeTab();
    const open = vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);
    vi.spyOn(api, "subscribe").mockResolvedValue(SUBSCRIBED);
    vi.spyOn(api, "getBillingStatus").mockResolvedValue(OPEN);
    renderPanel();
    const user = userEvent.setup();
    await screen.findByRole("heading", { name: "Plan" });

    await user.click(screen.getByRole("button", { name: "Subscribe" }));
    expect(open).toHaveBeenCalledWith("", "_blank");
    expect(tab.opener).toBeNull();

    await waitFor(() => expect(tab.location.href).toBe(CHECKOUT_URL));
    expect(tab.focus).toHaveBeenCalled();

    const note = await screen.findByRole("status");
    expect(note.textContent).toMatch(/Razorpay window/i);

    // Refresh asks the server again; the note stays up while the webhook has not confirmed.
    await user.click(within(note).getByRole("button", { name: "Refresh status" }));
    expect(api.getBillingStatus).toHaveBeenCalledTimes(2);
    expect(screen.getByRole("status").textContent).toMatch(/Razorpay window/i);
  });

  it("opens the placeholder before the subscribe request answers", async () => {
    const tab = fakeTab();
    const open = vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);
    let release!: (out: SubscribeOut) => void;
    vi.spyOn(api, "subscribe").mockReturnValue(
      new Promise<SubscribeOut>((resolve) => {
        release = resolve;
      }),
    );
    const user = await loaded(OPEN);

    await user.click(screen.getByRole("button", { name: "Subscribe" }));
    expect(open).toHaveBeenCalledTimes(1);
    expect(open).toHaveBeenCalledWith("", "_blank");
    expect(tab.location.href).toBe("");

    release(SUBSCRIBED);
    await waitFor(() => expect(tab.location.href).toBe(CHECKOUT_URL));
  });

  it("offers a direct checkout link when the popup is blocked", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.spyOn(api, "subscribe").mockResolvedValue(SUBSCRIBED);
    const user = await loaded(OPEN);

    await user.click(screen.getByRole("button", { name: "Subscribe" }));
    const note = await screen.findByRole("status");
    expect(note.textContent).toMatch(/blocked the Razorpay window/i);
    const link = within(note).getByRole("link", { name: "Open the checkout" });
    expect(link.getAttribute("href")).toBe(CHECKOUT_URL);
    expect(link.getAttribute("rel")).toBe("noopener noreferrer");
  });

  it("refuses a checkout address that is not https", async () => {
    const tab = fakeTab();
    vi.spyOn(window, "open").mockReturnValue(tab as unknown as Window);
    vi.spyOn(api, "subscribe").mockResolvedValue({
      ...SUBSCRIBED,
      checkout_url: "javascript:alert(1)",
    });
    const user = await loaded(OPEN);

    await user.click(screen.getByRole("button", { name: "Subscribe" }));
    expect((await screen.findByRole("alert")).textContent).toMatch(/secure https link/i);
    expect(tab.close).toHaveBeenCalled();
    expect(tab.location.href).toBe("");
    expect(screen.queryByRole("status")).toBeNull();
  });

  it("switches to the subscription once a refresh reports it confirmed", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.spyOn(api, "subscribe").mockResolvedValue(SUBSCRIBED);
    vi.spyOn(api, "getBillingStatus")
      .mockResolvedValueOnce(OPEN)
      .mockResolvedValue({ ...OPEN, subscription: subscription() });
    renderPanel();
    const user = userEvent.setup();
    await screen.findByRole("heading", { name: "Plan" });

    await user.click(screen.getByRole("button", { name: "Subscribe" }));
    await screen.findByRole("status");
    await user.click(screen.getByRole("button", { name: "Refresh status" }));

    expect(await screen.findByText("Active")).toBeTruthy();
    expect(screen.getByText(/Paid until 27 February 2027/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Subscribe" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Refresh status" })).toBeNull();
  });

  it.each([
    ["active", "Active"],
    ["pending", "Pending"],
  ] as const)(
    "manages a %s subscription: its status, what it is paid until, and the cancel",
    async (status, label) => {
      vi.spyOn(api, "cancelSubscription").mockResolvedValue(
        subscription({ status, cancel_at_cycle_end: true }),
      );
      // After the cancel the panel refetches, and the refreshed row says where it ends.
      vi.spyOn(api, "getBillingStatus")
        .mockResolvedValueOnce({ ...OPEN, subscription: subscription({ status }) })
        .mockResolvedValue({
          ...OPEN,
          subscription: subscription({ status, cancel_at_cycle_end: true }),
        });
      renderPanel();
      const user = userEvent.setup();
      await screen.findByRole("heading", { name: "Plan" });

      expect(screen.getByText(label)).toBeTruthy();
      expect(screen.getByText(/Paid until 27 February 2027/)).toBeTruthy();
      expect(screen.queryByRole("button", { name: "Subscribe" })).toBeNull();

      await user.click(screen.getByRole("button", { name: "Cancel subscription" }));
      const dialog = await screen.findByRole("dialog", { name: "Cancel this subscription?" });
      await user.click(within(dialog).getByRole("button", { name: "Cancel subscription" }));

      await waitFor(() => expect(api.cancelSubscription).toHaveBeenCalledTimes(1));
      expect(api.getBillingStatus).toHaveBeenCalledTimes(2);
      expect(await screen.findByText(/no further payments are taken/)).toBeTruthy();
      expect(screen.queryByRole("dialog")).toBeNull();
    },
  );

  it("says a cancelled subscription is over and offers Subscribe again", async () => {
    await loaded({
      ...OPEN,
      subscription: subscription({ status: "cancelled", current_period_end: null }),
    });

    expect(screen.getByText(/previous subscription is/)).toBeTruthy();
    expect(screen.getByText("cancelled")).toBeTruthy();
    const button = screen.getByRole("button", { name: "Subscribe again" });
    expect((button as HTMLButtonElement).disabled).toBe(false);
    expect(screen.queryByRole("button", { name: "Cancel subscription" })).toBeNull();
  });

  it("surfaces a billing refusal's message exactly as the server words it", async () => {
    vi.spyOn(window, "open").mockReturnValue(null);
    vi.spyOn(api, "subscribe").mockRejectedValue(
      new ApiError(
        403,
        "BILLING_NOT_ENABLED",
        "Subscriptions open on 27 January 2027; the hosted plan cannot be bought before then.",
        null,
      ),
    );
    const user = await loaded(OPEN);

    await user.click(screen.getByRole("button", { name: "Subscribe" }));

    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(
      "Subscriptions open on 27 January 2027; the hosted plan cannot be bought before then.",
    );
    // The waiting note never appears: the checkout never opened.
    expect(screen.queryByRole("status")).toBeNull();
  });
});
