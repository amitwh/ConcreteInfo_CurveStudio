import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { Modal } from "./Modal";

describe("Modal", () => {
  it("is a labelled dialog that closes on Escape and on the backdrop", async () => {
    const onClose = vi.fn();
    const user = userEvent.setup();
    const { container, rerender } = render(
      <Modal title="Help contents" onClose={onClose}>
        <p>Body</p>
      </Modal>,
    );
    const dialog = screen.getByRole("dialog", { name: "Help contents" });
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(screen.getByText("Body")).toBeTruthy();

    await user.keyboard("{Escape}");
    expect(onClose).toHaveBeenCalledTimes(1);

    const backdrop = container.querySelector(".modal") as HTMLElement;
    await user.pointer({ keys: "[MouseLeft]", target: backdrop });
    expect(onClose).toHaveBeenCalledTimes(2);

    // a click inside the panel never closes it
    rerender(
      <Modal title="Help contents" onClose={onClose}>
        <p>Body</p>
      </Modal>,
    );
    await user.click(screen.getByText("Body"));
    expect(onClose).toHaveBeenCalledTimes(2);
  });

  it("offers an explicit close button", async () => {
    const onClose = vi.fn();
    const user = userEvent.setup();
    render(
      <Modal title="About CurveStudio" onClose={onClose}>
        <p>Body</p>
      </Modal>,
    );
    await user.click(screen.getByRole("button", { name: "Close" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("locks page scrolling while open and gives it back on close", () => {
    const { unmount } = render(
      <Modal title="Help" onClose={() => {}}>
        <p>Body</p>
      </Modal>,
    );
    expect(document.body.style.overflow).toBe("hidden");
    unmount();
    expect(document.body.style.overflow).toBe("");
  });

  it("keeps Tab and Shift+Tab inside the panel", async () => {
    const user = userEvent.setup();
    render(
      <>
        <button type="button">Outside</button>
        <Modal title="Trap" onClose={() => {}}>
          <button type="button">First</button>
          <button type="button">Last</button>
        </Modal>
      </>,
    );
    const dialog = screen.getByRole("dialog", { name: "Trap" });
    const close = screen.getByRole("button", { name: "Close" });
    const first = screen.getByRole("button", { name: "First" });
    const last = screen.getByRole("button", { name: "Last" });
    expect(document.activeElement).toBe(dialog);

    await user.tab();
    expect(document.activeElement).toBe(close);
    await user.tab();
    expect(document.activeElement).toBe(first);
    await user.tab();
    expect(document.activeElement).toBe(last);
    await user.tab();
    expect(document.activeElement).toBe(close);
    await user.tab({ shift: true });
    expect(document.activeElement).toBe(last);
  });

  it("returns focus to the control that opened the dialog", () => {
    const outside = document.createElement("button");
    outside.textContent = "Opener";
    document.body.appendChild(outside);
    outside.focus();
    const { unmount } = render(
      <Modal title="Help" onClose={() => {}}>
        <p>Body</p>
      </Modal>,
    );
    expect(document.activeElement).toBe(screen.getByRole("dialog"));
    unmount();
    expect(document.activeElement).toBe(outside);
    outside.remove();
  });
});
