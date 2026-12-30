/**
 * /feedback — one message about the app, straight to the team's inbox. The endpoint is
 * anonymous-or-signed-in, so only a category and a message are needed; the contact e-mail
 * is optional and prefilled from the account when there is one. The shell opens it as an
 * overlay over the workspace, like the profile, so it is a plain column of sections with
 * no page chrome of its own.
 *
 * The form never waits on the profile: the account is only a convenience here, so the
 * prefill arrives whenever /me answers — and the form works when it never does.
 */

import { useEffect, useId, useRef, useState, type FormEvent, type ReactElement } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type FeedbackIn } from "../api/client";
import { ErrorBox } from "../components/States";

/** The profile's key in the query cache — the same one ProfilePage fills, so a panel
 *  opened after the profile has the address without a second request. */
const ME_KEY = ["me"] as const;

/** The hard cap on a message; the server refuses anything longer. */
const MAX_MESSAGE = 4000;

/** The same address check the registration and sign-in pages use. */
const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

/** The four categories, in the order the form offers them. */
const CATEGORIES: ReadonlyArray<{ value: FeedbackIn["category"]; label: string }> = [
  { value: "works", label: "It works well" },
  { value: "incorrect", label: "Something is wrong or incorrect" },
  { value: "missing", label: "A feature is missing" },
  { value: "other", label: "Something else" },
];

export function FeedbackPanel(): ReactElement {
  // Best-effort: an unreadable profile costs only the prefill, never the form — the
  // endpoint takes anonymous messages, so a failed /me is not this page's error to show.
  const meQuery = useQuery({ queryKey: ME_KEY, queryFn: () => api.me() });
  return <FeedbackForm accountEmail={meQuery.data?.email ?? ""} />;
}

/** The form itself, shared by the shell's overlay (signed in, e-mail prefilled) and the
 *  home page's footer (anonymous, nothing prefilled). The endpoint takes both. */
export function FeedbackForm({ accountEmail }: { accountEmail: string }): ReactElement {
  const headingId = useId();
  const messageId = useId();
  const emailId = useId();

  const [category, setCategory] = useState<FeedbackIn["category"]>("other");
  const [message, setMessage] = useState("");
  const [email, setEmail] = useState(accountEmail);
  // The prefill usually lands a moment after the form: an address the person has already
  // typed — or deliberately cleared — is never overwritten.
  useEffect(() => {
    if (accountEmail !== "") {
      setEmail((current) => (current === "" ? accountEmail : current));
    }
  }, [accountEmail]);

  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [sendError, setSendError] = useState<unknown>(null);
  const [emailError, setEmailError] = useState<string | null>(null);
  // A ref, not the state: two clicks in one tick must not both get through before React
  // has re-rendered the button as disabled.
  const inflight = useRef(false);

  const send = (event: FormEvent<HTMLFormElement>): void => {
    event.preventDefault();
    if (inflight.current || message.trim() === "") return;
    const trimmedEmail = email.trim();
    if (trimmedEmail !== "" && !EMAIL_RE.test(trimmedEmail)) {
      setEmailError("enter a valid email address");
      return;
    }
    setEmailError(null);
    inflight.current = true;
    setBusy(true);
    setSendError(null);
    api
      .submitFeedback({
        category,
        message,
        email: trimmedEmail !== "" ? trimmedEmail : undefined,
        // The web sends no name: signed in, the account is known server-side.
        name: undefined,
        page: "web",
      })
      .then(() => setSent(true))
      .catch((error: unknown) => setSendError(error))
      .finally(() => {
        inflight.current = false;
        setBusy(false);
      });
  };

  if (sent) {
    return (
      <div className="profile-page">
        <section className="profile-section" aria-labelledby={headingId}>
          <h3 id={headingId}>Give feedback</h3>
          <p className="alert alert--success" role="status">
            Thank you — the feedback reached us. We read every report.
          </p>
        </section>
      </div>
    );
  }

  return (
    <div className="profile-page">
      <section className="profile-section" aria-labelledby={headingId}>
        <h3 id={headingId}>Give feedback</h3>
        <form className="profile-form" onSubmit={send} noValidate>
          <fieldset className="fieldset" disabled={busy}>
            <legend>Category</legend>
            {CATEGORIES.map((choice) => (
              <label className="check" key={choice.value}>
                <input
                  type="radio"
                  name="feedback-category"
                  value={choice.value}
                  checked={category === choice.value}
                  onChange={() => setCategory(choice.value)}
                />
                {choice.label}
              </label>
            ))}
          </fieldset>
          <div className="field">
            <label htmlFor={messageId}>Message</label>
            <textarea
              id={messageId}
              value={message}
              rows={6}
              maxLength={MAX_MESSAGE}
              disabled={busy}
              onChange={(event) => setMessage(event.target.value.slice(0, MAX_MESSAGE))}
            />
            <p className="hint">
              {message.length} / {MAX_MESSAGE}
            </p>
          </div>
          <div className="field">
            <label htmlFor={emailId}>Contact e-mail (optional)</label>
            <input
              id={emailId}
              type="email"
              value={email}
              autoComplete="email"
              disabled={busy}
              aria-invalid={emailError !== null}
              aria-describedby={emailError !== null ? `${emailId}-error` : undefined}
              onChange={(event) => {
                setEmail(event.target.value);
                if (emailError !== null) setEmailError(null);
              }}
            />
            {emailError !== null && (
              <p id={`${emailId}-error`} className="alert alert--error" role="alert">
                {emailError}
              </p>
            )}
          </div>
          {sendError !== null && <ErrorBox error={sendError} />}
          <button
            type="submit"
            className="btn btn--primary"
            disabled={busy || message.trim() === ""}
          >
            {busy ? "Sending…" : "Send"}
          </button>
        </form>
      </section>
    </div>
  );
}
