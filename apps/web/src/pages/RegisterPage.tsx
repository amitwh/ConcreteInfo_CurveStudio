/**
 * /register — mirrors the server's RegisterIn contract: an email address and a password
 * of 10–128 characters; the optional display name is capped at 100 characters. Server
 * rejections (duplicate email, registration disabled) are shown inline.
 *
 * Registration does not sign the user in: the address is verified from an email link
 * first, so a successful submit swaps the form for a "check your inbox" panel.
 */

import { useState, type ReactElement, type SubmitEvent } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../api/auth";
import { api, ApiError } from "../api/client";
import { AppFooter } from "../components/AppFooter";
import { OAuthButtons } from "../components/OAuthButtons";
import { errorText } from "../components/States";

const EMAIL_RE = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

const RESEND_NOTE = "if an unverified account exists, a new verification email has been sent.";

interface FieldErrors {
  name?: string;
  email?: string;
  password?: string;
}

export function RegisterPage(): ReactElement {
  const { register } = useAuth();
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [fieldErrors, setFieldErrors] = useState<FieldErrors>({});
  const [error, setError] = useState<string | null>(null);
  const [sentTo, setSentTo] = useState<string | null>(null);
  const [resendNote, setResendNote] = useState<string | null>(null);
  const [resendError, setResendError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const clearField = (field: keyof FieldErrors): void => {
    setFieldErrors((current) => (current[field] === undefined ? current : { ...current, [field]: undefined }));
  };

  const onSubmit = async (event: SubmitEvent<HTMLFormElement>): Promise<void> => {
    event.preventDefault();
    setError(null);
    const errors: FieldErrors = {
      name: name.length > 100 ? "the name must be at most 100 characters" : undefined,
      email: EMAIL_RE.test(email) ? undefined : "enter a valid email address",
      password:
        password.length < 10 || password.length > 128
          ? "the password must be between 10 and 128 characters"
          : undefined,
    };
    setFieldErrors(errors);
    if (errors.name !== undefined || errors.email !== undefined || errors.password !== undefined) {
      return;
    }
    setBusy(true);
    try {
      await register(email, password, name);
      setSentTo(email);
    } catch (err) {
      if (err instanceof ApiError && err.status === 409) {
        setError("an account with this email already exists — sign in instead");
      } else {
        setError(
          err instanceof ApiError ? err.message : errorText(err, "registration failed; try again"),
        );
      }
    } finally {
      setBusy(false);
    }
  };

  const onResend = async (): Promise<void> => {
    if (sentTo === null) return;
    setResendNote(null);
    setResendError(null);
    setBusy(true);
    try {
      await api.resendVerification(sentTo);
      setResendNote(RESEND_NOTE);
    } catch (err) {
      setResendError(errorText(err, "could not resend the verification email; try again"));
    } finally {
      setBusy(false);
    }
  };

  if (sentTo !== null) {
    return (
      <main className="auth-page">
        <section className="card auth-card" role="status">
          <h1>Check your inbox</h1>
          <p>
            Check your inbox — we sent a verification link to {sentTo}. Open it, then sign in.
          </p>
          <button
            type="button"
            className="btn btn--small"
            disabled={busy}
            onClick={() => void onResend()}
          >
            Resend verification email
          </button>
          {resendNote !== null && <p className="muted">{resendNote}</p>}
          {resendError !== null && (
            <p className="alert alert--error" role="alert">
              {resendError}
            </p>
          )}
          <p className="muted">
            <Link to="/#login-card">Go to sign in</Link>
          </p>
        </section>
      </main>
    );
  }

  return (
    <>
    <main className="auth-page">
      <form className="card auth-card" onSubmit={(e) => void onSubmit(e)} noValidate>
        <h1>Create an account</h1>
        <p className="muted">Registration mirrors the server rules: email + 10–128 character password.</p>
        {error !== null && (
          <p className="alert alert--error" role="alert">
            {error}
          </p>
        )}
        <div className="field">
          <label htmlFor="register-name">Name (optional)</label>
          <input
            id="register-name"
            name="name"
            type="text"
            autoComplete="name"
            maxLength={100}
            value={name}
            aria-invalid={fieldErrors.name !== undefined}
            aria-describedby={fieldErrors.name !== undefined ? "register-name-error" : undefined}
            onChange={(e) => {
              setName(e.target.value);
              clearField("name");
            }}
          />
          {fieldErrors.name !== undefined && (
            <p id="register-name-error" className="alert alert--error" role="alert">
              {fieldErrors.name}
            </p>
          )}
        </div>
        <div className="field">
          <label htmlFor="register-email">Email</label>
          <input
            id="register-email"
            name="email"
            type="email"
            autoComplete="email"
            value={email}
            aria-invalid={fieldErrors.email !== undefined}
            aria-describedby={fieldErrors.email !== undefined ? "register-email-error" : undefined}
            onChange={(e) => {
              setEmail(e.target.value);
              clearField("email");
            }}
            required
          />
          {fieldErrors.email !== undefined && (
            <p id="register-email-error" className="alert alert--error" role="alert">
              {fieldErrors.email}
            </p>
          )}
        </div>
        <div className="field">
          <label htmlFor="register-password">Password (10–128 characters)</label>
          <input
            id="register-password"
            name="password"
            type="password"
            autoComplete="new-password"
            value={password}
            aria-invalid={fieldErrors.password !== undefined}
            aria-describedby={
              fieldErrors.password !== undefined ? "register-password-error" : undefined
            }
            onChange={(e) => {
              setPassword(e.target.value);
              clearField("password");
            }}
            required
          />
          {fieldErrors.password !== undefined && (
            <p id="register-password-error" className="alert alert--error" role="alert">
              {fieldErrors.password}
            </p>
          )}
        </div>
        <button type="submit" className="btn btn--primary" disabled={busy}>
          {busy ? "Creating…" : "Create account"}
        </button>
        <p className="muted">
          Already registered? <Link to="/#login-card">Sign in</Link>
        </p>
      </form>
      <OAuthButtons />
    </main>
    <AppFooter />
  </>
  );
}
