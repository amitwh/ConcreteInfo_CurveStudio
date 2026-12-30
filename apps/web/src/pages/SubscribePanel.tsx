/**
 * /subscribe — the hosted plan's subscription: what it costs, when subscriptions open,
 * and the account's subscription once there is one. The shell opens it as an overlay
 * over the workspace, like the profile, so it is a plain column of sections with no
 * page chrome of its own.
 *
 * Everything shown comes from GET /billing/status; the page never guesses a date or a
 * price. Subscribe opens Razorpay's hosted checkout in a new tab, and the plan turns on
 * server-side only when Razorpay's webhook confirms — there is no callback to handle, so
 * the panel shows a waiting note and refetches the status instead of deciding anything
 * itself.
 */

import { useEffect, useId, useRef, useState, type ReactElement } from "react";
import { useQuery, type UseQueryResult } from "@tanstack/react-query";
import { api, type BillingStatusOut, type SubscriptionOut } from "../api/client";
import { ConfirmDialog } from "../components/ConfirmDialog";
import { StatusBadge, type StatusKind } from "../components/StatusBadge";
import { ErrorBox, Loading, apiErrorText } from "../components/States";

/** The billing status in the query cache; every action below refetches it. */
const BILLING_KEY = ["billing", "status"] as const;

/** The statuses the account manages from here — the same set the server blocks a second
 *  subscription on. Anything else leaves the Subscribe button available. */
const MANAGING = new Set(["active", "pending"]);
/** The statuses a subscription ends in; the panel then says so and offers Subscribe again. */
const ENDED = new Set(["cancelled", "completed", "expired"]);

/** Only an absolute https link may be opened as Razorpay's hosted checkout. */
function httpsCheckoutUrl(raw: string): string | null {
  try {
    const url = new URL(raw);
    return url.protocol === "https:" ? url.toString() : null;
  } catch {
    return null;
  }
}

export function SubscribePanel(): ReactElement {
  const statusQuery = useQuery({ queryKey: BILLING_KEY, queryFn: () => api.getBillingStatus() });

  if (statusQuery.isPending) return <Loading label="Loading your subscription…" />;
  if (statusQuery.isError) {
    return (
      <div className="profile-page">
        <ErrorBox error={statusQuery.error} />
        <button type="button" className="btn" onClick={() => void statusQuery.refetch()}>
          Retry
        </button>
      </div>
    );
  }
  return <Panel status={statusQuery.data} result={statusQuery} />;
}

/** Paise → "₹99", grouped the Indian way. */
function rupees(paise: number): string {
  return `₹${(paise / 100).toLocaleString("en-IN")}`;
}

/** An ISO instant as a written-out IST date ("27 January 2027"); the raw text if unparseable. */
function longDate(iso: string | null): string {
  if (iso === null) return "";
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return new Intl.DateTimeFormat("en-IN", {
    day: "numeric",
    month: "long",
    year: "numeric",
    timeZone: "Asia/Kolkata",
  }).format(date);
}

/** The pill for a subscription's status; only the managing statuses are badged. */
function badgeKind(status: string): StatusKind | null {
  return MANAGING.has(status) ? (status as StatusKind) : null;
}

function Panel({
  status,
  result,
}: {
  status: BillingStatusOut;
  result: UseQueryResult<BillingStatusOut, Error>;
}): ReactElement {
  const sectionId = useId();
  const { subscription } = status;
  const managing = subscription !== null && MANAGING.has(subscription.status);
  const ended = subscription !== null && ENDED.has(subscription.status) ? subscription : null;

  // The checkout has been opened and Razorpay has not confirmed yet: the waiting note
  // stays up until the status reports a subscription the account manages (the refresh
  // button refetches it — there is no callback from Razorpay's window).
  const [awaiting, setAwaiting] = useState(false);
  useEffect(() => {
    if (managing) setAwaiting(false);
  }, [managing]);

  const [busy, setBusy] = useState(false);
  const [subscribeError, setSubscribeError] = useState<unknown>(null);
  const [checkoutUrl, setCheckoutUrl] = useState<string | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [cancelError, setCancelError] = useState<string | null>(null);
  // Refs, not the state: two clicks in one tick must not both get through before React
  // has re-rendered the controls as disabled.
  const subscribeInflight = useRef(false);
  const cancelInflight = useRef(false);

  const subscribe = (): void => {
    if (subscribeInflight.current) return;
    subscribeInflight.current = true;
    setBusy(true);
    setSubscribeError(null);
    setCheckoutUrl(null);
    // Open the tab synchronously inside the click: popup blockers only allow window.open
    // during a user gesture, not after the API request returns.
    const tab = window.open("", "_blank");
    if (tab !== null) tab.opener = null;
    api
      .subscribe()
      .then((out) => {
        const url = httpsCheckoutUrl(out.checkout_url);
        if (url === null) {
          tab?.close();
          setAwaiting(false);
          setSubscribeError("the checkout address from the server is not a secure https link");
          return;
        }
        if (tab !== null && !tab.closed) {
          tab.location.href = url;
          tab.focus();
          setAwaiting(true);
        } else {
          // A blocked popup leaves the checkout reachable through a direct link instead.
          setCheckoutUrl(url);
          setAwaiting(true);
        }
      })
      .catch((error: unknown) => {
        tab?.close();
        setSubscribeError(error);
      })
      .finally(() => {
        subscribeInflight.current = false;
        setBusy(false);
      });
  };

  const refresh = (): void => {
    void result.refetch();
  };

  const cancel = (): void => {
    if (cancelInflight.current) return;
    cancelInflight.current = true;
    setCancelling(true);
    setCancelError(null);
    api
      .cancelSubscription()
      .then(() => result.refetch())
      .then(() => setConfirming(false))
      .catch((error: unknown) =>
        setCancelError(apiErrorText(error, "could not cancel the subscription")),
      )
      .finally(() => {
        cancelInflight.current = false;
        setCancelling(false);
      });
  };

  /** Forget the previous refusal and ask for confirmation (the profile sections' way). */
  const openConfirm = (): void => {
    setCancelError(null);
    setConfirming(true);
  };

  return (
    <div className="profile-page">
      <section className="profile-section" aria-labelledby={sectionId}>
        <h3 id={sectionId}>Plan</h3>
        {subscribeError !== null && <ErrorBox error={subscribeError} />}
        {!status.configured ? (
          <p className="hint">Subscriptions are not available on this installation.</p>
        ) : managing && subscription !== null ? (
          <SubscriptionView subscription={subscription} locked={cancelling} onCancel={openConfirm} />
        ) : (
          <>
            {!status.open && (
              <p className="profile-plan">
                <strong>Subscriptions open on {longDate(status.enabled_at)}</strong>.
              </p>
            )}
            <PlanCard status={status} />
            {ended !== null && (
              <p className="hint">
                Your previous subscription is <strong>{ended.status}</strong> — you can subscribe
                again.
              </p>
            )}
            <button
              type="button"
              className="btn btn--primary"
              disabled={!status.open || busy}
              onClick={subscribe}
            >
              {ended !== null ? "Subscribe again" : "Subscribe"}
            </button>
            {!status.open && (
              <p className="hint">
                The app is free until then. The button unlocks on the day, by itself — no update
                is needed.
              </p>
            )}
            {status.open && awaiting && (
              <p className="alert alert--warning profile-verify" role="status">
                {checkoutUrl === null ? (
                  <>
                    Complete the payment in the Razorpay window. The plan starts here only
                    once Razorpay confirms it.
                  </>
                ) : (
                  <>
                    Your browser blocked the Razorpay window.{" "}
                    <a href={checkoutUrl} target="_blank" rel="noopener noreferrer">
                      Open the checkout
                    </a>{" "}
                    to pay; the plan starts here only once Razorpay confirms it.
                  </>
                )}
                <button
                  type="button"
                  className="btn btn--small"
                  disabled={result.isRefetching}
                  onClick={refresh}
                >
                  Refresh status
                </button>
              </p>
            )}
          </>
        )}
      </section>
      {confirming && (
        <ConfirmDialog
          title="Cancel this subscription?"
          message="The plan stays on until the end of the period already paid for, and no further payments are taken after that. You can subscribe again at any time."
          confirmLabel="Cancel subscription"
          busy={cancelling}
          error={cancelError}
          onConfirm={cancel}
          onClose={() => setConfirming(false)}
        />
      )}
    </div>
  );
}

/** The plan as the server sells it today: its price and where it is paid. */
function PlanCard({ status }: { status: BillingStatusOut }): ReactElement {
  return (
    <p className="profile-plan">
      <strong>{rupees(status.price_paise)}</strong> a month — {status.plan}, paid on Razorpay's
      hosted page.
    </p>
  );
}

/** A subscription the account manages: its status, what it is paid until, and the cancel. */
function SubscriptionView({
  subscription,
  locked,
  onCancel,
}: {
  subscription: SubscriptionOut;
  locked: boolean;
  onCancel: () => void;
}): ReactElement {
  // Only the managing statuses reach here, so the pill's kind is one of them.
  const kind = badgeKind(subscription.status) as StatusKind;
  return (
    <>
      <p className="profile-plan">
        Plan: <strong>{subscription.plan}</strong> <StatusBadge kind={kind} />
      </p>
      {subscription.current_period_end !== null && (
        <p>Paid until {longDate(subscription.current_period_end)}.</p>
      )}
      {subscription.cancel_at_cycle_end && (
        <p className="hint">
          Cancels at the end of the current period: the plan stays on until{" "}
          {longDate(subscription.current_period_end)}, and no further payments are taken.
        </p>
      )}
      <button type="button" className="btn" disabled={locked} onClick={onCancel}>
        Cancel subscription
      </button>
    </>
  );
}
