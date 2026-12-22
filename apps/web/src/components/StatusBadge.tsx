import type { ReactElement } from "react";

/** An error event's status, an account's role, or a subscription's status. */
export type StatusKind =
  | "new"
  | "acknowledged"
  | "resolved"
  | "ignored"
  | "member"
  | "admin"
  | "active"
  | "pending";

/** One tone per kind: urgency for an error's status, standing for a role or a
 *  subscription (a live one is fine, one awaiting its payment is not yet). */
const TONE: Record<StatusKind, string> = {
  new: "badge--bad",
  acknowledged: "badge--warning",
  resolved: "badge--ok",
  ignored: "badge--muted",
  member: "badge--info",
  admin: "badge--accent",
  active: "badge--ok",
  pending: "badge--warning",
};

/** A status or role as a labelled pill. */
export function StatusBadge({ kind }: { kind: StatusKind }): ReactElement {
  return (
    <span className={`badge ${TONE[kind]}`}>
      {kind.charAt(0).toUpperCase()}
      {kind.slice(1)}
    </span>
  );
}
