/**
 * Session-scoped memory of a job still running on the server. The workspace unmounts on
 * every tab switch, so without this a remount loses the job id and either stops
 * following the job (manual fit / opened Auto-fit row) or starts a second Auto-fit run.
 * Entries are removed when the job reaches a terminal status; an unmount leaves them be.
 *
 * Keys are scoped to the dataset (and, for the shared job poller, the signed-in user) so
 * one workspace never resumes a job that belongs to another dataset.
 */

const SHARED_PREFIX = "curvestudio:pending-job:";
const AUTOFIT_PREFIX = "curvestudio:autofit-job:";

export type PendingJobSource = "manual" | "opened-row";

export interface PendingJob {
  jobId: string;
  datasetId: string;
  source: PendingJobSource;
}

function sharedKey(userId: string | null, datasetId: string): string {
  return `${SHARED_PREFIX}${userId ?? "anon"}:${datasetId}`;
}

function autofitKey(datasetId: string): string {
  return `${AUTOFIT_PREFIX}${datasetId}`;
}

function readJson(key: string): Record<string, unknown> | null {
  try {
    const raw = window.sessionStorage.getItem(key);
    if (raw === null) return null;
    const parsed: unknown = JSON.parse(raw);
    if (typeof parsed !== "object" || parsed === null || Array.isArray(parsed)) return null;
    return parsed as Record<string, unknown>;
  } catch {
    return null;
  }
}

function removeKey(key: string): void {
  try {
    window.sessionStorage.removeItem(key);
  } catch {
    // Storage unavailable (private mode, quota): nothing was persisted anyway.
  }
}

/** Remember the job a manual fit or an opened Auto-fit row is waiting for. */
export function savePendingJob(
  userId: string | null,
  datasetId: string,
  jobId: string,
  source: PendingJobSource,
): void {
  try {
    window.sessionStorage.setItem(
      sharedKey(userId, datasetId),
      JSON.stringify({ jobId, datasetId, source }),
    );
  } catch {
    // Storage unavailable: resume degrades to not resuming, never to polling the wrong job.
  }
}

/** The dataset's pending job for this user, or null; a malformed entry is discarded. */
export function readPendingJob(userId: string | null, datasetId: string): PendingJob | null {
  const key = sharedKey(userId, datasetId);
  const parsed = readJson(key);
  if (parsed === null) {
    removeKey(key);
    return null;
  }
  const { jobId, datasetId: storedDataset, source } = parsed;
  if (
    typeof jobId !== "string" ||
    jobId === "" ||
    storedDataset !== datasetId ||
    (source !== "manual" && source !== "opened-row")
  ) {
    removeKey(key);
    return null;
  }
  return { jobId, datasetId, source };
}

/** Forget the pending job; with `jobId`, only when the stored job is still that one. */
export function clearPendingJob(
  userId: string | null,
  datasetId: string,
  jobId?: string,
): void {
  const key = sharedKey(userId, datasetId);
  if (jobId !== undefined) {
    const parsed = readJson(key);
    if (parsed !== null && parsed.jobId !== jobId) return;
  }
  removeKey(key);
}

/** Remember the Auto-fit job id still running for this dataset. */
export function savePendingAutofit(datasetId: string, jobId: string): void {
  try {
    window.sessionStorage.setItem(
      autofitKey(datasetId),
      JSON.stringify({ jobId, datasetId }),
    );
  } catch {
    // Storage unavailable: the server's one-active-run guard still prevents a double run.
  }
}

/** The dataset's pending Auto-fit job id, or null; a malformed/foreign entry is discarded. */
export function readPendingAutofit(datasetId: string): string | null {
  const key = autofitKey(datasetId);
  const parsed = readJson(key);
  if (parsed === null) {
    removeKey(key);
    return null;
  }
  const { jobId, datasetId: storedDataset } = parsed;
  if (typeof jobId !== "string" || jobId === "" || storedDataset !== datasetId) {
    removeKey(key);
    return null;
  }
  return jobId;
}

/** Forget the pending Auto-fit job; with `jobId`, only when the stored job is still that one. */
export function clearPendingAutofit(datasetId: string, jobId?: string): void {
  const key = autofitKey(datasetId);
  if (jobId !== undefined) {
    const parsed = readJson(key);
    if (parsed !== null && parsed.jobId !== jobId) return;
  }
  removeKey(key);
}
