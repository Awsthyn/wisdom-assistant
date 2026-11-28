import { CloudOff, Hourglass, Loader2, SearchX, ServerCrash } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import type { StreamError } from "@/lib/types";

export const QUOTA_MESSAGE =
  "The free AI quota for today is used up. Cached example questions still work: try one of them.";

function formatTime(iso: string): string {
  return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

export function WakingBanner() {
  return (
    <Alert role="status">
      <Loader2 className="animate-spin" />
      <AlertTitle>Waking up the server…</AlertTitle>
      <AlertDescription>
        The free hosting plan puts the API to sleep when idle. The first request can take up to a
        minute; everything is fast after that.
      </AlertDescription>
    </Alert>
  );
}

export function UnreachableBanner() {
  return (
    <Alert variant="destructive" role="alert">
      <CloudOff />
      <AlertTitle>The server is not responding</AlertTitle>
      <AlertDescription>Please reload the page in a minute.</AlertDescription>
    </Alert>
  );
}

export function QuotaBanner({ exhausted, resetsAt }: { exhausted: boolean; resetsAt?: string | null }) {
  if (!exhausted) return null;
  return (
    <Alert role="alert" className="border-amber-500/40 bg-amber-50 dark:bg-amber-950/30">
      <Hourglass />
      <AlertTitle>Daily AI quota used up</AlertTitle>
      <AlertDescription>
        {QUOTA_MESSAGE}
        {resetsAt ? ` New questions work again after ${formatTime(resetsAt)}.` : null}
      </AlertDescription>
    </Alert>
  );
}

function waitText(seconds: number): string {
  const minutes = Math.max(1, Math.round(seconds / 60));
  return minutes === 1 ? "1 minute" : `${minutes} minutes`;
}

/** What went wrong with one question: rate limit, nothing relevant, quota, other errors. */
export function StreamErrorNotice({ error }: { error: StreamError }) {
  switch (error.code) {
    case "rate_limited":
      return (
        <Alert role="alert">
          <Hourglass />
          <AlertTitle>Too many questions for now</AlertTitle>
          <AlertDescription>
            {error.retryAfterSeconds
              ? `You can ask again in ${waitText(error.retryAfterSeconds)}. `
              : null}
            {error.message}
          </AlertDescription>
        </Alert>
      );
    case "no_results":
      return (
        <Alert role="status">
          <SearchX />
          <AlertTitle>Nothing relevant in the wisdom books</AlertTitle>
          <AlertDescription>{error.message}</AlertDescription>
        </Alert>
      );
    case "quota_exceeded":
      return (
        <Alert role="alert" className="border-amber-500/40 bg-amber-50 dark:bg-amber-950/30">
          <Hourglass />
          <AlertTitle>Daily AI quota used up</AlertTitle>
          <AlertDescription>{error.message || QUOTA_MESSAGE}</AlertDescription>
        </Alert>
      );
    default:
      return (
        <Alert variant="destructive" role="alert">
          <ServerCrash />
          <AlertTitle>Something went wrong</AlertTitle>
          <AlertDescription>{error.message}</AlertDescription>
        </Alert>
      );
  }
}
