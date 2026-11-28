"use client";

import { useCallback, useEffect, useState } from "react";

import type { Health } from "@/lib/types";

/** Show "waking up" only if /health has not answered within this many ms. */
const WAKING_AFTER_MS = 1_500;
const RETRY_EVERY_MS = 5_000;
const GIVE_UP_AFTER_MS = 120_000;

export interface HealthState {
  /** The server has not answered yet and is probably cold-starting. */
  waking: boolean;
  /** No answer at all after the retry window. */
  unreachable: boolean;
  quotaExhausted: boolean;
  quotaResetsAt: string | null;
  /** Called when a stream reports `quota_exceeded`, before /health catches up. */
  markQuotaExhausted: () => void;
}

/** Pings /api/health on load (which also wakes Render) and reports quota status. */
export function useHealth(): HealthState {
  const [waking, setWaking] = useState(false);
  const [unreachable, setUnreachable] = useState(false);
  const [quotaExhausted, setQuotaExhausted] = useState(false);
  const [quotaResetsAt, setQuotaResetsAt] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    let answered = false;
    const started = Date.now();
    const wakingTimer = setTimeout(() => {
      if (!answered && !cancelled) setWaking(true);
    }, WAKING_AFTER_MS);

    async function ping(): Promise<void> {
      while (!cancelled) {
        try {
          const response = await fetch("/api/health", { cache: "no-store" });
          if (response.ok) {
            const health = (await response.json()) as Health;
            answered = true;
            if (cancelled) return;
            setWaking(false);
            setUnreachable(false);
            setQuotaExhausted(health.llm_quota === "exhausted");
            setQuotaResetsAt(health.llm_quota_resets_at ?? null);
            return;
          }
        } catch {
          // network error: retry below
        }
        if (Date.now() - started > GIVE_UP_AFTER_MS) {
          if (!cancelled) {
            setWaking(false);
            setUnreachable(true);
          }
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, RETRY_EVERY_MS));
      }
    }

    void ping();
    return () => {
      cancelled = true;
      clearTimeout(wakingTimer);
    };
  }, []);

  const markQuotaExhausted = useCallback(() => setQuotaExhausted(true), []);

  return { waking, unreachable, quotaExhausted, quotaResetsAt, markQuotaExhausted };
}
