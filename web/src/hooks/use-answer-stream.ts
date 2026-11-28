"use client";

import { useCallback, useReducer, useRef } from "react";

import { readSSE } from "@/lib/sse";
import type {
  CitationReport,
  ErrorCode,
  Mode,
  SourcePassage,
  StreamError,
  ToolStep,
} from "@/lib/types";

export interface AnswerState {
  status: "idle" | "streaming" | "done" | "error";
  question: string;
  answer: string;
  sources: SourcePassage[];
  citations: CitationReport | null;
  steps: ToolStep[];
  error: StreamError | null;
  cached: boolean;
}

const INITIAL: AnswerState = {
  status: "idle",
  question: "",
  answer: "",
  sources: [],
  citations: null,
  steps: [],
  error: null,
  cached: false,
};

type Action =
  | { type: "start"; question: string }
  | { type: "sources"; passages: SourcePassage[] }
  | { type: "token"; text: string }
  | { type: "citations"; report: CitationReport }
  | { type: "tool_call"; step: ToolStep }
  | { type: "tool_result"; name: string; summary: string; isError: boolean }
  | { type: "done"; cached: boolean }
  | { type: "error"; error: StreamError };

function reducer(state: AnswerState, action: Action): AnswerState {
  switch (action.type) {
    case "start":
      return { ...INITIAL, status: "streaming", question: action.question };
    case "sources":
      return { ...state, sources: action.passages };
    case "token":
      return { ...state, answer: state.answer + action.text };
    case "citations":
      return { ...state, citations: action.report };
    case "tool_call":
      return { ...state, steps: [...state.steps, action.step] };
    case "tool_result": {
      const steps = [...state.steps];
      const index = steps.findLastIndex((s) => s.name === action.name && s.summary === undefined);
      if (index !== -1) {
        steps[index] = { ...steps[index], summary: action.summary, isError: action.isError };
      }
      return { ...state, steps };
    }
    case "done":
      return { ...state, status: "done", cached: action.cached };
    case "error":
      return { ...state, status: "error", error: action.error };
  }
}

interface Options {
  onQuotaExceeded?: () => void;
}

async function errorFromResponse(response: Response): Promise<StreamError> {
  let detail = "Something went wrong. Please try again.";
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    // keep the generic message
  }
  if (response.status === 429) {
    const retryAfter = Number(response.headers.get("retry-after"));
    return {
      code: "rate_limited",
      message: detail,
      retryAfterSeconds: Number.isFinite(retryAfter) && retryAfter > 0 ? retryAfter : undefined,
    };
  }
  const code: ErrorCode = response.status >= 500 ? "unavailable" : "internal";
  return { code, message: detail };
}

/** Runs one question against /api/chat or /api/agent and folds the events into state. */
export function useAnswerStream(mode: Mode, { onQuotaExceeded }: Options = {}) {
  const [state, dispatch] = useReducer(reducer, INITIAL);
  const controller = useRef<AbortController | null>(null);

  const ask = useCallback(
    async (question: string) => {
      controller.current?.abort();
      const abort = new AbortController();
      controller.current = abort;
      dispatch({ type: "start", question });
      try {
        const response = await fetch(`/api/${mode}`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ question }),
          signal: abort.signal,
        });
        if (!response.ok || !response.body) {
          dispatch({ type: "error", error: await errorFromResponse(response) });
          return;
        }
        for await (const { event, data } of readSSE(response.body)) {
          const payload = data as Record<string, unknown>;
          switch (event) {
            case "sources":
              dispatch({ type: "sources", passages: payload.passages as SourcePassage[] });
              break;
            case "token":
              dispatch({ type: "token", text: String(payload.text ?? "") });
              break;
            case "citations":
              dispatch({ type: "citations", report: payload as unknown as CitationReport });
              break;
            case "tool_call":
              dispatch({
                type: "tool_call",
                step: {
                  name: String(payload.name),
                  arguments: (payload.arguments ?? {}) as Record<string, unknown>,
                },
              });
              break;
            case "tool_result":
              dispatch({
                type: "tool_result",
                name: String(payload.name),
                summary: String(payload.summary ?? ""),
                isError: Boolean(payload.is_error),
              });
              break;
            case "done":
              dispatch({ type: "done", cached: payload.cached === true });
              break;
            case "error": {
              const code = String(payload.code) as ErrorCode;
              if (code === "quota_exceeded") onQuotaExceeded?.();
              dispatch({ type: "error", error: { code, message: String(payload.message ?? "") } });
              break;
            }
          }
        }
      } catch (error) {
        if (abort.signal.aborted) return;
        dispatch({
          type: "error",
          error: {
            code: "unavailable",
            message:
              error instanceof Error && error.message
                ? "The connection was interrupted. Please try again."
                : "Something went wrong. Please try again.",
          },
        });
      }
    },
    [mode, onQuotaExceeded],
  );

  return { state, ask };
}
