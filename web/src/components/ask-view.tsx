"use client";

import { ArrowUp, Loader2, Zap } from "lucide-react";
import { type FormEvent, useState } from "react";

import { AnswerText } from "@/components/answer/answer-text";
import { ExampleChips } from "@/components/example-chips";
import { CitedVersesPanel, SourcesPanel } from "@/components/sources-panel";
import { StreamErrorNotice } from "@/components/status-banners";
import { ToolTimeline } from "@/components/tool-timeline";
import { Button } from "@/components/ui/button";
import { useAnswerStream } from "@/hooks/use-answer-stream";
import type { Mode } from "@/lib/types";

const COPY: Record<Mode, { placeholder: string; hint: string }> = {
  chat: {
    placeholder: "Ask about wisdom, suffering, justice, love…",
    hint: "Answers come only from passages retrieved from the five books, with every verse cited.",
  },
  agent: {
    placeholder: "Ask a question worth researching…",
    hint: "The assistant searches, looks up verses and follows cross references before answering. Slower, deeper.",
  },
};

export function AskView({ mode, onQuotaExceeded }: { mode: Mode; onQuotaExceeded: () => void }) {
  const { state, ask } = useAnswerStream(mode, { onQuotaExceeded });
  const [question, setQuestion] = useState("");
  const busy = state.status === "streaming";

  function submit(text: string): void {
    const trimmed = text.trim();
    if (trimmed.length < 3 || busy) return;
    setQuestion(trimmed);
    void ask(trimmed);
  }

  function onSubmit(event: FormEvent<HTMLFormElement>): void {
    event.preventDefault();
    submit(question);
  }

  const hasAnswer = state.answer.length > 0;
  const aside =
    mode === "chat" ? (
      <SourcesPanel passages={state.sources} />
    ) : (
      <CitedVersesPanel citations={state.citations?.valid ?? []} />
    );

  return (
    <div>
      <form onSubmit={onSubmit} className="relative">
        <label htmlFor={`question-${mode}`} className="sr-only">
          Your question
        </label>
        <textarea
          id={`question-${mode}`}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === "Enter" && !event.shiftKey) {
              event.preventDefault();
              submit(question);
            }
          }}
          rows={2}
          maxLength={500}
          placeholder={COPY[mode].placeholder}
          className="w-full resize-none rounded-xl border bg-card px-4 py-3 pr-14 text-base shadow-xs outline-none placeholder:text-muted-foreground focus-visible:ring-2 focus-visible:ring-ring/40"
        />
        <Button
          type="submit"
          size="icon"
          disabled={busy || question.trim().length < 3}
          aria-label="Ask"
          className="absolute right-3 bottom-4 rounded-full"
        >
          {busy ? <Loader2 className="animate-spin" /> : <ArrowUp />}
        </Button>
      </form>
      <p className="mt-2 text-sm text-muted-foreground">{COPY[mode].hint}</p>
      {mode === "chat" ? <ExampleChips onPick={submit} disabled={busy} /> : null}

      {state.status !== "idle" ? (
        <div className="mt-8 grid gap-8 lg:grid-cols-[minmax(0,1fr)_20rem]">
          <article aria-live="polite" aria-busy={busy}>
            <h2 className="mb-4 font-serif text-xl font-semibold">{state.question}</h2>
            {mode === "agent" ? <ToolTimeline steps={state.steps} running={busy} /> : null}
            {hasAnswer ? (
              <AnswerText text={state.answer} citations={state.citations} sources={state.sources} />
            ) : busy && mode === "chat" ? (
              <p className="flex items-center gap-2 text-sm text-muted-foreground">
                <Loader2 className="size-4 animate-spin" /> Reading the wisdom books…
              </p>
            ) : null}
            {state.status === "done" && state.cached ? (
              <p className="mt-4 inline-flex items-center gap-1 text-xs text-muted-foreground">
                <Zap className="size-3" aria-hidden /> Instant answer from the cache
              </p>
            ) : null}
            {state.error ? (
              <div className="mt-4">
                <StreamErrorNotice error={state.error} />
              </div>
            ) : null}
          </article>
          <aside>{aside}</aside>
        </div>
      ) : null}
    </div>
  );
}
