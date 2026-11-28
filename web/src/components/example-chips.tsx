"use client";

import { Zap } from "lucide-react";
import { useEffect, useState } from "react";

/** The curated questions from /examples; their answers are cached, so they are instant. */
export function ExampleChips({
  onPick,
  disabled,
}: {
  onPick: (question: string) => void;
  disabled?: boolean;
}) {
  const [questions, setQuestions] = useState<string[]>([]);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/examples")
      .then((response) => (response.ok ? response.json() : { questions: [] }))
      .then((body: { questions?: string[] }) => {
        if (!cancelled) setQuestions(body.questions ?? []);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  if (questions.length === 0) return null;
  return (
    <div className="mt-3 flex flex-wrap gap-2" aria-label="Example questions">
      {questions.map((question) => (
        <button
          key={question}
          type="button"
          disabled={disabled}
          onClick={() => onPick(question)}
          className="group inline-flex items-center gap-1.5 rounded-full border bg-card px-3 py-1.5 text-left text-sm transition-colors hover:bg-accent disabled:opacity-50"
        >
          <span>{question}</span>
          <span className="inline-flex items-center gap-0.5 rounded-full bg-emerald-100 px-1.5 text-[0.65rem] font-semibold tracking-wide text-emerald-800 uppercase dark:bg-emerald-950 dark:text-emerald-300">
            <Zap className="size-2.5" aria-hidden />
            instant
          </span>
        </button>
      ))}
    </div>
  );
}
