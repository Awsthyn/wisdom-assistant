import { ExternalLink } from "lucide-react";

import { OutsideCorpusBadge } from "@/components/outside-corpus-badge";
import type { Citation, SourcePassage } from "@/lib/types";

function Heading({ children }: { children: React.ReactNode }) {
  return (
    <h2 className="mb-3 text-xs font-semibold tracking-wider text-muted-foreground uppercase">
      {children}
    </h2>
  );
}

/** Retrieved passages for Ask: the texts the answer may draw on, best first. */
export function SourcesPanel({ passages }: { passages: SourcePassage[] }) {
  if (passages.length === 0) return null;
  return (
    <section aria-label="Source passages">
      <Heading>Source passages</Heading>
      <ol className="space-y-3">
        {passages.map((p) => (
          <li key={p.id} className="rounded-lg border bg-card p-3">
            <div className="mb-1 flex items-baseline justify-between gap-2">
              <a
                href={p.url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-sm font-semibold hover:underline"
              >
                {p.reference}
                <ExternalLink className="size-3 opacity-60" aria-hidden />
              </a>
              {p.score !== null ? (
                <span className="text-xs text-muted-foreground tabular-nums">
                  {p.score.toFixed(2)}
                </span>
              ) : null}
            </div>
            <p className="font-serif text-[0.95rem] leading-relaxed text-foreground/85">{p.text}</p>
          </li>
        ))}
      </ol>
    </section>
  );
}

/** For Deep study: the verses the answer cites (the agent's texts arrive through tools). */
export function CitedVersesPanel({ citations }: { citations: Citation[] }) {
  if (citations.length === 0) return null;
  const unique = [...new Map(citations.map((c) => [c.reference, c])).values()];
  return (
    <section aria-label="Cited verses">
      <Heading>Cited verses</Heading>
      <ul className="space-y-2">
        {unique.map((c) => (
          <li key={c.reference} className="rounded-lg border bg-card p-3 text-sm">
            <a
              href={c.url ?? undefined}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 font-semibold hover:underline"
            >
              {c.reference}
              <ExternalLink className="size-3 opacity-60" aria-hidden />
            </a>
            {c.outside_corpus ? <OutsideCorpusBadge className="mt-1 flex w-fit" /> : null}
          </li>
        ))}
      </ul>
    </section>
  );
}
