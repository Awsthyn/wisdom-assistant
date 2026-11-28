"use client";

import { useState } from "react";

import { OutsideCorpusBadge } from "@/components/outside-corpus-badge";
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { type CitationMatch, discardedLabel } from "@/lib/citations";
import type { SourcePassage } from "@/lib/types";
import { lookupVerse, textFromSources } from "@/lib/verses";

interface Props {
  text: string;
  match: CitationMatch;
  sources: SourcePassage[];
}

/** One citation: a link with the verse text in a tooltip, or struck out if discarded. */
export function CitationMark({ text, match, sources }: Props) {
  const { citation, status } = match;
  const [looked, setLooked] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  if (status === "discarded") {
    const label = discardedLabel(citation.reason);
    return (
      <Tooltip>
        <TooltipTrigger asChild>
          <s
            data-citation="discarded"
            aria-label={`${text}: ${label}`}
            tabIndex={0}
            className="cursor-help text-muted-foreground decoration-destructive/70"
          >
            {text}
          </s>
        </TooltipTrigger>
        <TooltipContent>{label}</TooltipContent>
      </Tooltip>
    );
  }

  const fromSources = textFromSources(citation, sources);
  const verse = fromSources ?? looked;

  function load(open: boolean): void {
    if (!open || fromSources || looked || loading) return;
    setLoading(true);
    void lookupVerse(citation.reference).then((found) => {
      setLooked(found ?? "Open the chapter to read this verse.");
      setLoading(false);
    });
  }

  return (
    <>
      <Tooltip onOpenChange={load}>
        <TooltipTrigger asChild>
          <a
            data-citation="valid"
            href={citation.url ?? undefined}
            target="_blank"
            rel="noreferrer"
            className="font-sans text-[0.92em] font-medium text-primary underline decoration-primary/30 underline-offset-2 hover:decoration-primary"
          >
            {text}
          </a>
        </TooltipTrigger>
        <TooltipContent className="max-w-sm font-serif text-sm leading-relaxed">
          <p className="mb-1 font-sans text-xs font-semibold">{citation.reference}</p>
          {verse ?? (loading ? "Loading…" : "Open the chapter to read this verse.")}
        </TooltipContent>
      </Tooltip>
      {citation.outside_corpus ? <OutsideCorpusBadge className="ml-1 align-middle" /> : null}
    </>
  );
}
