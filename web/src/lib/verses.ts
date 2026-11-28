/** Verse text for citation tooltips: from the retrieved passages, or looked up once. */

import type { Citation, SearchResponse, SourcePassage } from "@/lib/types";

const REFERENCE_RE = /\s(\d+):(\d+)(?:-(\d+))?$/;
const VERSE_MARK_RE = /\[(\d+)\]\s*/g;

/** `{verse: text}` for a passage text written as `[5] ... [6] ...`. */
export function splitVerses(text: string): Map<number, string> {
  const verses = new Map<number, string>();
  const marks = [...text.matchAll(VERSE_MARK_RE)];
  marks.forEach((mark, i) => {
    const start = mark.index + mark[0].length;
    const end = i + 1 < marks.length ? marks[i + 1].index : text.length;
    verses.set(Number(mark[1]), text.slice(start, end).trim());
  });
  return verses;
}

/** The cited verses' text, if the retrieved passages contain all of them. */
export function textFromSources(citation: Citation, sources: SourcePassage[]): string | null {
  const match = REFERENCE_RE.exec(citation.reference);
  if (!match || !citation.book) return null;
  const chapter = Number(match[1]);
  const first = Number(match[2]);
  const last = match[3] ? Number(match[3]) : first;
  const found: string[] = [];
  for (let verse = first; verse <= last; verse++) {
    const passage = sources.find(
      (p) =>
        p.book === citation.book &&
        p.chapter === chapter &&
        p.start_verse <= verse &&
        verse <= p.end_verse,
    );
    const text = passage ? splitVerses(passage.text).get(verse) : undefined;
    if (!text) return null;
    found.push(first === last ? text : `[${verse}] ${text}`);
  }
  return found.join(" ");
}

const lookups = new Map<string, Promise<string | null>>();

/** Exact-reference search (no embedding, no LLM), cached per reference. */
export function lookupVerse(reference: string): Promise<string | null> {
  let pending = lookups.get(reference);
  if (!pending) {
    pending = fetch(`/api/search?q=${encodeURIComponent(reference)}`)
      .then(async (response) => {
        if (!response.ok) return null;
        const body = (await response.json()) as SearchResponse;
        return body.results.map((r) => r.text).join(" ") || null;
      })
      .catch(() => null);
    lookups.set(reference, pending);
  }
  return pending;
}
