/**
 * Locating the model's `[Book C:V]` citations in the answer text.
 *
 * `splitParts` mirrors `_parts` in app/services/citations.py exactly, so each part
 * matches the `cited` field the API reports for it (grouped citations such as
 * `[Prov 3:5; 22:9]` carry the book and chapter over to the following parts).
 */

import type { Citation, CitationReport } from "@/lib/types";

const BRACKET_RE = /\[([^[\]\n]{2,120})\]/g;
const SEPARATOR_RE = /[;,]/;
const RANGE = String.raw`(?:\s*[-–]\s*[\d:.]+)?`;
const TRAILING_NUMBERS_RE = new RegExp(String.raw`\s*\d+(?:[:.]\d+)?${RANGE}\s*$`);
const CHAPTER_VERSE_RE = new RegExp(String.raw`^\d+[:.]\d+${RANGE}$`);
const VERSE_ONLY_RE = /^\d+(?:\s*[-–]\s*\d+)?$/;
const CHAPTER_RE = /(\d+)[:.]\d+/;

export function splitParts(bracket: string): string[] {
  const parts: string[] = [];
  let bookPrefix = "";
  let chapter: string | null = null;
  for (const raw of bracket.split(SEPARATOR_RE)) {
    let part = raw.trim();
    if (!part) continue;
    if (bookPrefix && CHAPTER_VERSE_RE.test(part)) {
      part = `${bookPrefix} ${part}`;
    } else if (bookPrefix && chapter && VERSE_ONLY_RE.test(part)) {
      part = `${bookPrefix} ${chapter}:${part}`;
    } else if (!/^\d/.test(part)) {
      bookPrefix = part.replace(TRAILING_NUMBERS_RE, "");
    }
    chapter = CHAPTER_RE.exec(part)?.[1] ?? null;
    parts.push(part);
  }
  return parts;
}

export type CitationStatus = "valid" | "discarded";

export interface CitationMatch {
  citation: Citation;
  status: CitationStatus;
}

export type Segment =
  | { kind: "text"; text: string }
  | { kind: "citations"; raw: string; parts: { text: string; match: CitationMatch | null }[] };

/** Text and bracket segments; brackets with no reported citation stay plain text. */
export function segmentText(text: string, report: CitationReport | null): Segment[] {
  if (!report) return [{ kind: "text", text }];
  const byCited = new Map<string, CitationMatch>();
  for (const citation of report.valid) byCited.set(citation.cited, { citation, status: "valid" });
  for (const citation of report.discarded) {
    byCited.set(citation.cited, { citation, status: "discarded" });
  }

  const segments: Segment[] = [];
  let last = 0;
  for (const match of text.matchAll(BRACKET_RE)) {
    const parts = splitParts(match[1]).map((part) => ({
      text: part,
      match: byCited.get(part) ?? null,
    }));
    if (!parts.some((part) => part.match)) continue;
    if (match.index > last) segments.push({ kind: "text", text: text.slice(last, match.index) });
    segments.push({ kind: "citations", raw: match[0], parts });
    last = match.index + match[0].length;
  }
  if (last < text.length) segments.push({ kind: "text", text: text.slice(last) });
  return segments;
}

/** Tooltip text for a discarded citation, from the API's reason. */
export function discardedLabel(reason: string | null): string {
  if (reason === "outside the corpus") return "outside the wisdom corpus";
  if (reason === "not a valid reference") return "not a valid reference";
  return "not found in retrieved passages";
}
