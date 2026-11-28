import { describe, expect, it } from "vitest";

import { segmentText, splitParts } from "@/lib/citations";
import type { CitationReport } from "@/lib/types";

describe("splitParts (mirrors the API's _parts)", () => {
  // Protects matching parts to the API's `cited` field; rejects losing the carried book/chapter.
  it.each([
    ["Proverbs 3:5", ["Proverbs 3:5"]],
    ["Prov 3:5; 22:9", ["Prov 3:5", "Prov 22:9"]],
    ["Proverbs 14:31, Proverbs 14:21", ["Proverbs 14:31", "Proverbs 14:21"]],
    ["Prov 3:5, 7", ["Prov 3:5", "Prov 3:7"]],
    ["Song of Songs 8:6-7", ["Song of Songs 8:6-7"]],
  ])("splits %s", (bracket, expected) => {
    expect(splitParts(bracket)).toEqual(expected);
  });
});

describe("segmentText", () => {
  const report: CitationReport = {
    valid: [
      { cited: "Prov 3:5", reference: "Proverbs 3:5", book: "Prov", url: "u", reason: null },
    ],
    discarded: [],
  };

  // Protects plain text during streaming; rejects linking before citations are verified.
  it("leaves everything as text until the citations event arrives", () => {
    expect(segmentText("Trust [Prov 3:5].", null)).toEqual([
      { kind: "text", text: "Trust [Prov 3:5]." },
    ]);
  });

  // Protects non-citation brackets; rejects turning "[note]" into a broken citation.
  it("keeps brackets with no reported citation as text", () => {
    const segments = segmentText("Trust [Prov 3:5] [note].", report);
    expect(segments.map((s) => s.kind)).toEqual(["text", "citations", "text"]);
    expect(segments[2]).toEqual({ kind: "text", text: " [note]." });
  });
});
