import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { AnswerText } from "@/components/answer/answer-text";
import { TooltipProvider } from "@/components/ui/tooltip";
import type { CitationReport, SourcePassage } from "@/lib/types";

const SOURCES: SourcePassage[] = [
  {
    id: 1,
    reference: "Proverbs 19:15-19",
    book: "Prov",
    chapter: 19,
    start_verse: 15,
    end_verse: 19,
    text: "[17] He who has pity on the poor lends to the LORD.",
    url: "https://ebible.org/engwebp/PRO19.htm",
    score: 0.8,
  },
];

function renderAnswer(text: string, citations: CitationReport | null) {
  return render(
    <TooltipProvider>
      <AnswerText text={text} citations={citations} sources={SOURCES} />
    </TooltipProvider>,
  );
}

describe("AnswerText citations", () => {
  // Protects verified citations; rejects a valid citation that is not a link to its chapter.
  it("renders a valid citation as a link to the verse's chapter", () => {
    renderAnswer("Pity the poor [Proverbs 19:17].", {
      valid: [
        {
          cited: "Proverbs 19:17",
          reference: "Proverbs 19:17",
          book: "Prov",
          url: "https://ebible.org/engwebp/PRO19.htm",
          reason: null,
        },
      ],
      discarded: [],
    });

    const link = screen.getByRole("link", { name: "Proverbs 19:17" });
    expect(link).toHaveAttribute("href", "https://ebible.org/engwebp/PRO19.htm");
    expect(link).toHaveAttribute("data-citation", "valid");
  });

  // Protects post-generation verification in the UI; rejects showing an invented citation as valid.
  it("strikes out a discarded citation and explains why", () => {
    const { container } = renderAnswer("Be generous [Proverbs 22:9].", {
      valid: [],
      discarded: [
        {
          cited: "Proverbs 22:9",
          reference: "Proverbs 22:9",
          book: "Prov",
          url: "https://ebible.org/engwebp/PRO22.htm",
          reason: "not in the retrieved passages",
        },
      ],
    });

    const struck = container.querySelector("s[data-citation='discarded']");
    expect(struck).toHaveTextContent("Proverbs 22:9");
    expect(struck).toHaveAttribute(
      "aria-label",
      "Proverbs 22:9: not found in retrieved passages",
    );
    expect(screen.queryByRole("link")).not.toBeInTheDocument();
  });

  // Protects the corpus boundary; rejects an outside-corpus text without its cross-reference badge.
  it("marks an outside-corpus citation with the cross reference badge", () => {
    renderAnswer("The image returns in [John 10:11].", {
      valid: [
        {
          cited: "John 10:11",
          reference: "John 10:11",
          book: "John",
          url: "https://ebible.org/engwebp/JHN10.htm",
          reason: null,
          outside_corpus: true,
        },
      ],
      discarded: [],
    });

    expect(screen.getByRole("link", { name: "John 10:11" })).toBeInTheDocument();
    expect(screen.getByText("cross reference · outside the wisdom corpus")).toBeInTheDocument();
  });

  // Protects corpus citations; rejects the outside-corpus badge on a wisdom-book verse.
  it("does not badge citations from the wisdom books", () => {
    renderAnswer("Pity the poor [Proverbs 19:17].", {
      valid: [
        {
          cited: "Proverbs 19:17",
          reference: "Proverbs 19:17",
          book: "Prov",
          url: "https://ebible.org/engwebp/PRO19.htm",
          reason: null,
          outside_corpus: false,
        },
      ],
      discarded: [],
    });

    expect(screen.queryByText(/outside the wisdom corpus/)).not.toBeInTheDocument();
  });
});
