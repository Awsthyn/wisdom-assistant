"use client";

import { Children, createContext, Fragment, type ReactNode, useContext } from "react";
import Markdown, { type Components } from "react-markdown";

import { CitationMark } from "@/components/answer/citation-mark";
import { segmentText } from "@/lib/citations";
import type { CitationReport, SourcePassage } from "@/lib/types";

interface CitationContextValue {
  report: CitationReport | null;
  sources: SourcePassage[];
}

const CitationContext = createContext<CitationContextValue>({ report: null, sources: [] });

function WithCitations({ children }: { children: ReactNode }) {
  const { report, sources } = useContext(CitationContext);
  return Children.map(children, (child) => {
    if (typeof child !== "string") return child;
    return segmentText(child, report).map((segment, i) => {
      if (segment.kind === "text") return <Fragment key={i}>{segment.text}</Fragment>;
      return (
        <span key={i} className="whitespace-nowrap">
          [
          {segment.parts.map((part, j) => (
            <Fragment key={j}>
              {j > 0 ? "; " : null}
              {part.match ? (
                <CitationMark text={part.text} match={part.match} sources={sources} />
              ) : (
                part.text
              )}
            </Fragment>
          ))}
          ]
        </span>
      );
    });
  });
}

const components: Components = {
  p: ({ children }) => (
    <p>
      <WithCitations>{children}</WithCitations>
    </p>
  ),
  li: ({ children }) => (
    <li>
      <WithCitations>{children}</WithCitations>
    </li>
  ),
  strong: ({ children }) => (
    <strong>
      <WithCitations>{children}</WithCitations>
    </strong>
  ),
  em: ({ children }) => (
    <em>
      <WithCitations>{children}</WithCitations>
    </em>
  ),
  // The model writes plain prose; links and images in its output are not rendered.
  a: ({ children }) => <>{children}</>,
  img: () => null,
};

interface Props {
  text: string;
  citations: CitationReport | null;
  sources?: SourcePassage[];
}

/**
 * The answer as Markdown. While it streams, citations are plain text; once the
 * `citations` event arrives they become links (valid) or struck-out text (discarded).
 */
export function AnswerText({ text, citations, sources = [] }: Props) {
  return (
    <CitationContext.Provider value={{ report: citations, sources }}>
      <div className="answer-prose font-serif text-[1.075rem] leading-8">
        <Markdown components={components}>{text}</Markdown>
      </div>
    </CitationContext.Provider>
  );
}
