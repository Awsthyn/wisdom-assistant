/** Shapes of the wisdom-assistant API, as the browser receives them through /api/*. */

export type Mode = "chat" | "agent";

export interface SourcePassage {
  id: number;
  reference: string;
  book: string;
  chapter: number;
  start_verse: number;
  end_verse: number;
  text: string;
  url: string;
  score: number | null;
}

export interface Citation {
  cited: string;
  reference: string;
  book: string | null;
  url: string | null;
  reason: string | null;
  outside_corpus?: boolean;
}

export interface CitationReport {
  valid: Citation[];
  discarded: Citation[];
}

export interface ToolStep {
  name: string;
  arguments: Record<string, unknown>;
  summary?: string;
  isError?: boolean;
}

export type ErrorCode =
  | "quota_exceeded"
  | "no_results"
  | "internal"
  | "iteration_limit"
  | "rate_limited"
  | "unavailable";

export interface StreamError {
  code: ErrorCode;
  message: string;
  retryAfterSeconds?: number;
}

export interface SearchResult {
  reference: string;
  book: string;
  book_name: string;
  chapter: number;
  start_verse: number;
  end_verse: number;
  text: string;
  score: number | null;
  in_corpus: boolean;
  url: string;
}

export interface SearchResponse {
  query: string;
  mode: "semantic" | "reference";
  results: SearchResult[];
}

export interface Health {
  status: "ok";
  llm_quota?: "available" | "exhausted";
  llm_quota_resets_at?: string;
}

export interface CorpusBook {
  osis: string;
  name: string;
}
