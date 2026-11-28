"use client";

import { ExternalLink, Loader2, Search } from "lucide-react";
import { type FormEvent, useEffect, useState } from "react";

import { OutsideCorpusBadge } from "@/components/outside-corpus-badge";
import { StreamErrorNotice } from "@/components/status-banners";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import type { CorpusBook, SearchResponse, StreamError } from "@/lib/types";

const ALL_BOOKS = "all";

export function SearchView() {
  const [query, setQuery] = useState("");
  const [book, setBook] = useState(ALL_BOOKS);
  const [books, setBooks] = useState<CorpusBook[]>([]);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [error, setError] = useState<StreamError | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    let cancelled = false;
    fetch("/api/corpus")
      .then((response) => (response.ok ? response.json() : { books: [] }))
      .then((body: { books?: CorpusBook[] }) => {
        if (!cancelled) setBooks(body.books ?? []);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, []);

  async function onSubmit(event: FormEvent<HTMLFormElement>): Promise<void> {
    event.preventDefault();
    const q = query.trim();
    if (q.length < 3) return;
    setLoading(true);
    setError(null);
    const params = new URLSearchParams({ q, k: "10" });
    if (book !== ALL_BOOKS) params.set("book", book);
    try {
      const response = await fetch(`/api/search?${params.toString()}`);
      const body = (await response.json()) as SearchResponse & { detail?: unknown };
      if (!response.ok) {
        const detail = typeof body.detail === "string" ? body.detail : "Search failed.";
        setResult(null);
        setError({ code: response.status >= 500 ? "unavailable" : "internal", message: detail });
      } else {
        setResult(body);
      }
    } catch {
      setError({ code: "unavailable", message: "The search could not reach the server." });
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <form onSubmit={(event) => void onSubmit(event)} className="flex flex-col gap-2 sm:flex-row">
        <label htmlFor="search-query" className="sr-only">
          Search
        </label>
        <Input
          id="search-query"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          maxLength={300}
          placeholder='A theme, a phrase, or a reference like "Psalm 23"'
          className="h-11 flex-1 bg-card text-base"
        />
        <Select value={book} onValueChange={setBook}>
          <SelectTrigger className="h-11! w-full bg-card sm:w-48" aria-label="Book">
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            <SelectItem value={ALL_BOOKS}>All five books</SelectItem>
            {books.map((b) => (
              <SelectItem key={b.osis} value={b.osis}>
                {b.name}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <Button type="submit" className="h-11" disabled={loading || query.trim().length < 3}>
          {loading ? <Loader2 className="animate-spin" /> : <Search />}
          Search
        </Button>
      </form>
      <p className="mt-2 text-sm text-muted-foreground">
        Searches by meaning across the five books. Exact references work for the whole Bible.
      </p>

      {error ? (
        <div className="mt-6">
          <StreamErrorNotice error={error} />
        </div>
      ) : null}

      {result ? (
        <section className="mt-8" aria-label="Search results">
          <p className="mb-4 text-sm text-muted-foreground">
            {result.results.length} {result.mode === "reference" ? "exact match" : "passages"}
            {result.results.length === 1 ? "" : result.mode === "reference" ? "es" : ""} for “
            {result.query}”
          </p>
          <ol className="space-y-4">
            {result.results.map((r) => (
              <li key={`${r.book}-${r.chapter}-${r.start_verse}`} className="rounded-xl border bg-card p-4">
                <div className="mb-2 flex flex-wrap items-center gap-2">
                  <a
                    href={r.url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 font-semibold hover:underline"
                  >
                    {r.reference}
                    <ExternalLink className="size-3 opacity-60" aria-hidden />
                  </a>
                  {!r.in_corpus ? <OutsideCorpusBadge /> : null}
                  {r.score !== null ? (
                    <span className="ml-auto text-xs text-muted-foreground tabular-nums">
                      similarity {r.score.toFixed(2)}
                    </span>
                  ) : null}
                </div>
                <p className="font-serif text-[1.05rem] leading-8">{r.text}</p>
              </li>
            ))}
          </ol>
        </section>
      ) : null}
    </div>
  );
}
