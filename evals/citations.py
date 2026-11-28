"""Run the citation eval: real /chat answers, share of citations that survive verification.

The questions go through the app in process (same pipeline, cache and checks as
production). Answers are cached, so a second run costs no LLM calls.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import FastAPI

from evals.dataset import EvalCase

CITATION_THRESHOLD = 0.95


@dataclass(frozen=True, slots=True)
class CitationResult:
    id: str
    question: str
    valid: tuple[str, ...]
    discarded: tuple[str, ...]  # "reference (reason)"
    cached: bool
    error: str | None  # error code when the chat did not answer

    @property
    def total(self) -> int:
        return len(self.valid) + len(self.discarded)


@dataclass(frozen=True, slots=True)
class CitationSummary:
    valid: int
    total: int
    answered: int
    questions: int

    @property
    def valid_ratio(self) -> float:
        return self.valid / self.total if self.total else 0.0


def parse_sse(body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields and "data" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def result_from_events(
    case: EvalCase, events: Sequence[tuple[str, dict[str, Any]]]
) -> CitationResult:
    by_name = dict(events)
    citations = by_name.get("citations", {"valid": [], "discarded": []})
    error = by_name.get("error")
    return CitationResult(
        id=case.id,
        question=case.question,
        valid=tuple(c["reference"] for c in citations["valid"]),
        discarded=tuple(f"{c['reference']} ({c['reason']})" for c in citations["discarded"]),
        cached=bool(by_name.get("done", {}).get("cached", False)),
        error=None if error is None else str(error["code"]),
    )


async def run_citations(app: FastAPI, cases: Sequence[EvalCase]) -> list[CitationResult]:
    transport = httpx.ASGITransport(app=app)
    results: list[CitationResult] = []
    async with httpx.AsyncClient(
        transport=transport, base_url="http://eval", timeout=180
    ) as client:
        for case in cases:
            response = await client.post("/api/v1/chat", json={"question": case.question})
            response.raise_for_status()
            results.append(result_from_events(case, parse_sse(response.text)))
    return results


def summarize_citations(results: Sequence[CitationResult]) -> CitationSummary:
    return CitationSummary(
        valid=sum(len(r.valid) for r in results),
        total=sum(r.total for r in results),
        answered=sum(r.error is None for r in results),
        questions=len(results),
    )


def format_citation_table(results: Sequence[CitationResult]) -> str:
    header = f"{'id':<22} {'valid':>5} {'total':>5} {'cached':<6}  discarded / error"
    rows = [header, "-" * len(header)]
    for r in results:
        detail = r.error or ", ".join(r.discarded) or "-"
        rows.append(f"{r.id:<22} {len(r.valid):>5} {r.total:>5} {r.cached!s:<6}  {detail}")
    return "\n".join(rows)
