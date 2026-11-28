"""Eval results saved as JSON in evals/results/ (read by `evals.report`, uploaded by CI)."""

import json
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.citations import CITATION_THRESHOLD, CitationResult, summarize_citations
from evals.metrics import CaseResult, summarize
from evals.retrieval import RECALL_THRESHOLD, K

RESULTS_DIR = Path(__file__).with_name("results")
RETRIEVAL_FILE = RESULTS_DIR / "retrieval.json"
CITATIONS_FILE = RESULTS_DIR / "citations.json"


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def save_retrieval(
    results: Sequence[CaseResult], embed_model: str, path: Path = RETRIEVAL_FILE
) -> None:
    summary = summarize(results)
    _write(
        path,
        {
            "date": _now(),
            "embed_model": embed_model,
            "k": K,
            "recall_at_k": summary.recall_at_k,
            "mrr": summary.mrr,
            "threshold": RECALL_THRESHOLD,
            "questions": [
                {
                    "id": r.id,
                    "question": r.question,
                    "status": r.status,
                    "first_rank": r.first_rank,
                    "expected": list(r.expected),
                    "ranks": list(r.ranks),
                    "retrieved": list(r.retrieved),
                }
                for r in results
            ],
        },
    )


def save_citations(
    results: Sequence[CitationResult], provider: str, chat_model: str, path: Path = CITATIONS_FILE
) -> None:
    summary = summarize_citations(results)
    _write(
        path,
        {
            "date": _now(),
            "provider": provider,
            "chat_model": chat_model,
            "valid": summary.valid,
            "total": summary.total,
            "valid_ratio": summary.valid_ratio,
            "threshold": CITATION_THRESHOLD,
            "questions": [asdict(r) for r in results],
        },
    )


def load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data
