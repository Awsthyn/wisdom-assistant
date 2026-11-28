"""Retrieval metrics: recall@k and MRR, with overlap-based matching.

A passage matches an expected reference when they share at least one verse
(passages are 5-verse windows, so an exact span match would be meaningless).
Per question, recall is the fraction of its expected references found in the
top k; the reciprocal rank uses the first passage that matches any of them.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from app.core.references import Reference

_END_OF_CHAPTER = 10_000


@dataclass(frozen=True, slots=True)
class RetrievedPassage:
    reference: str
    osis_code: str
    chapter: int
    start_verse: int
    end_verse: int
    score: float | None = None


def overlaps(expected: Reference, passage: RetrievedPassage) -> bool:
    if passage.osis_code != expected.book.osis_code:
        return False
    end_verse = _END_OF_CHAPTER if expected.end_verse is None else expected.end_verse
    start = (expected.start_chapter, expected.start_verse)
    end = (expected.end_chapter, end_verse)
    return (passage.chapter, passage.start_verse) <= end and (
        passage.chapter,
        passage.end_verse,
    ) >= start


@dataclass(frozen=True, slots=True)
class CaseResult:
    id: str
    question: str
    expected: tuple[str, ...]
    ranks: tuple[int | None, ...]  # 1-based rank of the first match per expected reference
    retrieved: tuple[str, ...]

    @property
    def recall(self) -> float:
        return sum(rank is not None for rank in self.ranks) / len(self.ranks)

    @property
    def first_rank(self) -> int | None:
        found = [rank for rank in self.ranks if rank is not None]
        return min(found) if found else None

    @property
    def reciprocal_rank(self) -> float:
        rank = self.first_rank
        return 0.0 if rank is None else 1 / rank

    @property
    def status(self) -> str:
        if self.recall == 1:
            return "hit"
        return "partial" if self.recall > 0 else "miss"


def score_case(
    case_id: str,
    question: str,
    expected: Sequence[Reference],
    passages: Sequence[RetrievedPassage],
    k: int,
) -> CaseResult:
    top = passages[:k]
    ranks = tuple(
        next((n for n, passage in enumerate(top, start=1) if overlaps(ref, passage)), None)
        for ref in expected
    )
    return CaseResult(
        id=case_id,
        question=question,
        expected=tuple(ref.label for ref in expected),
        ranks=ranks,
        retrieved=tuple(passage.reference for passage in top),
    )


@dataclass(frozen=True, slots=True)
class RetrievalSummary:
    recall_at_k: float
    mrr: float
    questions: int


def summarize(results: Sequence[CaseResult]) -> RetrievalSummary:
    count = len(results)
    return RetrievalSummary(
        recall_at_k=sum(r.recall for r in results) / count,
        mrr=sum(r.reciprocal_rank for r in results) / count,
        questions=count,
    )


def format_table(results: Sequence[CaseResult]) -> str:
    """Plain-text table: one row per question with hit/miss and match positions."""
    header = f"{'id':<22} {'result':<8} {'rank':>4}  expected -> positions"
    rows = [header, "-" * len(header)]
    for r in results:
        positions = ", ".join(
            f"{label} @ {rank if rank is not None else '-'}"
            for label, rank in zip(r.expected, r.ranks, strict=True)
        )
        rank = str(r.first_rank) if r.first_rank is not None else "-"
        rows.append(f"{r.id:<22} {r.status:<8} {rank:>4}  {positions}")
    return "\n".join(rows)
