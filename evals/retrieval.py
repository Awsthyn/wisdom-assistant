"""Run the retrieval eval: semantic search for every question in the set."""

from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.llm import Embedder
from app.services.search import semantic_hits
from evals.dataset import EvalCase
from evals.metrics import CaseResult, RetrievedPassage, score_case

K = 5
RECALL_THRESHOLD = 0.85


async def run_retrieval(
    sessions: async_sessionmaker[AsyncSession],
    embedder: Embedder,
    cases: Sequence[EvalCase],
    k: int = K,
) -> list[CaseResult]:
    """One query embedding per question (none when it is already cached)."""
    results: list[CaseResult] = []
    for case in cases:
        async with sessions() as session:
            hits = await semantic_hits(session, embedder, case.question, k)
        passages = [
            RetrievedPassage(
                reference=hit.reference,
                osis_code=hit.book.osis_code,
                chapter=hit.chapter,
                start_verse=hit.start_verse,
                end_verse=hit.end_verse,
                score=hit.score,
            )
            for hit in hits
        ]
        results.append(score_case(case.id, case.question, case.expected, passages, k))
    return results
