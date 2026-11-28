"""Retrieval eval: recall@5 and MRR of real semantic search over the curated set."""

from collections.abc import Callable

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.llm import build_embedder
from app.services.guard import CachedQueryEmbedder, DemoGuard
from evals.dataset import load_cases
from evals.metrics import format_table, summarize
from evals.results import save_retrieval
from evals.retrieval import RECALL_THRESHOLD, K, run_retrieval

pytestmark = pytest.mark.eval


async def test_retrieval_recall_at_5(
    real_settings: Settings,
    real_sessions: async_sessionmaker[AsyncSession],
    show: Callable[[str], None],
) -> None:
    """Protects retrieval quality; rejects recall@5 below 0.85 on the 20-question set."""
    guard = DemoGuard.from_settings(real_sessions, real_settings)
    embedder = CachedQueryEmbedder(build_embedder(real_settings), guard)

    results = await run_retrieval(real_sessions, embedder, load_cases())

    summary = summarize(results)
    save_retrieval(results, embedder.embed_model)
    show(
        f"{format_table(results)}\n\n"
        f"recall@{K} = {summary.recall_at_k:.3f}   MRR = {summary.mrr:.3f}   "
        f"(threshold recall@{K} >= {RECALL_THRESHOLD})"
    )
    assert summary.recall_at_k >= RECALL_THRESHOLD
