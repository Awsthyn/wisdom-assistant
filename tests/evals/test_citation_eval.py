"""Citation eval: share of /chat citations that survive post-generation verification."""

from collections.abc import Callable

import pytest

from app.core.config import Settings
from app.dependencies import AppResources
from app.main import create_app
from evals.citations import (
    CITATION_THRESHOLD,
    format_citation_table,
    run_citations,
    summarize_citations,
)
from evals.dataset import load_cases
from evals.results import save_citations

pytestmark = pytest.mark.eval


async def test_citations_are_valid(real_settings: Settings, show: Callable[[str], None]) -> None:
    """Protects grounded answers; rejects fewer than 95 % of real /chat citations being valid."""
    cases = [case for case in load_cases() if case.citations]
    # The eval is one client asking 8 questions; the demo's per-IP limit does not apply.
    app = create_app(real_settings.model_copy(update={"rate_limit_per_hour": 1000}))
    resources: AppResources = app.state.resources
    llm = resources.llm()
    try:
        results = await run_citations(app, cases)
    finally:
        await resources.aclose()

    summary = summarize_citations(results)
    save_citations(results, llm.name, llm.chat_model)
    show(
        f"{format_citation_table(results)}\n\n"
        f"valid citations = {summary.valid}/{summary.total} = {summary.valid_ratio:.1%}   "
        f"(threshold >= {CITATION_THRESHOLD:.0%}); answered {summary.answered}/{summary.questions}"
    )
    assert summary.answered == summary.questions, "some questions got no answer"
    assert summary.valid_ratio >= CITATION_THRESHOLD
