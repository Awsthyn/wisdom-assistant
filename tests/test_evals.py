"""Eval machinery without any API: the set's rules, matching, metrics and the report."""

from collections import Counter
from typing import Any

import pytest

from app.core.corpus import CORPUS_BOOKS
from app.core.references import parse_reference
from evals.citations import result_from_events, summarize_citations
from evals.dataset import EvalCase, EvalSetError, load_cases, parse_cases
from evals.metrics import RetrievedPassage, overlaps, score_case, summarize
from evals.report import render


def _ref(text: str):
    reference = parse_reference(text)
    assert reference is not None
    return reference


def _passage(osis: str, chapter: int, start: int, end: int) -> RetrievedPassage:
    return RetrievedPassage(f"{osis} {chapter}:{start}-{end}", osis, chapter, start, end)


def test_eval_set_follows_its_rules() -> None:
    """Protects the set's coverage; rejects fewer than 20 questions or under 3 per book."""
    cases = load_cases()

    assert len(cases) == 20
    per_book = Counter(case.book for case in cases)
    assert set(per_book) == set(CORPUS_BOOKS)
    assert min(per_book.values()) >= 3
    assert all(1 <= len(case.expected) <= 3 for case in cases)
    assert sum(case.citations for case in cases) == 8


_INVALID_SETS: list[tuple[list[dict[str, Any]], str]] = [
    ([{"id": "a", "question": "q", "expected": ["John 3:16"]}], "outside the corpus"),
    ([{"id": "a", "question": "q", "expected": ["wisdom"]}], "is not a reference"),
    ([{"id": "a", "question": "q", "expected": []}], "1 to 3"),
    (
        [
            {"id": "a", "question": "q", "expected": ["Psalm 1"]},
            {"id": "a", "question": "r", "expected": ["Psalm 2"]},
        ],
        "unique",
    ),
]


@pytest.mark.parametrize(("questions", "error"), _INVALID_SETS)
def test_invalid_sets_are_rejected(questions: list[dict[str, Any]], error: str) -> None:
    """Protects the set from silent mistakes; rejects non-corpus, bad or duplicate entries."""
    with pytest.raises(EvalSetError, match=error):
        parse_cases({"questions": questions})


@pytest.mark.parametrize(
    ("reference", "passage", "expected"),
    [
        ("Proverbs 16:18", _passage("Prov", 16, 16, 20), True),  # inside a window
        ("Ecclesiastes 3:1-8", _passage("Eccl", 3, 7, 11), True),  # partial overlap
        ("Ecclesiastes 3:1-8", _passage("Eccl", 3, 9, 13), False),  # adjacent, no shared verse
        ("Ecclesiastes 3:1-8", _passage("Eccl", 4, 1, 5), False),  # next chapter
        ("Psalm 23", _passage("Ps", 23, 4, 6), True),  # whole chapter
        ("Psalm 23:1", _passage("Prov", 23, 1, 5), False),  # same numbers, other book
    ],
)
def test_overlap_matching(reference: str, passage: RetrievedPassage, expected: bool) -> None:
    """Protects hit detection; rejects counting adjacent windows or other books as hits."""
    assert overlaps(_ref(reference), passage) is expected


def test_recall_and_mrr() -> None:
    """Protects metric math; rejects recall ignoring partial hits or MRR using a later rank."""
    passages = [
        _passage("Song", 1, 1, 5),
        _passage("Song", 6, 4, 8),
        _passage("Song", 4, 1, 5),
        _passage("Song", 2, 1, 5),
        _passage("Song", 3, 1, 5),
        _passage("Song", 8, 6, 7),  # rank 6: outside the top 5
    ]
    both = score_case("a", "q", [_ref("Song 4:1-7"), _ref("Song 6:4-7")], passages, 5)
    one_of_two = score_case("b", "q", [_ref("Song 4:1-7"), _ref("Song 8:6-7")], passages, 5)
    none = score_case("c", "q", [_ref("Song 8:6-7")], passages, 5)

    assert (both.ranks, both.first_rank, both.status) == ((3, 2), 2, "hit")
    assert (one_of_two.recall, one_of_two.status) == (0.5, "partial")
    assert (none.recall, none.reciprocal_rank, none.status) == (0.0, 0.0, "miss")
    summary = summarize([both, one_of_two, none])
    assert summary.recall_at_k == pytest.approx(1.5 / 3)
    assert summary.mrr == pytest.approx((1 / 2 + 1 / 3 + 0) / 3)


def test_citation_results_from_sse_events() -> None:
    """Protects the citation ratio; rejects counting errors as answers or losing discards."""
    case = EvalCase("a", "q", (_ref("Psalm 23:1"),), citations=True)
    answered = result_from_events(
        case,
        [
            (
                "citations",
                {
                    "valid": [{"reference": "Psalm 23:1"}, {"reference": "Psalm 23:2"}],
                    "discarded": [{"reference": "John 10:11", "reason": "outside the corpus"}],
                },
            ),
            ("done", {"model": "m", "cached": True}),
        ],
    )
    failed = result_from_events(case, [("error", {"code": "quota_exceeded", "message": "x"})])

    assert answered.discarded == ("John 10:11 (outside the corpus)",)
    assert (answered.total, answered.cached, answered.error) == (3, True, None)
    assert (failed.total, failed.error) == (0, "quota_exceeded")
    summary = summarize_citations([answered, failed])
    assert (summary.valid, summary.total, summary.answered) == (2, 3, 1)
    assert summary.valid_ratio == pytest.approx(2 / 3)


def test_report_shows_metrics_and_verdicts() -> None:
    """Protects RESULTS.md; rejects a report without date, model, metrics or a fail verdict."""
    retrieval: dict[str, Any] = {
        "date": "2026-11-27T20:00:00+00:00",
        "embed_model": "gemini-embedding-001",
        "k": 5,
        "recall_at_k": 0.8,
        "mrr": 0.7125,
        "threshold": 0.85,
        "questions": [
            {
                "id": "a",
                "question": "Arrogance goes ahead of a fall",
                "status": "miss",
                "first_rank": None,
                "expected": ["Proverbs 16:18"],
                "ranks": [None],
                "retrieved": ["Proverbs 18:10-14"],
            }
        ],
    }
    citations: dict[str, Any] = {
        "date": "2026-11-27T20:05:00+00:00",
        "provider": "gemini",
        "chat_model": "gemini-3.5-flash-lite",
        "valid": 39,
        "total": 40,
        "valid_ratio": 0.975,
        "threshold": 0.95,
        "questions": [],
    }

    report = render(retrieval, citations)

    assert "2026-11-27T20:00:00+00:00" in report
    assert "`gemini-embedding-001`" in report
    assert "| recall@5 | 0.800 | 0.85 | **fail** |" in report
    assert "| MRR | 0.713 | - | - |" in report
    assert "Proverbs 16:18 @ -" in report
    assert "`gemini` / `gemini-3.5-flash-lite`" in report
    assert "| valid citations | 97.5 % (39/40) | 95.0 % | pass |" in report
