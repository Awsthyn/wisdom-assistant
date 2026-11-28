"""The retrieval eval set (`retrieval_set.yaml`), parsed and validated."""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml

from app.core.corpus import CORPUS_BOOKS
from app.core.references import Reference, parse_reference

SET_PATH = Path(__file__).with_name("retrieval_set.yaml")
MAX_EXPECTED = 3


class EvalSetError(ValueError):
    """The YAML file breaks the set's rules."""


@dataclass(frozen=True, slots=True)
class EvalCase:
    id: str
    question: str
    expected: tuple[Reference, ...]
    citations: bool  # also sent to /chat by the citation eval

    @property
    def book(self) -> str:
        """OSIS code of the first expected reference."""
        return self.expected[0].book.osis_code


def _reference(text: str, case_id: str) -> Reference:
    reference = parse_reference(text)
    if reference is None:
        raise EvalSetError(f"{case_id}: '{text}' is not a reference")
    if reference.book.osis_code not in CORPUS_BOOKS:
        raise EvalSetError(f"{case_id}: '{text}' is outside the corpus")
    return reference


def parse_cases(raw: object) -> list[EvalCase]:
    if not isinstance(raw, dict) or "questions" not in raw:
        raise EvalSetError("expected a mapping with a `questions` list")
    items = cast(list[dict[str, Any]], cast(dict[str, Any], raw)["questions"])
    cases: list[EvalCase] = []
    for item in items:
        case_id = str(item["id"])
        expected = cast(Sequence[str], item["expected"])
        if not 1 <= len(expected) <= MAX_EXPECTED:
            raise EvalSetError(f"{case_id}: needs 1 to {MAX_EXPECTED} expected references")
        cases.append(
            EvalCase(
                id=case_id,
                question=str(item["question"]),
                expected=tuple(_reference(text, case_id) for text in expected),
                citations=bool(item.get("citations", False)),
            )
        )
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise EvalSetError("question ids must be unique")
    return cases


def load_cases(path: Path = SET_PATH) -> list[EvalCase]:
    with path.open(encoding="utf-8") as file:
        return parse_cases(yaml.safe_load(file))
