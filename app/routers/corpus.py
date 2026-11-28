"""`GET /api/v1/corpus`: the books the assistant covers, for clients to list."""

from fastapi import APIRouter
from pydantic import BaseModel

from app.core.books import BIBLE_BOOKS
from app.core.corpus import CORPUS_BOOKS

router = APIRouter(prefix="/api/v1", tags=["corpus"])

_NAMES = {b.osis_code: b.name for b in BIBLE_BOOKS}


class CorpusBook(BaseModel):
    osis: str  # the code the `book` filter of /search accepts
    name: str


class CorpusResponse(BaseModel):
    books: list[CorpusBook]


@router.get("/corpus", summary="The corpus books, in canonical order")
async def corpus() -> CorpusResponse:
    """The five wisdom books, from the single `CORPUS_BOOKS` definition."""
    return CorpusResponse(books=[CorpusBook(osis=c, name=_NAMES[c]) for c in CORPUS_BOOKS])
