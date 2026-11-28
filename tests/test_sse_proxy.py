"""SSE through a buffering proxy (Render): anti-buffering headers and keep-alive comments.

FastAPI's SSE support provides both; these tests pin the behavior so an upgrade
cannot silently drop it. The keep-alive interval (15 s in production) is shortened
by patching FastAPI's module constant, the only way to test it without waiting.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence

import fastapi.routing
import pytest
from fastapi.testclient import TestClient

from app.core.books import BIBLE_BOOKS
from app.dependencies import get_embedder, get_llm, get_session
from app.llm import LLMResponse, Message, ToolSpec
from app.llm.fake import FakeProvider
from app.main import create_app
from app.services import chat as chat_service
from app.services.search import SearchHit
from tests.conftest import make_settings

_PROV = next(b for b in BIBLE_BOOKS if b.osis_code == "Prov")
PASSAGE = SearchHit(_PROV, 19, 15, 19, "Proverbs 19:15-19", "[17] ...", True, 0.82)


class _SlowProvider(FakeProvider):
    """A model that thinks for a while before its first token or tool decision."""

    async def stream(
        self, messages: Sequence[Message], system: str | None = None
    ) -> AsyncIterator[str]:
        await asyncio.sleep(0.5)
        yield "Pity the poor [Proverbs 19:17]."

    async def generate_with_tools(
        self, messages: Sequence[Message], system: str | None, tools: Sequence[ToolSpec]
    ) -> LLMResponse:
        await asyncio.sleep(0.5)
        return LLMResponse(text="An answer.", model="fake-chat")


async def _no_session() -> AsyncIterator[object]:
    yield object()


def _client(monkeypatch: pytest.MonkeyPatch, provider: FakeProvider) -> TestClient:
    async def fake_hits(*_: object, **__: object) -> list[SearchHit]:
        return [PASSAGE]

    monkeypatch.setattr(chat_service, "semantic_hits", fake_hits)
    monkeypatch.setattr(fastapi.routing, "_PING_INTERVAL", 0.1)
    app = create_app(make_settings(chat_min_score=0.6))
    app.dependency_overrides[get_session] = _no_session
    app.dependency_overrides[get_embedder] = lambda: provider
    app.dependency_overrides[get_llm] = lambda: provider
    return TestClient(app)


@pytest.mark.parametrize(
    ("path", "body"),
    [("/api/v1/chat", {"question": "The poor?"}), ("/api/v1/agent", {"question": "The poor?"})],
)
def test_streams_disable_proxy_buffering(
    monkeypatch: pytest.MonkeyPatch, path: str, body: dict[str, str]
) -> None:
    """Protects streaming behind Render's proxy; rejects responses a proxy may buffer or cache."""
    with _client(monkeypatch, FakeProvider()) as client:
        response = client.post(path, json=body)

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


@pytest.mark.parametrize("path", ["/api/v1/chat", "/api/v1/agent"])
def test_keep_alive_comments_while_the_model_thinks(
    monkeypatch: pytest.MonkeyPatch, path: str
) -> None:
    """Protects idle connections from proxy timeouts; rejects silence while the LLM is working."""
    with _client(monkeypatch, _SlowProvider()) as client:
        body = client.post(path, json={"question": "The poor?"}).text

    assert ": ping" in body
    assert body.index(": ping") < body.index("event: token")  # sent before the answer arrived
