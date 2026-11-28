"""Eval fixtures: real settings (.env or environment), the real database and Gemini.

Evals spend quota and are deselected by default; run them with `uv run pytest -m eval`.
"""

from collections.abc import AsyncIterator, Callable

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.db.session import create_engine, session_factory


@pytest.fixture(autouse=True)
def _isolate_env() -> None:
    """Evals need the real keys, so they override the unit tests' environment isolation."""


@pytest.fixture
def real_settings() -> Settings:
    settings = Settings()
    missing = [
        name
        for name, value in (
            ("DATABASE_URL", settings.database_url),
            ("GEMINI_API_KEY", settings.gemini_api_key),
        )
        if value is None or not value.get_secret_value()
    ]
    if missing:
        pytest.fail(f"evals need {', '.join(missing)} (in .env or the environment)")
    return settings


@pytest.fixture
async def real_sessions(real_settings: Settings) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    assert real_settings.database_url is not None
    engine = create_engine(real_settings.database_url.get_secret_value())
    yield session_factory(engine)
    await engine.dispose()


@pytest.fixture
def show(capsys: pytest.CaptureFixture[str]) -> Callable[[str], None]:
    """Print past pytest's output capture, so the tables appear without `-s`."""

    def _show(text: str) -> None:
        with capsys.disabled():
            print(f"\n{text}\n")

    return _show
