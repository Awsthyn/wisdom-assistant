# syntax=docker/dockerfile:1

# --- build: resolve the locked dependencies into a virtualenv with uv --------------------
FROM python:3.12-slim-trixie AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.8 /uv /bin/uv

# Compile bytecode at build time (faster cold starts); copy files out of uv's cache;
# use the image's Python, never a downloaded one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY alembic.ini ./
COPY alembic ./alembic
COPY app ./app

# --- runtime: same Python, no uv, no build tools, non-root -----------------------------
FROM python:3.12-slim-trixie AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home app

WORKDIR /app
COPY --from=build --chown=app:app /app /app

USER app
EXPOSE 8000

# Render Free has no pre-deploy command, so migrations run at start (`upgrade head` is a
# no-op when the schema is current). If they fail, the server does not start. One
# worker keeps the process well under 512 MB. Ingestion never runs here: the data
# already lives in Neon.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port \"$PORT\" --workers 1 --timeout-graceful-shutdown 20"]
