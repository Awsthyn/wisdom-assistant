# Wisdom Assistant

A study assistant for the five wisdom books of the Bible (Job, Psalms, Proverbs,
Ecclesiastes, Song of Songs): search by meaning, ask questions and get answers that cite
every verse, or let a research agent follow cross references for you.

[![CI](https://github.com/Awsthyn/wisdom-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Awsthyn/wisdom-assistant/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

### [Live demo](https://wisdom-assistant.vercel.app) · [API docs](https://wisdom-assistant-api.onrender.com/docs)

No account needed. Everything runs on free tiers, so **the first request after a quiet
period can take about a minute** while the API wakes up; after that it is fast.

<!-- Demo recording: save it as docs/demo.gif -->
![Demo: asking a question and getting an answer with linked verse citations](docs/demo.gif)

## What it does

- **Search by meaning.** Type "two people are better than one" and get Ecclesiastes 4,
  even though you never named the book. Exact references such as `Psalm 23` or
  `John 3:16` work for the whole Bible.
- **Ask a question, get a cited answer.** Answers are written only from passages
  retrieved from the five books, and every claim cites its verse as `[Proverbs 3:5]`.
  Each citation links to the chapter and shows the verse text on hover.
- **See what was checked.** A citation the model invented, or one that points outside
  the retrieved passages, is struck out instead of shown as valid.
- **Deep study.** A research agent searches, looks up verses and follows cross
  references across the Bible, showing each step; texts from outside the five books are
  labelled as cross references.
- **Use it from Claude.** The same tools are available as an MCP server for Claude
  Desktop, Claude Code or any MCP client.

## Architecture

```mermaid
flowchart LR
    user(["Browser"])

    subgraph vercel["Vercel · Next.js"]
        page["Static page (React)"]
        proxy["Route handlers /api/*<br/>server-side proxy"]
    end

    subgraph render["Render · Docker"]
        api["FastAPI<br/>routers → services → repositories"]
        guard["Demo guard<br/>rate limit · caches · quota"]
    end

    subgraph neon["Neon · Postgres"]
        db[("verses, passages + pgvector<br/>cross references<br/>caches, rate limits")]
    end

    gemini["Gemini API<br/>embeddings + answers"]
    mcp(["MCP client<br/>(Claude Desktop / Code)"])
    mcpserver["MCP server<br/>stdio, local"]

    user -->|"HTTPS"| page
    user -->|"fetch, SSE"| proxy
    proxy -->|"visitor IP + shared secret"| api
    api --- guard
    api -->|"SQL, vector search"| db
    guard --> db
    api -->|"embed question, generate"| gemini
    mcp --> mcpserver
    mcpserver --> db
    mcpserver --> gemini
```

What happens when you ask a question in **Ask**:

1. The browser posts to `/api/chat` on Vercel. The route handler forwards it to the API
   with the visitor's IP and a shared secret, so the API URL never reaches the browser.
2. The API looks the question up in the answer cache (normalized text, provider,
   model). A hit is replayed immediately and costs nothing.
3. Otherwise it charges the visitor's hourly rate limit, embeds the question (also
   cached) and retrieves the 8 nearest passages with pgvector.
4. If even the best passage is not similar enough, it answers "no relevant passages"
   without calling the LLM.
5. Otherwise Gemini writes the answer, streamed token by token as Server-Sent Events
   through Render and Vercel to the page.
6. Code, not the model, checks every citation against the retrieved passages. The
   result is sent as a final `citations` event, and the answer is cached.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16 (App Router), TypeScript strict, Tailwind CSS 4, shadcn/ui |
| API | Python 3.12, FastAPI, Pydantic v2, Server-Sent Events |
| Data | PostgreSQL + pgvector (HNSW, cosine), SQLAlchemy 2 async, asyncpg, Alembic |
| AI | Gemini (`gemini-embedding-001` at 768 dims, a Flash-Lite chat model); Anthropic Claude as a switchable alternative |
| Agent & tools | Provider-neutral tool calling; MCP server with the official Python SDK |
| Quality | pytest, Vitest + Testing Library, Ruff, pyright (strict), ESLint, GitHub Actions |
| Hosting | Vercel Hobby (web), Render Free (API, Docker), Neon Free (Postgres) |

## Engineering decisions

**Citations are verified by code, not by the model.** After generation, every
`[Book C:V]` is parsed with the same reference parser the search uses (including grouped
forms like `[Prov 3:5; 22:9]`) and kept only if every verse it names is in the
retrieved passages ([app/services/citations.py](app/services/citations.py)). Asking
the model to check itself would cost another call and could fail the same way the
answer did. *Trade-off:* a correct citation of a verse that simply was not retrieved is
also discarded; the UI strikes it out instead of hiding it.

**Off-topic questions never reach the LLM.** If the best retrieved passage scores
below a cosine similarity of 0.57, the API answers `no_results` without generating
anything. The threshold was calibrated on 20 real questions: on-topic ones scored
0.60–0.73 and off-topic ones 0.49–0.59 ([app/core/config.py](app/core/config.py)).
*Trade-off:* the ranges almost touch, so the line errs toward answering; a borderline
off-topic question can still get a (grounded) answer.

**Chunking: 5-verse windows that overlap by 2, never crossing a chapter.** Verses are
too short to embed alone and chapters too long to cite precisely
([app/ingest/chunking.py](app/ingest/chunking.py)). This gives 1,512 passages for the
five books and recall@5 of 0.95 on the eval set. *Trade-off:* a one-verse proverb shares
its window with unrelated proverbs; the eval's only miss is exactly that (Proverbs
16:18, where a parallel saying ranked first).

**Demo protection lives in Postgres.** Render Free restarts the process and loses its
memory, so the per-IP rate limit, the answer cache, the query-embedding cache and the
"quota exhausted" status are tables. The rate-limit counter is a single atomic upsert
that stops counting at the limit, so concurrent requests cannot overshoot it
([app/repositories/demo_state.py](app/repositories/demo_state.py)). *Trade-off:* a few
database round trips per question, and a fixed hourly window allows a burst at the
window boundary.

**Knowing who the visitor is, behind two proxies.** On Render, `X-Forwarded-For` ends
in Cloudflare and Render addresses, which first put every visitor into one shared
bucket (found while verifying the deploy). The API now keys on Cloudflare's
`CF-Connecting-IP`, and requests from the Vercel proxy, which all come from Vercel's
servers, carry the visitor's IP plus a shared secret that the API checks with a
constant-time comparison ([app/routers/protection.py](app/routers/protection.py)).
*Trade-off:* one more secret to keep in sync between two platforms.

**One boundary for LLM providers.** Only `app/llm/` may import the Gemini or Anthropic
SDKs, and a test fails the build if any other module does
([tests/test_architecture.py](tests/test_architecture.py)). SDK retries are turned off,
so there is a single policy: quota errors are never retried, and timeouts and 5xx are
retried with exponential backoff ([app/llm/retry.py](app/llm/retry.py)). Unit tests use
a deterministic fake provider and never call a real API. *Trade-off:* features have to
fit the common interface (for example, the agent's final answer is not streamed,
because tool calling uses a non-streaming call).

More decisions are documented next to the code they describe: migrations run when the
container starts (Render Free has no pre-deploy step, see the [Dockerfile](Dockerfile)),
the layered `routers → services → repositories` structure, and pgvector's iterative
index scan so a book filter still returns k results
([app/repositories/passages.py](app/repositories/passages.py)).

## Quality

| Check | Result |
|---|---|
| Backend tests | **256** (218 unit, 38 integration against real Postgres + pgvector) |
| Backend line coverage | **82 %** of `app/` (`pytest --cov=app`) |
| Frontend tests | **14** (Vitest + Testing Library: citation rendering, banners, parsing) |
| Static checks | Ruff, pyright strict, ESLint, `tsc` strict, all clean |
| CI | Every push: backend lint, types and tests with a pgvector service container; web lint, types, tests and build |

**Evals** run against the real models, so they are manual (locally or with a
`workflow_dispatch` GitHub Action) and never part of CI. Latest results, from
[evals/RESULTS.md](evals/RESULTS.md):

| Eval | Metric | Result | Threshold |
|---|---|---|---|
| Retrieval: 20 paraphrased questions, 4 per book | recall@5 | **0.950** | ≥ 0.85 |
| | MRR | **0.950** | – |
| Citations: 8 real answers through `/chat` | valid citations | **100 %** (38/38) | ≥ 95 % |

The retrieval set never quotes the text: "Arrogance goes ahead of a fall", "A young man
who waited for his elders to finish before rebuking Job and his friends". A reference
counts as found when a retrieved passage shares a verse with it.

## Run locally

You need [uv](https://docs.astral.sh/uv/), Docker, Node.js 24 and a free
[Gemini API key](https://aistudio.google.com/apikey).

```sh
git clone https://github.com/Awsthyn/wisdom-assistant.git
cd wisdom-assistant
uv sync

# Postgres with pgvector: one database for the app, one disposable one for tests
docker run -d --name wisdom-pg -e POSTGRES_PASSWORD=postgres -p 54329:5432 pgvector/pgvector:pg17
# (wait a few seconds for Postgres to start)
docker exec wisdom-pg createdb -U postgres wisdom
docker exec wisdom-pg createdb -U postgres wisdom_test

cp .env.example .env
```

In `.env`, set `GEMINI_API_KEY`, and point both database URLs at the local container:

```sh
DATABASE_URL=postgresql://postgres:postgres@localhost:54329/wisdom
DATABASE_URL_DIRECT=postgresql://postgres:postgres@localhost:54329/wisdom
```

Load the data and start the API:

```sh
uv run alembic upgrade head
uv run python -m app.scripts.ingest download   # World English Bible from ebible.org
uv run python -m app.scripts.ingest load       # 66 books, 31,098 verses
uv run python -m app.scripts.ingest chunk      # 1,512 passages for the five books
uv run python -m app.scripts.ingest embed      # resumable; the free daily quota may need two runs
uv run python -m app.scripts.ingest xrefs      # 118,592 cross references
uv run uvicorn app.main:app --reload           # http://localhost:8000/docs
```

In another terminal, start the web app:

```sh
cd web
cp .env.example .env.local   # API_URL=http://localhost:8000; PROXY_SECRET matches the API's
npm install
npm run dev                  # http://localhost:3000
```

Checks:

```sh
TEST_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:54329/wisdom_test uv run pytest
uv run ruff check . && uv run ruff format --check . && uv run pyright
cd web && npm run lint && npm run typecheck && npm test && npm run build
```

Everything else (the endpoints and their events, the MCP server setup, deployment,
the evals) is in the [technical reference](docs/REFERENCE.md).

## Limitations & what I'd do next

Current limitations:

- **Cold starts.** Render Free stops the API after 15 idle minutes and Neon suspends
  its database; the first request then takes about a minute. The page says "waking up
  the server" instead of failing.
- **Free AI quota.** Gemini's free tier has a low daily limit. When it runs out, new
  questions get a clear message and the six example questions keep working from the
  cache, but nothing else until the daily reset.
- **Single instance.** One worker on 512 MB (it uses about 165 MiB while answering).
  The rate limit and caches would survive scaling out, but a short in-process cache of
  the quota status and the migrations-at-start approach assume one instance.
- **Fixed-window rate limit.** Simple and atomic, but a visitor can send up to twice
  the hourly limit across a window boundary.

What I would build next:

1. **Better retrieval for one-verse sayings.** Proverbs is mostly independent
   one-verse sayings; smaller windows for that book, or hybrid lexical + vector search,
   would target the eval's only miss. The eval set makes the effect measurable.
2. **A faithfulness eval.** The citation check proves each cited verse was retrieved,
   not that the verse supports the sentence. An LLM-as-judge eval over claim–verse
   pairs would measure that.
3. **Follow-up questions in the UI.** The chat API already accepts the last six turns
   of history; the web app sends single questions. Conversations, plus streaming the
   agent's final answer, would make longer study sessions natural.

## Attributions & license

- **World English Bible**: [ebible.org](https://ebible.org/), public domain.
- **OpenBible.info cross references**: [openbible.info](https://www.openbible.info/labs/cross-references/), licensed CC-BY.

The code is released under the [MIT License](LICENSE). The scripture text and the
cross-reference data keep their own terms above.
