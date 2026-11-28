"""HTTP side of the demo guard: who the client is, and the 429 response."""

import hmac

from fastapi import HTTPException, Request, status
from fastapi.sse import ServerSentEvent

from app.core.config import Settings
from app.services.guard import DemoGuard, StreamEvent, client_key

RATE_LIMIT_RESPONSES: dict[int | str, dict[str, str]] = {
    429: {
        "description": "Too many questions from this address in the current hour. "
        "`Retry-After` gives the seconds until the window resets. Cached answers "
        "do not count."
    }
}


PROXY_SECRET_HEADER = "x-proxy-secret"


def proxied_client_ip(request: Request, settings: Settings) -> str | None:
    """The visitor IP our frontend proxy put first in X-Forwarded-For, if it proved itself.

    The proxy sends `X-Proxy-Secret` and sets X-Forwarded-For to the visitor's address
    only; Cloudflare and Render append theirs after it, so it stays the first entry.
    Without the right secret the header is ignored (anyone could have written it).
    """
    expected = settings.proxy_secret.get_secret_value() if settings.proxy_secret else ""
    sent = request.headers.get(PROXY_SECRET_HEADER, "")
    if not expected or not hmac.compare_digest(sent.encode(), expected.encode()):
        return None
    forwarded = request.headers.get("x-forwarded-for", "")
    first = forwarded.split(",", 1)[0].strip()
    return first or None


async def enforce_rate_limit(request: Request, guard: DemoGuard, settings: Settings) -> None:
    """Count this request against its client's hourly budget, or raise 429."""
    client = client_key(
        request.headers.get("x-forwarded-for"),
        request.client.host if request.client else None,
        settings.trusted_proxy_hops,
        edge_client_ip=(
            request.headers.get(settings.client_ip_header) if settings.client_ip_header else None
        ),
        proxied_client_ip=proxied_client_ip(request, settings),
    )
    decision = await guard.consume_rate_limit(client)
    if not decision.allowed:
        now = guard.clock()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            decision.message(now),
            headers={"Retry-After": str(decision.retry_after_seconds(now))},
        )


def to_sse(event: StreamEvent) -> ServerSentEvent:
    return ServerSentEvent(event=event.name, data=event.data)
