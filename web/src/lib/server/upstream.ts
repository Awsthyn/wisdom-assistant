/**
 * Server-side access to the wisdom-assistant API (imported only by route handlers).
 *
 * The browser never sees the API URL or the proxy secret. Every request carries the
 * visitor's IP in X-Forwarded-For plus X-Proxy-Secret, so the API can rate-limit
 * per visitor even though all requests come from this server.
 */

const MAX_BODY_BYTES = 8_000;
const WAKING = "The server is waking up or unreachable. Please try again in a moment.";

export class UpstreamConfigError extends Error {}

function apiBase(): string {
  const base = process.env.API_URL;
  if (!base) throw new UpstreamConfigError("API_URL is not set");
  return base.replace(/\/+$/, "");
}

/** The visitor's address as the hosting platform reports it (Vercel sets both headers). */
export function visitorIp(request: Request): string | null {
  const real = request.headers.get("x-real-ip")?.trim();
  if (real) return real;
  const forwarded = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  return forwarded || null;
}

export function upstreamHeaders(request: Request, extra: Record<string, string> = {}): Headers {
  const headers = new Headers(extra);
  const ip = visitorIp(request);
  if (ip) headers.set("x-forwarded-for", ip); // only the visitor, never the incoming chain
  const secret = process.env.PROXY_SECRET;
  if (secret) headers.set("x-proxy-secret", secret);
  return headers;
}

function failure(detail: string, status = 502): Response {
  return Response.json({ detail }, { status });
}

/** POST a JSON body to an SSE endpoint and pass the event stream through untouched. */
export async function proxyStream(request: Request, path: string): Promise<Response> {
  const body = await request.text();
  if (body.length > MAX_BODY_BYTES) return failure("Request too large", 413);
  let upstream: Response;
  try {
    upstream = await fetch(`${apiBase()}${path}`, {
      method: "POST",
      body,
      headers: upstreamHeaders(request, {
        "content-type": "application/json",
        accept: "text/event-stream",
      }),
      cache: "no-store",
      signal: request.signal,
    });
  } catch (error) {
    if (error instanceof UpstreamConfigError) return failure(error.message, 500);
    return failure(WAKING);
  }
  const type = upstream.headers.get("content-type") ?? "";
  if (!upstream.ok || !type.startsWith("text/event-stream") || !upstream.body) {
    // Errors (429, 422, 503...) are JSON: keep the status, the body and Retry-After.
    const headers = new Headers({ "content-type": type || "application/json" });
    const retryAfter = upstream.headers.get("retry-after");
    if (retryAfter) headers.set("retry-after", retryAfter);
    return new Response(await upstream.text(), { status: upstream.status, headers });
  }
  return new Response(upstream.body, {
    status: 200,
    headers: {
      "content-type": "text/event-stream; charset=utf-8",
      "cache-control": "no-cache, no-transform",
      "x-accel-buffering": "no",
    },
  });
}

/** GET a JSON endpoint, forwarding only the allowed query parameters. */
export async function proxyJson(
  request: Request,
  path: string,
  allowedParams: readonly string[] = [],
  timeoutMs = 55_000,
): Promise<Response> {
  const incoming = new URL(request.url).searchParams;
  const params = new URLSearchParams();
  for (const name of allowedParams) {
    const value = incoming.get(name);
    if (value !== null) params.set(name, value);
  }
  const query = params.size ? `?${params.toString()}` : "";
  try {
    const upstream = await fetch(`${apiBase()}${path}${query}`, {
      headers: upstreamHeaders(request, { accept: "application/json" }),
      cache: "no-store",
      signal: AbortSignal.timeout(timeoutMs),
    });
    return new Response(await upstream.text(), {
      status: upstream.status,
      headers: { "content-type": upstream.headers.get("content-type") ?? "application/json" },
    });
  } catch (error) {
    if (error instanceof UpstreamConfigError) return failure(error.message, 500);
    return failure(WAKING);
  }
}
