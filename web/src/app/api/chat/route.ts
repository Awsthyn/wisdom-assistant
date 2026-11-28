/** Proxies the grounded chat stream (SSE) to the API. */

import { proxyStream } from "@/lib/server/upstream";

// Long enough for a cold start on Render Free plus a streamed answer.
export const maxDuration = 60;

export async function POST(request: Request): Promise<Response> {
  return proxyStream(request, "/api/v1/chat");
}
