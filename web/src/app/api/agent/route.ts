/** Proxies the tool-calling agent stream (SSE) to the API. */

import { proxyStream } from "@/lib/server/upstream";

// A cold start on Render Free plus up to 5 model calls and 8 tool calls.
export const maxDuration = 90;

export async function POST(request: Request): Promise<Response> {
  return proxyStream(request, "/api/v1/agent");
}
