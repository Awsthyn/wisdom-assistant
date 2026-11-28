/** Proxies /health; the first call after idle also wakes the Render service. */

import { proxyJson } from "@/lib/server/upstream";

export const maxDuration = 60;

export async function GET(request: Request): Promise<Response> {
  return proxyJson(request, "/health");
}
