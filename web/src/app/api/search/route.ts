/** Proxies semantic and exact-reference search to the API. */

import { proxyJson } from "@/lib/server/upstream";

export const maxDuration = 60;

export async function GET(request: Request): Promise<Response> {
  return proxyJson(request, "/api/v1/search", ["q", "k", "book"]);
}
