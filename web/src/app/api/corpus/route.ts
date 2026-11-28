/** Proxies the list of corpus books (for the search filter). */

import { proxyJson } from "@/lib/server/upstream";

export const maxDuration = 60;

export async function GET(request: Request): Promise<Response> {
  return proxyJson(request, "/api/v1/corpus");
}
