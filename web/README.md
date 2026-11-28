# wisdom-assistant web

Next.js (App Router) UI for the wisdom-assistant API: **Search**, **Ask** (grounded
chat) and **Deep study** (tool-calling agent). See the [main README](../README.md).

The browser only talks to this app. Route handlers in `src/app/api/*` proxy to the
API server-side, so the API URL and `PROXY_SECRET` never reach the browser; each
request forwards the visitor's IP in `X-Forwarded-For` (plus `X-Proxy-Secret`) so the
API's rate limit applies per visitor. Event streams are passed through unbuffered.

```sh
cp .env.example .env.local   # API_URL and PROXY_SECRET
npm install
npm run dev                  # http://localhost:3000
npm run lint
npm run typecheck
npm test
npm run build
```

On Windows, run the tests from a path with an upper-case drive letter
(`C:\...`, as PowerShell shows it): Vitest loads itself twice when the shell reports
`c:\...`, and every suite fails with "Vitest failed to find the current suite".
