# Ember: the book

*Building an LLM Inference Engine from Scratch*: the story of building [Ember](https://github.com/ManyamSanjayKumarReddy/inference-engine),
chapter by chapter, read on a private website. Plan: [docs/PLAN.md](docs/PLAN.md) · work log: [docs/LOG.md](docs/LOG.md).

## Layout

| Path | What |
|---|---|
| `content/outline.ts` | The whole book in order (parts, chapters); unwritten chapters show as "not written yet" |
| `content/chapters/<slug>.md` | One chapter per file: Markdown with tables, code, math (`$$ … $$`) |
| `lib/book.ts` | Reads and renders chapters (unified: GFM, KaTeX, Shiki), sections for search |
| `lib/access.ts` | The gate every content page and API route passes through: a session whose GitHub id is allowed |
| `lib/auth.ts`, `lib/allowlist.ts` | Better Auth: GitHub sign-in, refused at sign-in for ids not in `ALLOWED_GITHUB_IDS` |
| `proxy.ts` | Requests with no session cookie go to `/sign-in` before any page code runs |
| `lib/progress.ts`, `app/api/progress`, `db/progress.sql` | Where each reader is in each chapter |
| `scripts/test-access.mjs` | Access tests: no cookie, forged cookie, signed-in stranger, owner, progress |
| `app/read/[slug]` | The reader: contents sidebar, chapter, "on this page", previous/next |
| `app/api/search` | The search index (readers only) |

## Run locally

Needs Postgres and a GitHub OAuth app (callback `http://localhost:3000/api/auth/callback/github`). `.env.local`
(git-ignored) holds `BETTER_AUTH_SECRET`, `BETTER_AUTH_URL`, `DATABASE_URL`, `GITHUB_CLIENT_ID`,
`GITHUB_CLIENT_SECRET` and `ALLOWED_GITHUB_IDS` (numeric GitHub user ids, comma separated).

```bash
docker run -d --name ember-book-db --restart unless-stopped -p 127.0.0.1:5433:5432 \
  -e POSTGRES_PASSWORD=… -e POSTGRES_DB=ember_book -v ember-book-db:/var/lib/postgresql/data postgres:17-alpine
npm install
set -a; . ./.env.local; set +a
npm run db:migrate               # Better Auth's tables, then db/*.sql
npm run dev                      # http://localhost:3000
npm run build && npm start       # production build, locally
npm run test:access              # with the server running
```

Book content is never part of a prerendered page: every page that shows it checks the reader on each request.
