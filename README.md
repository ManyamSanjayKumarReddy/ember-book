# Ember: the book

*Building an LLM Inference Engine from Scratch*: the story of building [Ember](https://github.com/ManyamSanjayKumarReddy/ember),
chapter by chapter, free to read at https://ember.theskilledguru.com with a GitHub sign-in. Plan: [docs/PLAN.md](docs/PLAN.md) · work log: [docs/LOG.md](docs/LOG.md).

## Layout

| Path | What |
|---|---|
| `content/outline.ts` | The whole book in order (parts, chapters); unwritten chapters show as "not written yet" |
| `content/chapters/<slug>.md` | One chapter per file: Markdown with tables, code, math (`$$ … $$`) |
| `lib/book.ts` | Reads and renders chapters (unified: GFM, KaTeX, Shiki), sections for search |
| `app/page.tsx`, `components/landing/` | The public landing page: static, with the reader's own parts streamed in |
| `lib/access.ts` | The gate every content page and API route passes through: a valid session from a GitHub sign-in |
| `lib/auth.ts` | Better Auth: GitHub sign-in, open to any GitHub account |
| `proxy.ts` | Old host → the book's domain; requests for content with no session cookie go to `/sign-in` |
| `lib/progress.ts`, `app/api/progress`, `db/progress.sql` | Where each reader is in each chapter, and the ticks they set |
| `lib/visitors.ts`, `app/api/visit`, `db/visitors.sql` | The unique-visitor count on the landing page |
| `lib/github.ts` | The engine repo's star count, cached for an hour |
| `scripts/test-access.mjs` | Access tests: landing, no cookie, forged cookie, readers, progress, ticks, visitor count |
| `app/read/[slug]` | The reader: contents sidebar, chapter, "on this page", previous/next |
| `app/api/search` | The search index (readers only) |

## Run locally

Needs Postgres and a GitHub OAuth app (callback `http://localhost:3000/api/auth/callback/github`). `.env.local`
(git-ignored) holds `BETTER_AUTH_SECRET`, `BETTER_AUTH_URL`, `DATABASE_URL`, `GITHUB_CLIENT_ID`,
`GITHUB_CLIENT_SECRET`. In production, `CANONICAL_HOST` and `OLD_HOST` make the old address redirect to the new one.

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

Book content is never part of a prerendered page: every page that shows it checks the reader on each request. The
landing page is prerendered and served from the CDN.
