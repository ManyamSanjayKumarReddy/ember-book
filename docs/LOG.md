# Ember book: work log

## 2026-12-13: Plan

Decisions and architecture in [PLAN.md](PLAN.md). Next: milestone 1, the site skeleton locally (Next.js, Markdown
chapters, table of contents, reader layout, one sample chapter).

## 2026-12-13: Milestone 1, the site skeleton (local)

**Plan:**
- `create-next-app`: TypeScript, App Router, Tailwind, ESLint. Typography plugin for long-form reading.
- `content/chapters/NN-slug.md`, with front matter `title`, `part`, `order`, `summary`. `content/outline.ts` lists
  every planned chapter, so the table of contents shows the whole book with not-yet-written chapters marked.
- `lib/book.ts` reads the chapters at build time and renders Markdown → HTML with unified:
  - GFM tables;
  - heading ids and anchor links;
  - Shiki code highlighting;
  - KaTeX math.

  It also extracts each chapter's sections for the table of contents.
- Pages:
  - `/`: cover, "start / continue reading", full table of contents;
  - `/read/[slug]`: the reader (sidebar table of contents, the chapter, an "on this page" list, previous/next).
- Search over all chapters (index built at build time, searched in the browser); light/dark mode; copy buttons on
  code blocks.
- One real chapter to check the design against: Chapter 1, *What an inference engine does*.
- **Check:** `npm run build` passes, and the pages render correctly (checked by fetching them from the local server).

**Results:**
- The site builds (`next build`, Next.js 16.5 with Cache Components) and lints cleanly.
  - `/` and `/read/[slug]` are partial prerenders: only the top bar is static, and the chapter streams in after the
    reader check.
  - `/api/search` is dynamic.
- **Privacy checks:**
  - No chapter text appears in any prerendered or static file (`grep` over `.next/server/app` and `.next/static`).
  - In a production build without permission, the reader page sends no chapter text, and `/api/search` returns 401.
  - Known gap, fixed in milestone 2: such a page answers 200 and then redirects on the client, because the check runs
    inside the streamed part. The edge proxy will redirect first.
- **Rendering checks** (production build, local preview):
  - all 10 sections with anchor ids, 5 tables, 3 KaTeX formulas, "N min read";
  - search indexes 12 sections;
  - screenshots in light and dark mode look right.
  - One fix: the "What you'll learn" box was bold (the typography plugin's blockquote weight), now normal.
- **Chapter 1, *What an inference engine does*** (~2,300 words), written from Stage 1 of the build log:
  - the job of an engine;
  - the laptop;
  - what a model is on disk;
  - the memory equation;
  - prefill vs decode, with the measured 20× gap;
  - the decode speed ceiling (bandwidth ÷ model size) checked against measured numbers;
  - why build one;
  - the reference-check rule;
  - Python first, then Rust;
  - the book's plan.
- The outline lists all 22 entries (preface, 17 chapters, 4 appendices).

**Next:** milestone 2, sign-in with GitHub (Better Auth, allowlist) and reading progress.

## 2026-12-13: Milestone 2, sign-in with GitHub and reading progress (local)

**Plan:**
- **Database (local):** Postgres 17 in Docker (`ember-book-db`, port 5433, data in a Docker volume). Neon replaces it at
  deploy.
- **Better Auth** (v1.7), GitHub provider only (no email/password).
  - **Allowlist by GitHub numeric user id** (`ALLOWED_GITHUB_IDS`): an account not on it can't be created, so it can
    never get a session.
  - Every gate also re-checks that the session's GitHub account is allowed (removing someone from the list locks them
    out at once).
  - Secrets in `.env.local` (git-ignored), never in code or chat. The OAuth app is "Ember book (local)", with callback
    `http://localhost:3000/api/auth/callback/github`.
- **Gate:**
  - `lib/access.ts` checks the real session (Better Auth) plus the allowlist.
  - `proxy.ts` redirects requests without a session cookie to `/sign-in` *before* anything renders. That closes
    milestone 1's "200 then client redirect" gap.
  - `/sign-in` has a "Sign in with GitHub" button.
- **Reading progress:**
  - table `reading_progress(user_id, slug, section, fraction, updated_at)`;
  - the reader saves its position every few seconds while reading;
  - the home page shows "Continue: Chapter N, section …";
  - each chapter in the contents gets a small read/unread mark.
- **Checks:**
  - without a cookie → redirected to `/sign-in` by the proxy (HTTP 307);
  - a fake cookie → still no content;
  - the full GitHub sign-in in a real browser, done by the author, since it needs their GitHub login;
  - progress saved and restored.

**Done:**
- **Database:** Postgres 17 in Docker (`ember-book-db`, `127.0.0.1:5433`, volume `ember-book-db`). `npm run db:migrate`
  creates Better Auth's tables (`user`, `session`, `account`, `verification`; the user row also gets `githubId` and
  `githubLogin`) and then applies `db/*.sql`.
- **Sign-in** (`lib/auth.ts`): Better Auth 1.7, GitHub only.
  - `user.validateUserInfo` refuses any GitHub id that is not in `ALLOWED_GITHUB_IDS`, at account creation and at every
    later sign-in. A refused person is sent back to `/sign-in?error=…`, where the page says the account is not on the
    reader list. They get no user row and no session.
  - The session lasts 30 days; a signed 5-minute cookie cache means most page loads skip the database.
- **Gate:**
  - `lib/access.ts` now asks Better Auth for the session and checks the stored `githubId` against the allowlist on
    every request.
  - `proxy.ts` sends any request without a session cookie to `/sign-in?next=<page>` (API routes get 401), before page
    code runs. Milestone 1's "200 then client redirect" gap is closed for strangers.
  - With a cookie that is present but forged or not allowed, the page shell still loads, but with no book text and a
    redirect to sign-in.
  - The milestone 1 local-preview bypass is gone: locally you sign in too.
- **Reading progress:**
  - table `reading_progress(user_id, slug, anchor, ratio, updated_at)`; one row per reader and chapter, deleted with
    the user.
  - `POST /api/progress` checks the reader, that the chapter exists, and the shape of anchor/ratio.
  - The reader (`components/ProgressTracker.tsx`) saves the section at the top of the screen 1.5 s after scrolling
    stops, when the tab is hidden or closed, and 3 s after opening.
  - Opening a chapter again (with no `#section` in the URL) scrolls to that section, with a "Resumed at … · Start from
    the top" note.
  - The home page shows "Continue reading" (last chapter, % read). The contents list shows % read, or ✓ from 97%.
  - A "Sign out" button in the top bar.

**Checks** (`npm run test:access` against `next start`, production build): **23 of 23 pass.**

| Case | Result |
|---|---|
| No cookie: `/`, `/read/…` | 307 to `/sign-in` from the proxy |
| No cookie: `/api/search`, `/api/progress` | 401 |
| Forged session cookie | no chapter text, redirect to sign-in, APIs 401 |
| Real signed session, GitHub id not on the list | no chapter text, redirect to sign-in, APIs 401 |
| Real signed session, GitHub id on the list | chapter shown, search 200 |
| Progress save → row in DB → home "Continue reading · 40% read" → saved anchor on the page | all as expected |
| Progress with unknown chapter / `../etc` / `<script>` anchor / ratio as string | 404 / 404 / 400 / 400 |

- **Build output:** none of the chapter text appears in the build output or `.next/static`.
- **Lint and types:** clean.
- **Still to do:** the full GitHub sign-in in a real browser, done by the author.

**Notes:**
- Better Auth's CLI loads `lib/auth.ts` outside Next.js, so `lib/auth.ts` and `lib/db.ts` do not import `server-only`.
  They are only imported from server code (`lib/access.ts` does import it).
- GitHub's numeric id is used, not the login name, because a login name can be renamed and then taken by someone else.
