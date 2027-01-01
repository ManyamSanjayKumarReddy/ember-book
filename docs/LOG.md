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

## 2026-12-13: Milestone 3, online on Vercel (private)

**Plan:**
- **Vercel project** `ember-book` on the author's Hobby account (free), Git-connected later; first deploys from the CLI.
  Functions in **sin1** (Singapore), the region nearest the author.
- **Database:** Neon Postgres from the Vercel Marketplace, **free plan**, region sin1. Its `DATABASE_URL` goes to the
  Vercel project only (no env pull into `.env.local`, which keeps the local Docker database).
  `npm run db:migrate` is run against it once from this machine.
- **Second GitHub OAuth app**, "Ember book", with callback `https://<production domain>/api/auth/callback/github`. A
  GitHub OAuth app has one callback URL, so the local app stays for local work.
- **Production env vars** (set with `vercel env add`, never printed): a new `BETTER_AUTH_SECRET` (not the local one),
  `BETTER_AUTH_URL` = the production domain, the new OAuth app's id and secret, `ALLOWED_GITHUB_IDS`.
- **Chapter files:** chapters are read from `content/` at request time, so `outputFileTracingIncludes` puts
  `content/**` in the server bundle.
- **Checks:** `npm run test:access` against the live site (its throwaway users go into Neon and are removed after),
  no chapter text in any public file, and the author signs in with GitHub on the live site.

**Done:**
- **Vercel project** `ember-book` (Hobby). Production: **https://ember-book-plum.vercel.app**. Functions run in sin1
  (`vercel.json`).
  - Deployed from the CLI. `.vercelignore` keeps `.env*`, `.next`, `node_modules` and `.git` from being uploaded.
  - `vercel link` added a `VERCEL_OIDC_TOKEN` to `.env.local`; it was removed, since it isn't needed locally.
- **Neon** `ember-book-db`, Free plan, sin1, connected to production and preview. `npm run db:migrate` created the five
  tables (`user`, `session`, `account`, `verification`, `reading_progress`).
- **Production env vars:**
  - `BETTER_AUTH_SECRET`: new, generated on this machine and piped in, never printed; stored as Sensitive.
  - `BETTER_AUTH_URL`.
  - `GITHUB_CLIENT_ID` and `GITHUB_CLIENT_SECRET`, from the second OAuth app "Ember book". The secret is stored as
    Sensitive.
  - `ALLOWED_GITHUB_IDS`.
  - Preview deployments get no auth settings, so previews can't sign anyone in.
- **Chapter files:** `outputFileTracingIncludes` ships `content/**` with the server code.

**Checks on the live site:**
- `TEST_PUBLIC_ONLY=1 npm run test:access`: **9 of 9 pass** (no cookie → 307 / 401; forged cookie → no text, 401).
  - The signed-session cases can't run against production: its auth secret is write-only in Vercel, by design.
  - Those cases run locally against the same code: 23 of 23 pass.
- **Sign-in start:** `POST /api/auth/sign-in/social` sends the browser to github.com with
  `redirect_uri=https://ember-book-plum.vercel.app/api/auth/callback/github` and scope `read:user user:email`.
- **Public files:** none of the 8 public JS files served with the sign-in page contains chapter text.
- **Search engines:** pages carry `noindex, nofollow`.
- **Still to do:** the author signs in on the live site.

## 2026-12-14: Fix: signed-in owner sent back to /sign-in on the live site

**Problem:** the author signed in with GitHub on the live site and landed on `/sign-in` again.

**Diagnosis:** the GitHub sign-in itself worked. Neon has the user, a `github` account row with
`accountId = 94047241` and a live session. But `user.githubId` is `null`: the extra fields returned by
`mapProfileToUser` were not stored. `lib/access.ts` checked `user.githubId`, so it found no id and refused.
The local tests missed it because their fixture users had `githubId` written directly, not set by a real sign-in.

**Fix plan:**
- The gate checks the session user's `github` **account row** instead. Its `accountId` is GitHub's verified numeric
  id, set by Better Auth itself from the raw profile, not by our mapping.
- Drop `mapProfileToUser` and the two extra user fields.
- The test fixtures create the account row the way a real sign-in does, and stop writing `githubId`.
- Add a fixture case: a user whose `githubId` says the allowed id but whose GitHub account is someone else's. It must
  be refused.

**Done:**
- `lib/access.ts` now reads the GitHub id from the `account` row.
- `mapProfileToUser` and the extra user fields are gone. The old `githubId`/`githubLogin` columns stay in the tables,
  unused.
- **Local:** `npm run test:access` 27 of 27 pass, including "stranger claiming the owner's id": the user row says
  94047241 but the GitHub account is someone else's, and the gate refuses it.
- **Live:** redeployed; the public-only checks pass (9 of 9).
- **Still to do:** the author's existing session on the live site should now open the book. No need to sign in again,
  since the session row is valid.

## 2026-12-14: Milestone 4, writing the chapters

**Plan:**
- **Order:** chapters in the outline's order, starting with Chapter 2. The preface comes after Part I, once the voice
  is settled. Appendices B–D come last, built from the chapters' tables.
- **Sources for each chapter:**
  - the engine's `docs/BUILD_LOG.md` steps it covers;
  - `docs/CONCEPTS.md` for the terms;
  - the code as it is today (quoted in short, real excerpts with file paths);
  - the experiment scripts and their recorded numbers.
- **Numbers:** taken from the build log as recorded, with the conditions (model, power, threads). Nothing is
  re-measured or rounded into a better story. Dead ends stay in.
- **Steps → chapters:**

  | Chapter | Build log steps |
  |---|---|
  | 2 | 3–5 and the "Python first" decision |
  | 3 | 6 |
  | 4 | 7–9 |
  | 5 | 10 |
  | 6 | 11–17 |
  | 7 | 18–19 |
  | 8 | 20–24 |
  | 9 | 25–30 |
  | 10 | 31–32 |
  | 11 | 33–36 |
  | 12 | 37–39, 45 (split files) |
  | 13 | 40–43 |
  | 14 | 44 |
  | 15 | 47–49 |
  | 16 | 46 |
  | 17 | VISION.md |

- **After each batch of chapters:** check that they render, run `npm run build` and lint, commit, push and
  `vercel deploy --prod`.

**Batch 1 (Part I) done:**
- Chapter 2, *The transformer from scratch* (Steps 3–5).
- Chapter 3, *Tokenizer, sampling and chat templates* (Step 6). Its token splits, the streaming table and the
  rendered templates are real output from Ember's tokenizer, run while writing.
- Chapter 4, *An OpenAI-compatible server* (Steps 7–9).
- **Checked against the build log and code while writing.** Corrected before publishing:
  - the size of the attention speed-up (1.4–1.8×, not "several times");
  - what happens when the context is full (refused up front, or finish reason `length`, not an error);
  - a FLOP count (136 GFLOP);
  - three sentences that claimed more than the log records.
- `scripts/test-access.mjs` now also checks that every written chapter renders for the owner with no KaTeX errors:
  4 of 4.

**Batch 2 done:**
- Chapter 5, *Benchmarks and where time goes* (Step 10).
- Chapter 6, *Int8 weights* (Steps 11–17).
- Chapter 7, *Prefix caching* (Steps 18–19).
- Chapter 8, *Continuous batching* (Steps 20–24).
- **Corrected against the log before publishing:**
  - the FBGEMM overflow arithmetic (unsigned 8-bit activations: 255 × 127 × 2);
  - forward references to Step 16 (P-cores) and Step 32 (work stealing);
  - where the benchmark warnings came from (Stage 6);
  - a quoted question I had reworded, now as the log has it.
- Render check: 8 of 8 chapters.

**Batch 3 done:**
- Chapter 9, *Speculative decoding* (Steps 25–30).
- Chapter 10, *A Rust core and SIMD* (Steps 31–32).
- Chapter 11, *Int8 prompts with AVX-VNNI* (Steps 33–36, including 34b, 35b and the batch-invariance lesson).
- Render check: 11 of 11 chapters.

**Batch 4 done (2026-12-14):**
- Chapter 12, *The GGUF format* (Steps 37–39 and 45: file layout, block formats, the AWQ surprise, the
  plausible → close → exact comparison with llama.cpp, split files).
- Chapter 13, *4-bit kernels* (Steps 40–43: float kernel, W4A8, the offset-term bug, whole layers in Rust, the prompt
  kernel, group-128 dropped by the 1.3× rule, Qwen2.5-3B).
- Chapter 14, *Matching llama.cpp* (Step 44: lean kernel, the 920 MHz clock, the spinning pool, one call per token).
- Chapter 15, *Beating llama.cpp on prompts* (Steps 47–49: two cache hypotheses rejected, the instruction mix, the
  8-row interleaved layout, the compact layout for decode).
- Chapter 16, *Shipping it: Docker* (Step 46 and the Stage 8 summary).
- Chapter 17, *Vision and roadmap* (docs/VISION.md, presented as a plan, not as results).
- **Corrected against the log and code before publishing:**
  - Chapter 14's "matches llama.cpp on AC": in that run only the old kernel matched (8.22 vs 8.24), and the lean
    kernel was 8% behind in a run where the power source changed. Now stated that way.
  - Chapter 16: not every SIMD kernel needs VNNI; the run-time check is shown as the real `has_avx_vnni()`.
  - Chapter 17: the 8,000-token KV size, recomputed as 0.46 GB (56 KB per token).
  - Perplexities on the 8,191-token and 14,366-token texts are labelled, so they aren't compared with each other.
  - Chapters 10 and 11 now point to Chapters 13 and 14 for moving decode into Rust.
- Render check: 17 of 17 chapters.
- Left: Preface, Appendices A–D.

**Batch 5 done (2026-12-14): front and back matter. The whole outline is now written.**
- Preface: who it's for, what you build, how the book was written (from the build log, checked against it; built with
  an AI assistant, which is said plainly), how to read it, conventions.
- Appendix A, *Glossary*: generated from the engine's `docs/CONCEPTS.md` (136 terms, alphabetical, with the "big
  picture" diagram). Stage and step references are mapped to chapters; one entry renamed ("The idea" → "Speculative
  decoding").
- Appendix B, *Every test*: 37 Python tests in 9 files and 12 Rust unit tests, each with its reference, threshold and
  chapter; the testing principles; tests that caught real bugs; the site's own access test.
  Corrected while writing: `test_fallback_without_int8` checks the W8A8 → W8A16 fallback for float32 models.
- Appendix C, *Every experiment*: all 18 scripts in `experiments/`, with question, setup, headline result and
  decision, plus the throwaway measurements that aren't in the repository.
- Appendix D, *How we benchmark*: the machine, fixed workloads, noise sources, interleaving, median vs minimum vs
  best, the cache trap, tokens per GHz, decision bars set in advance, comparing with llama.cpp, quality measures, a
  checklist. Covers every earlier "see Appendix D" reference.
- Checks: 22 of 22 chapters render; table column counts consistent in every chapter.
- **Next (milestone 5):** daily updates as the engine moves on (Stage 9 onward).

## 2026-12-14: Reader feedback: width, scrolling, speed, progress ticks

**Reported (with a screenshot of the glossary at 1920 px):**
1. The site doesn't use the full width.
2. The scroll bars look bad; scrolling should be very smooth.
3. Rendering is slow.
4. No reading percentage; a tick for finished chapters is enough.

**Measured / found before changing anything:**
- Width: the reader is capped at `max-w-[90rem]` (1,440 px), so a 1,920 px screen has ~240 px of empty space each side.
- Scroll bars: three scrolling areas (contents, page, "On this page") with default bars; "On this page" also scrolls
  sideways.
- Scroll smoothness: three components react to every scroll event (the progress bar re-renders React and animates
  its width; "On this page" measures every heading; the tracker sets a timer), and the sticky header uses
  `backdrop-blur`, which forces the browser to repaint the blur on every scrolled frame.
- Speed: locally a chapter page takes 20–100 ms, so rendering Markdown isn't the problem (it's cached). On Vercel,
  even trivial endpoints take 0.2–0.9 s, and every chapter page waits for **two sequential Neon queries** (the
  allowlist check, then reading progress) before any text is sent. Neon's free plan also sleeps after 5 idle minutes,
  so the first request after a pause pays a wake-up.

**Plan:**
1. Full width: contents flush left, "On this page" flush right, the text column centred between them at a readable
   width (~46rem). Wider side panels on very wide screens.
2. Scrolling:
   - one thin, quiet scroll-bar style (`scrollbar-width: thin`, theme colours; WebKit fallback), and no sideways
     scrolling in the side panels;
   - smooth scrolling for jumps to sections (`scroll-behavior: smooth`, off when the reader prefers reduced motion);
   - solid header instead of `backdrop-blur`;
   - the progress bar updated with a GPU transform once per animation frame, without React re-renders;
   - "On this page" driven by an IntersectionObserver instead of measuring every heading on every scroll event.
3. Speed:
   - The allowlist result is remembered in the server process for 5 minutes per user (the same 5 minutes the session
     cookie cache already allows), so most page loads make no gate query.
   - The chapter text no longer waits for reading progress: the contents ticks and the resume position stream in
     separately (React Suspense). The resume only jumps if the reader hasn't started scrolling yet.
4. Ticks: a new `finished` column (set once a chapter is read to ≥ 95%, and kept even when scrolling back up). The
   contents shows ✓ for finished chapters and nothing else; the home page's "Continue reading" drops its percentage.
   Position (`anchor`, `ratio`) is still saved for resuming, just not shown.
   - Migration `db/progress.sql` gains `ADD COLUMN IF NOT EXISTS finished`; run locally and on Neon.
- **Checks:** `test:access` updated (tick instead of "40% read"; a finished chapter shows ✓), timing locally, the
  live public checks, and a look at the live site.

**Done:**
- **Width:** the reader fills the screen. Contents flush left (w-72, 2xl: w-80), "On this page" flush right (w-64,
  2xl: w-72), the text column centred between them: 46rem, 52rem from 1,536 px. Checked at 1,920 px in headless
  Chrome: side panels at x = 0 and x = 1,632, text 832 px wide, no sideways scrolling in either panel.
- **Scrolling:** thin theme-coloured scroll bars (side panels show theirs only on hover, with the gutter reserved so
  nothing shifts); smooth jumps to sections (off for reduced motion; resuming a chapter jumps instantly); solid
  header (no `backdrop-blur`); progress bar via `transform: scaleX` once per frame without React; "On this page"
  measures heading positions once (and on resize) and only does a lookup while scrolling, keeping the active entry
  in view inside its panel without moving the page.
- **Speed:**
  - allowlist answer remembered per process for 5 minutes (`lib/access.ts`);
  - the chapter text no longer waits for reading progress: the contents ticks and the resume position stream in
    through Suspense, and the resume doesn't jump if the reader has already scrolled.
  - Local page times unchanged at 23–66 ms (they were never the problem).
- **Ticks:** `reading_progress.finished` (≥ 95%, sticky) added locally and on Neon (15 existing rows, none finished
  yet). The contents shows ✓ only; the home page dropped its "% read".
- `scripts/time-pages.mjs`: times chapter pages for a signed-in owner (local fixture).
- **Checks:** `test:access` all passed, with three new ones (no percentage on home; a finished chapter keeps its ✓
  after scrolling back; the tick shows); lint and types clean.

## 2026-12-14: Daily update 1: Stage 9 parts 2–4 (engine Steps 50–54)

**Plan:**
- **New Chapter 17, "Many users at once: batched decode, a paged KV cache and a block prefix cache"**, in a new
  Part V, *Serving many users*. Sources: the engine's BUILD_LOG Steps 50–54, CONCEPTS.md (Stage 9 terms) and the
  code at `ae013c3`. Speed of Steps 51–54 is **not measured yet** (the laptop was busy). The chapter says so and
  shows only the one smoke run, labelled as such.
- **The vision chapter becomes Chapter 18** in Part VI, *Where Ember goes next*:
  - headings 17.x → 18.x, glossary references "Chapter 17" → "Chapter 18";
  - status updates: batched decode, paged KV on CPU and block prefix caching move from "next" to "built (speed to
    be measured)"; the stage plan's CPU column; and "Chapter 8 skipped paged KV" now points to Chapter 17.
- **Chapters 7 and 8:** short "Later" notes where they say paged KV / block caching were left for later.
- **Appendix A (glossary):**
  - new terms from CONCEPTS.md: batched decode, bit-identical, aliasing, fragmentation, reference count and
    copy-on-write, block fingerprint and automatic prefix caching, admission control and preemption;
  - *Paged KV cache* and *LRU eviction* updated.
- **Appendix B:** the new and changed tests (`test_paged_kv.py`, prefix cache tests rewritten for blocks, batch
  tests in `test_rust_kernels.py` and `test_gguf_model.py`, 3 new Rust tests) and new entries in "tests that caught
  real bugs".
- **Appendix C:** `batched_decode.py`.
- **Checks:** render check of every chapter, `npm run build`, lint, `test:access`, then commit, push and
  `vercel deploy --prod`.

**Done:**
- **Chapter 17** (`many-users-paged-kv.md`, new Part V *Serving many users*), 11 sections:
  - the question and the smoke run, labelled as such; reading the code first;
  - all layers for several users; bit-identical checks and the aliasing hole;
  - why paging now (foundation work, said plainly against Chapter 8's "measure first");
  - the layout and the one-block special case; the pool, block tables and copy-on-write; admission control and the
    two problems found by reading;
  - the 5e-5 test lesson; fingerprinted blocks;
  - what isn't measured yet, with commands and bars (also recorded in the engine's BUILD_LOG before measuring).
  - Every number checked against BUILD_LOG Steps 50–54. One correction while checking: "up to 0.75 s" for 15
    recomputed tokens on 7B → "about 0.7 s" (15 / 20.7 tok/s).
- **Vision → Chapter 18** (Part VI): headings renumbered; "Built" table +3 rows; batched decode, paged KV and block
  prefix caching marked built (speed to be measured); stage plan and summary updated. References to it in Chapters 2
  and 16 now say Chapter 18; Chapter 16's "Next" points to 17.
- **Chapters 7 and 8:** "Later" notes. **Chapter 1 and the Preface:** Part V / Part VI described.
- **Appendix A:** 143 terms (+7 new from CONCEPTS.md); *Paged KV cache* and *LRU eviction* updated; 10 references
  moved from Chapter 17 to 18.
- **Appendix B:** 10 files / 45 Python tests, 15 Rust tests; new B.9 for `test_paged_kv.py`; B.4, B.7, B.8 and B.10
  updated; aliasing added to the tests that caught real bugs.
- **Appendix C:** 19 scripts; new C.4 with `batched_decode.py`.
- **Checks:**
  - `npm run build` and lint clean;
  - `test:access` all passed, including all 23 chapters rendering. It ran on port 3100, because port 3000 was in use
    by another project, which was left alone;
  - table column counts consistent in every chapter.

## 2026-12-14: Daily update 2: the first GPU steps (engine Steps 55–56) and the repo rename

**Plan:**
- **New Chapter 18, "Onto the GPU: a reference path and one attention kernel for all users"**, in a new Part VI,
  *Onto the GPU*. Sources: the engine's BUILD_LOG ("Stage 9, GPU part", Steps 55–56), CONCEPTS.md (GPU terms), the
  code at `8d6d63d` and `gpu/results/step55_*.json`, `step56_*.json`. Covers renting an L4 on Modal with a $20 cap,
  paying only while code runs and storing nothing between sessions, the PyTorch-on-CUDA reference path, the bf16
  attention-score bug, the Triton kernel and how it was debugged without a GPU, the float32 bar missed twice and
  why, and the speed results. Every number checked against BUILD_LOG.
- **The vision chapter becomes Chapter 19** in Part VII, *Where Ember goes next*: headings 18.x → 19.x, references
  to it in Chapters 2, 8, 16, 17 and the glossary → 19; status: GPU part started, reference path built, F7 partly
  built (one kernel for all users; the split over positions still to do).
- **Chapter 1 and the Preface:** parts list.
- **Appendix A:** the 11 new GPU terms from CONCEPTS.md, inserted alphabetically.
- **Appendix B:** new section for `test_gpu_attention.py` (runs on the GPU and in Triton's interpreter); counts;
  the two bugs caught (missing `.device` on quantized embeddings; bf16 attention scores).
- **Appendix C:** `gpu/check_reference.py` and the kernel-alone timing.
- **Repo rename:** the engine repo is now `ember` on GitHub (README link and PLAN.md updated).
- **Checks:** `npm run build`, lint, `test:access` on port 3100, then commit, push and `vercel deploy --prod`.
- **Added (user: chapters feel slow to open, "will it be fast if we release it publicly?"). Measured first:**
  - the Markdown → HTML pipeline (`scripts`-style timing of the same plugins as `lib/book.ts`): the **first chapter
    rendered in a fresh process takes 3.3 s** (Shiki loading its engine, grammars and themes); after that every
    chapter takes 15–45 ms. HTML is only 20–120 KB per chapter, so the amount of text is not the problem.
  - `getChapter` caches with `"use cache"`, but that cache is per server instance; on Vercel Hobby idle instances
    are stopped, so the first click after a pause pays a cold start plus those 3.3 s.
  - live site from here (signed out): 0.1–0.7 s to first byte for the sign-in page and the redirect, so the network
    and the region (sin1, next to Neon) are fine.
  - **Fix:** render every chapter at build time (`scripts/render-chapters.mjs`, run by `prebuild`/`predev`) into
    `content/.rendered/<slug>.json`; `getChapter` only reads that file. No Shiki, KaTeX or unified at request time.

**Done:**
- **Chapter 18** (`onto-the-gpu.md`, new Part VI *Onto the GPU*), 9 sections plus summary: renting with a cap and
  storing nothing between sessions (with the earlier storage lesson); the reference path; the bf16 bug (scores of
  1,676); launch-bound speed; the Triton kernel's design; debugging in the interpreter and its two limits; the float32
  bar missed twice and the score-scale finding; results; what's next. Numbers checked against BUILD_LOG Steps 55–56
  and the two results files.
- **Vision → Chapter 19** (Part VII): headings 19.x; "Chapters 1–18"; two rows in "Built"; GPU plan rows (CUDA graphs
  with the 26 tok/s measurement, decode attention partly built, paged KV on the GPU); stage plan and summary.
  References in Chapters 2, 8, 16, 17 and the glossary updated; Chapter 17's "Next" points to 18.
- **Chapter 1, Preface:** parts list and "what you build".
- **Appendix A:** 154 terms (+11 GPU terms, inserted alphabetically from CONCEPTS.md); old vision references → 19.
- **Appendix B:** 11 files / 53 Python tests; new B.10 (`test_gpu_attention.py`); two bugs added to "caught real bugs";
  how GPU tests run; the build-time rendering note in B.13.
- **Appendix C:** new C.5 (`gpu/check_reference.py`); three throwaway measurements (bf16 diagnosis, kernel error vs
  score scale, this site's render timing).
- **Speed fix:** `scripts/render-chapters.mjs` (prebuild/predev) → `content/.rendered/*.json` (git-ignored, rebuilt
  on every build); `lib/book.ts` reads them. Local production server, first chapter after start: **252 ms** (was
  3.3 s for the render alone), then 24–55 ms.
- **Checks:** build and lint clean; `test:access` all passed on port 3100, all 24 chapters rendering; highlighting
  and KaTeX present in the pre-rendered HTML.

---

## 2026-12-15: Public launch

**Plan (user: launch publicly today; anyone can sign in with GitHub; a proper landing page about the engine; ticks
only when the reader sets them; the domain ember.theskilledguru.com; as smooth as stickitupx.com, with a visitor
count, GitHub stars and a footer):**
- **Access:** any GitHub account can read. The allowlist goes (`lib/allowlist.ts`, `ALLOWED_GITHUB_IDS`); the gate in
  `lib/access.ts` still checks a real session from a GitHub sign-in on every page and API route. Chapters stay behind
  sign-in.
- **Landing page at `/`, public:** the static parts (hero, what Ember is, numbers from the book, what you build, the
  contents, footer) are prerendered and served from the CDN; only the "continue reading" button and the ticks stream
  in for signed-in readers. Style from the reference site (read from its HTML and CSS, not copied): Geist for the
  interface, a fixed header that rises in and gets a blurred background on scroll, large tight headings, rounded
  panels, sections that fade up out of a slight blur as they scroll in (a small IntersectionObserver component, no
  animation library), a gradient footer with link columns. Respects reduced motion.
- **Visitor count:** unique browsers, counted in Postgres (`site_visitor`, one row per anonymous random id kept in a
  cookie; nothing else stored). Fetched after the page loads, so the page itself stays static.
- **GitHub stars:** read from the GitHub API for the engine repo, cached for an hour (`"use cache"` + `cacheLife`).
  Shown only if the repo is public; it is private now, so that is the user's call.
- **Ticks:** no longer set by scrolling to the end. A "Mark as read" button at the end of each chapter sets and clears
  it (`POST /api/progress/finished`). The migration no longer back-fills ticks from the scroll position.
- **Domain:** add `ember.theskilledguru.com` to the Vercel project and give the user the DNS record. Once DNS is live:
  `BETTER_AUTH_URL` → the new domain, GitHub OAuth callback → the new domain (user, in GitHub settings), and the
  `vercel.app` address redirects to the new domain.
- **Checks:** update `test:access` (strangers now read; signed-out home is the landing with no chapter text; manual
  ticks), build, lint, then deploy.

**Done:**
- **Access:** open to any GitHub account (`lib/allowlist.ts` removed; `validateUserInfo` only requires a GitHub
  profile; `lib/access.ts` requires a `github` account row). `ALLOWED_GITHUB_IDS` is still set in Vercel but unused.
- **Landing page** (`app/page.tsx`, `components/landing/*`): hero, four numbers from the book (1.2–1.4× on prompts,
  464 tok/s for 16 users, $0.13 of GPU, 14 GB laptop), the engine with its README quick start typed in, six "what you
  build" cards, how it was written, the contents with ticks, a last call, footer. Build output: `/` is a partial
  prerender (static shell, revalidated hourly for the star count). Geist replaces Inter for the interface. Checked in
  headless Chrome at 1440 and 390 px; fixed a phone overflow (the terminal widened its grid column) and the "how it
  was written" grid.
- **Visitor count:** `site_visitor` (uuid, first_seen) via `POST /api/visit`; a made-up id is not stored.
- **Stars:** `lib/github.ts`; the engine repo is private, so the badge stays hidden until it is public.
- **Ticks:** `MarkAsRead` button at the end of each chapter, `POST /api/progress/finished`; `saveProgress` no longer
  touches `finished`. Production still has the 5 ticks set earlier by scrolling (left for the reader to clear).
- **Also:** `/privacy` (what is stored), `robots.txt` (landing indexable, `/read/` not), `sitemap.xml`, a link preview
  image, sign-out goes to `/`.
- **Production database:** `db/visitors.sql` applied over Neon's HTTPS SQL endpoint (port 5432 is blocked on this
  network today).
- **Domain:** `ember.theskilledguru.com` added to the project (ownership already verified); waiting for the CNAME
  `ember → ccfb827a29612621.vercel-dns-017.com` at the DNS host, then the GitHub OAuth callback, then
  `BETTER_AUTH_URL`, `CANONICAL_HOST`, `OLD_HOST` and a redeploy.
- **Checks:** build and lint clean; `test:access` 45/45 locally (port 3100); public-only checks 15/15 on the live site.

### Landing page, round 2 (user feedback with screenshots, dark mode)

**Plan:**
- **Bug: the terminal shows nothing.** Its lines start hidden (`opacity: 0`) and the fade-in keyframes had no `to`
  state, so each animation ended back at the hidden base. (The headless screenshots ran with reduced motion, which
  skips the animation, so they missed it.) Fix: `to { opacity: 1 }` and a visible base once shown; caret too.
- **Hero:** no "Continue reading" label and no chapter name under it. Signed in: one "Read the book" button (it still
  opens the last chapter read). Signed out: the GitHub button and the "free" note.
- **Arrows:** the text "→" goes; an SVG arrow icon instead (in a circle on the cards, filling with the accent on hover).
- **How it was written:** the dark/light-inverting panel goes; a four-step loop (plan, build, check, record) as
  numbered cards joined by a line, in the page's own panel colours, with the build log's step count (56).
- **Contents:** cards per part (masonry columns), numbered chapters with reading time (from the build-time word
  counts), the reader's ticks and a "ticked N of M" line.
- **Last call:** a full panel with an ember glow, a line on where the book starts and ends, and the right buttons for
  signed-in and signed-out readers.
- **Check:** screenshots in light and dark **with motion on**, after the animations finish.
- **Added (user, same round):** the end-of-chapter "Mark as read" becomes a finish card (state, explanation, undo,
  and the next chapter one click away once ticked); the reader's previous/next arrows become SVG arrows; on the landing
  page the header's "My reading" (which only scrolled to the contents) becomes "Continue reading", straight to the last
  chapter opened.
- **Added (user):** footer "Connect" gets X, LinkedIn and Instagram (with icons; also a row of icon buttons under
  the credit); the privacy page uses the landing page's header (nav links become `/#…` so they work from any page)
  and an SVG back arrow; no text arrows left in the interface.
- **Done (round 2):** terminal fixed (checked with motion on, light and dark, in Playwright with a throwaway
  session); hero and last call show "Read the book" when signed in and the GitHub button when not, with no chapter
  name; header "Continue reading" opens the last chapter; SVG arrows everywhere (card corners fill with the accent on
  hover); "56 steps, one loop" (plan, build, check, record); contents as part cards with minutes and ticks ("6 hours of
  reading", "You have ticked N of 24"); last call as a glowing panel; the end-of-chapter finish card (unticked →
  ticked with Undo and Next chapter; the sidebar tick appears at once); privacy page with the site header; footer with
  GitHub, X, LinkedIn, Instagram and The Skilled Guru, as a list and as icon buttons. `test:access` 45/45.

### Moving to ember.theskilledguru.com

**Plan:** the CNAME is live (Vercel: not misconfigured; HTTPS certificate issued; public checks pass on the new
domain). The user made a GitHub OAuth app for the new domain. Set its client id and secret (entered by the user in a
private prompt, never shown), `BETTER_AUTH_URL=https://ember.theskilledguru.com`, `CANONICAL_HOST` and `OLD_HOST` in
Vercel production; redeploy; check the old address redirects and sign-in starts with the new app and callback.

**Done:** Vercel production now has the new OAuth app's id and secret (checked: the sign-in start URL carries the new
client id, without printing it), `BETTER_AUTH_URL=https://ember.theskilledguru.com`, `CANONICAL_HOST`, `OLD_HOST`.
After the redeploy: sign-in sends GitHub `redirect_uri=https://ember.theskilledguru.com/api/auth/callback/github`; the
old address answers 308 to the same path on the new domain; public checks 15/15 on the new domain. The full GitHub
round trip needs a real sign-in by the user. The old OAuth app (vercel.app callback) is no longer used.
- **User:** removed The Skilled Guru link from the footer. Sign-in test by the user: GitHub said the `redirect_uri` is
  not associated with the app (client id ending `…nwrp`): the app's callback URL in GitHub still has to be set to
  `https://ember.theskilledguru.com/api/auth/callback/github` (user, in GitHub; no redeploy needed).

### Live counter panel (user: "something like instabox.sh's counters, for transparency")

**Plan:** a public panel on the landing page, styled as a small device (dark in both themes, mono odometer digits
with dim leading zeros, green status dots, corner screws), showing four totals from Postgres: **readers** (GitHub
sign-ins), **visitors** (unique browsers), **chapters opened** (reader × chapter pairs) and **chapters finished**
(ticks). Only totals: no names, no per-person data. `GET /api/stats` (public; cached at the CDN for 30 s so a busy page
costs one query per 30 s); the panel fetches it after load, so the landing page stays static, and refreshes every 30 s
while the tab is visible. Digits roll to new values. Test users (`test-*`) are never counted.
- **Changed (user: "update every 1 hr is fine"):** no API route; the panel is rendered into the landing page from a
  `"use cache"` + `cacheLife("hours")` query, so the numbers arrive with the page and Postgres is asked at most about
  once an hour. The panel says when its numbers were taken. The header's visitor pill stays live (counted per visit).
- **Done:** `LivePanel` (four rows, odometer digits that roll in when the panel scrolls into view, dim leading
  zeros, corner screws, tick strip, pulsing status dot), "Last counted …" in the reader's own time zone, "Live" in the
  header nav. Checked in light, dark and at phone width; `test:access` 45/45.

---

## 2026-12-16: Daily update 3: the GPU decode step and 4-bit weights (engine Steps 57–66, 64c), plus today's loose ends

**Plan:**
- **Two new chapters in Part VI** (Ch 18 covered 2 steps; these are 11):
  - **Chapter 19, "Faster decode steps: CUDA graphs, a profile, fused kernels and our own matrix-vector kernel"**
    (Steps 57–60): one user 33 → 76 tok/s in bf16.
  - **Chapter 20, "4-bit weights on the GPU"** (Steps 61–66, 64c): a quality bar failed and then passed (+11.8% →
    +4.7%), GPTQ overfitting, unpacking as the bottleneck, unpack-once-then-cuBLAS by matrix size, lm_head in 4 bits,
    the saved file and `--quant q4`. One user 174 tok/s (2.3× bf16), ≥ bf16 at every batch size.
  - Sources: engine BUILD_LOG Steps 57–66 and 64c, CONCEPTS.md, `gpu/results/step57…64c_*.json`. Every number checked.
- **The vision chapter becomes Chapter 21** (headings 21.x, every reference to it, "Chapters 1–20"); its GPU plan
  and status updated (F4/F5/F6 per the engine's VISION.md of today).
- **Today's engine loose ends:** Chapter 6 gets the int8 attribution experiment (storage sets the ceiling, the
  kernel reaches it); Chapter 14 a note on oversubscription (the spinning pool on a busy laptop).
- **Chapter 1, Preface, landing page:** parts list, numbers (build steps 66, GPU spend, a 4-bit stat), Part VI card.
- **Appendix A:** new terms from CONCEPTS.md (14). **B:** the new GPU test files. **C:** the new GPU check scripts and
  `int8_attribution.py`.
- **Checks:** build, lint, `test:access` on port 3100, then commit, push and `vercel deploy --prod`.

**Done:**
- **Chapter 19** (`faster-gpu-decode.md`): 6 sections + summary: where Ch 18 left one user; CUDA graphs (static
  buffers, sizes 1–64, spare block for padding, bit-identical); the profile that adds up (1,078 small kernels, matmuls
  at 83%); fusing (1,220 → 261 kernels; bf16 per-kernel bit-identical, whole model not: order of additions); our
  matrix-vector kernel (the Triton-launcher measuring mistake; slower alone, faster in the step); where one user
  stands (33 → 76 tok/s) and costs.
- **Chapter 20** (`four-bit-on-the-gpu.md`): 9 sections + summary: format and one-user kernel; the failed bar (+11.8%);
  the quantizers and GPTQ overfitting (found on the laptop first); the tensor-core kernel's miss; profile and v2;
  unpack once + cuBLAS by L2 fit; lm_head in 4 bits; the file and `--quant q4`; final table (174.3 tok/s, ≥ bf16 for
  1–64 users; prompts 1.45× slower, idle from launches) and costs ($2.14 in all).
- **Vision → Chapter 21:** headings, every reference (Chapters 2, 8, 16, 17, 18, glossary), "Chapters 1–20", two
  "Built" rows, GPU plan statuses, stage plan and summary.
- **Chapter 6 §6.10** (int8 attribution) and a **Chapter 14** note on oversubscription, with summary bullets.
- **Chapter 1, Preface, landing page:** parts list; build steps 66; stats "2.3×" (4-bit) and "$2.14"; Part VI card
  text (kept at 6 cards so the 3-column grid stays even).
- **Appendix A:** 167 terms (+13 from CONCEPTS.md; the group-wise entry extended). **B:** 18 files / 72 tests, new
  B.11 for the GPU decode and 4-bit tests, renumbered B.12–B.14, one more caught problem (autotuning timeout).
  **C:** `int8_attribution.py`, a table of the 10 new GPU check scripts; counts 20 + 11.
- **Checks:** build and lint clean (26 chapter pages); `test:access` all passed on port 3100 (69 checks; it needs
  `node --env-file=.env.local scripts/test-access.mjs`, since `npm run test:access` does not load `.env.local`).

## 2026-12-16: Daily update 4: many users on the GPU, a scoreboard against vLLM (engine Steps 67–75)

**Plan:**
- **Chapter 21, "Many users on the GPU: a scoreboard against vLLM"** (Steps 67–75, 68b): prompts as rows, attention
  split for long conversations and tiled prompt attention, `ember:cuda`, the scoreboard, batched sampling and the
  prompt budget, the host work and the GIL, graphs up to 128 users, the bench's host copy, 4-bit chosen by timing, the
  2.7 s first token (mid-serve compiling). Sources: engine BUILD_LOG Steps 67–75, CONCEPTS.md,
  `gpu/results/step67…step75c_*.json`.
- **The vision becomes Chapter 22** (headings 22.x, every reference, "Chapters 1–21"); the GPU scoreboard in 22.2, the
  built list, the GPU plan, Stage 9 marked done, summary.
- **Chapter 1, landing page:** Part VI text; stats ($4.86, "98% of vLLM for one user", build steps 75).
- **Appendix A:** new terms from CONCEPTS.md. **B:** the new tests (22 files / 87 tests). **C:** 4 GPU scripts and
  `host_overhead.py`.
- **Checks:** build, lint, `test:access` on port 3100, then commit, push and `vercel deploy --prod`.

**Done:**
- **Chapter 21** (`serving-against-vllm.md`): 9 sections + summary; every number from the build log and results files.
- **Chapter 22** (vision): renumbered; GPU scoreboard table (bf16 98% / 94% / 93% / 88% / 80% of vLLM), two "Built"
  rows, GPU plan statuses (fused ops, attention, image built), Stage 9 ✅ on GPU, summary.
- **Chapter 20's "Next"** now points to Chapter 21; references to the vision updated in Chapters 2, 8, 16, 17, 18
  and the glossary.
- **Landing page:** "98%" stat replaces "2.3×", "$4.86", 75 build steps, Part VI card; Chapter 1's Part VI line.
- **Appendix A:** 177 terms (+10). **B:** B.12 for Chapter 21's tests, renumbered B.13–B.15, two more caught problems
  (a bar that assumed small values; a crash only without a GPU). **C:** 21 + 15 scripts.
- **Checks:** build and lint clean (27 chapter pages); `test:access` all passed on port 3100.

## 2026-12-17: Daily update 5: closing the gap, and real code (engine Steps 76–80e)

**Plan:**
- **Chapter 22, "Closing the gap: the 4-bit kernel at many rows, async scheduling, and a real-code test"** (Steps
  76–79b, 80a–80e): the split-K 4-bit kernel and thin bf16 matmul for small batches, cheaper admission, the 4-bit
  first start (456 → 50 s), lm_head padding, the sampling ablation (GPU sampling alone ~3.3× at 128 users), the
  128-user slowdown that was the test client, async scheduling and the hidden sync, tinygemm (pre-shuffled int4),
  S4 on real code and the prefix wait (350 → 797 tok/s), SGLang on the scoreboard. Sources: engine BUILD_LOG Steps
  76–80e, CONCEPTS.md, `gpu/results/step76*…step80*`.
- **The vision becomes Chapter 23** (headings, every reference, "Chapters 1–22"); scoreboard with SGLang and S4,
  built list, GPU plan, summary.
- **Chapter 21's "Next"**, Chapter 1, landing page: Part VI text; stats (spend $8.48, build steps 80).
- **Appendix A:** new terms from CONCEPTS.md. **B:** new tests (`test_async`, `test_q4_tinygemm`, the prefix-wait
  case). **C:** new GPU scripts (`diag128.py`, `ab80`, `sglang_score`).
- **Checks:** build, lint, `test:access` on port 3100; then ask the user before `vercel deploy --prod`.

**Done:**
- **Chapter 22** (`closing-the-gap.md`): 8 sections + summary: split-K and the missed `I2F` guess; the 8-user step
  already faster than vLLM on the GPU; shipped tuning (456 → 50 s), the 8,192 prompt budget, lm_head padding, the
  sampling ablation (3.3×); the test-client "slowdown" and its control; async scheduling and the hidden sync
  (+9–10%); tinygemm (8 users 9.2 → 6.9 ms); the real-code test and the prefix wait (350 → 797 tok/s); SGLang. Every
  number from the engine's build log and `gpu/results/step76*…step80*`. The real-code test is named so as not to clash
  with the vision's S4 (a sleeping model).
- **Chapter 23** (vision): renumbered; scoreboard with SGLang and the real-code row (S1 now won; 4-bit at 32 / 128
  users 64% / 60% of vLLM); two "Built" rows; three GPU plan rows (async built; Marlin-class kernel and long-context
  attention next); stage 9 line; summary.
- **References** to the vision updated in Chapters 2, 8, 16, 17, 18 and the glossary; Chapter 21's "Next".
- **Landing page:** "107%" of vLLM for one user (87% at 128), "$8.48", 80 build steps, Part VI card; Chapter 1's
  Part VI line.
- **Appendix A:** 189 terms (+12 from CONCEPTS.md). **B:** 25 files / 94 tests, new B.13, renumbered B.14–B.16, two
  more caught problems. **C:** 17 GPU scripts, six new rows.
- **Checks:** build and lint clean; `test:access` all passed on port 3100 (71 checks).

## 2026-12-18: Daily update 6: our own 4-bit CUDA kernel, and long contexts (engine Steps 81–83)

**Plan:**
- **Chapter 23, "Our own CUDA kernel, and long contexts"** (Steps 81–83): the loose ends; a Marlin-style 4-bit kernel
  written by hand in CUDA (mma.sync, ldmatrix, cp.async, nibble-to-bf16 trick, scale after the dot in float32,
  deterministic split-K), its checks (NumPy model of the fragment map, the two bugs the tests found), the per-matrix
  table and S3 4-bit (+40% at 32 users, +14% at 128); the code test's gaps measured first (decode splits 352 → 128 µs,
  the prompt kernel's `for` loop that was slower); the scoreboard's two failures (FlashInfer's missing `curand.h`,
  the shuffle's 1.74 GiB) and the end result: Ember ahead of vLLM on real code in bf16 and 4-bit. Sources: engine
  BUILD_LOG Steps 81–83, CONCEPTS.md, `gpu/results/step82*`, `step83*`.
- **The vision becomes Chapter 24** (headings, every reference, "Chapters 1–23"): scoreboard, built list, GPU plan
  rows, stage line, summary.
- **Chapter 22's "Next"**, Chapter 1's Part VI line, landing page (spend $10.22, 83 build steps).
- **Appendix A:** the new CONCEPTS term. **B:** `test_q4_marlin`, `test_splits` with NB, the two caught problems.
  **C:** `check_marlin.py`, `check_long.py`, `marlin82`, `long83`.
- **Checks:** build, lint, `test:access` on port 3100; then deploy (the user asked to complete the book today).

**Done:**
- **Chapter 23** (`our-own-cuda-kernel.md`): 9 sections + summary: loose ends; why CUDA; the design (fragments, the
  nibble trick, scale after the dot, cp.async pipeline, split-K, timed choice); layout checked on the laptop; the two
  bugs the tests found and the float32 bar; per-matrix and S3 4-bit results; decode attention for long shared
  contexts (352 → 128 µs); the prompt `for` loop that was slower; the scoreboard's two failures and the result (real
  code ahead of vLLM in bf16 1,036 vs 996 and 4-bit 1,315 vs 1,299). Every number from the engine's build log and
  `gpu/results/step82*`, `step83*`.
- **Chapter 24** (vision): renumbered; scoreboard (bf16 S3 and real code from Step 83, 4-bit line), built row, GPU plan
  rows, stage 9 line, summary. References updated in Chapters 2, 8, 16, 17, 18, 22 and the glossary.
- **Landing page:** "$10.22", 83 build steps, Part VI card, first stat's note; Chapter 1's Part VI line.
- **Appendix A:** 190 terms (+1). **B:** 26 files / 98 tests, new B.14, renumbered B.15–B.17, two more caught
  problems. **C:** 19 GPU scripts, four new rows.
- **Checks:** build and lint clean; `test:access` all passed on port 3100 (72 checks); server stopped by pid.

## 2026-12-22: Daily update 7: catching up with vLLM (engine Steps 84–89)

**Plan:**
- **Chapter 24, "Level with vLLM"** (`level-with-vllm.md`, Steps 84–89): the move to instabox and a fresh box from a
  Volume; the CUDA kernel prebuilt in the image; choices timed inside the real decode step; the 128-user round measured
  on the GPU's clock (the repetition penalty); the FlashAttention-2 prompt kernel; fused greedy sampling, group sums, the
  tokenizer and the GIL, mixed prompt chunks; the folded 4-bit kernel; the final scoreboard, with what is still behind.
  Sources: engine BUILD_LOG Steps 84–89c, CONCEPTS.md, `gpu/results/step84*`–`step89*`.
- **The vision becomes Chapter 25** (headings, every reference): scoreboard, built list, GPU plan rows, stage 9, summary.
- **Appendices:** A (8 new CONCEPTS terms), B (4 new tests, 102 in all), C (the new GPU scripts).
- **Landing page and Chapter 1:** GPU cost, build steps, Part VI text.
- **Checks:** build, lint, `test:access` on port 3100. Deploy only when the user says so.
- The laptop measurements Chapter 17 owes are still to be run; Chapter 17 is not touched in this update.

**Done:**
- **Chapter 24** (`level-with-vllm.md`): 8 sections + summary, every number from the engine's build log and
  `gpu/results/step84*`–`step89*`. **Chapter 25** (vision): renumbered; GPU scoreboard from Step 89, built row, GPU plan
  rows, stage 9, summary. References updated in Chapters 1, 2, 8, 16, 17, 18, 22, 23 and the glossary.
- **Appendix A:** 198 terms (+8). **B:** 26 files / 102 tests, new B.15, renumbered B.16–B.18. **C:** 9 new rows.
- **Landing page:** "~$16" of GPU time (Modal $10.22 settled + ~$5.50 estimated from machine hours), 89 build steps,
  first stat's note.
- **Bug found and fixed, live since Chapter 18:** two prices in one paragraph (`$1.74 … $10.22`) were read as a math
  formula and shown garbled, in Chapters 18 and 20–23. Dollar signs before numbers are now escaped (`\$`) there.
- **Checks:** build and lint clean; `test:access` all passed on port 3100 (73 checks); server stopped by pid.
- **Committed, pushed and deployed** the same day, on the user's go. The laptop numbers (Chapter 17) are still owed.

## 2026-12-22: New logo and the video's look, across the whole site

**Plan** (user: "update the full ember book with the new logo and the style"):
- **Logo:** the coal whose cracks form an E (option B3) replaces the orange dot: header, reader bar, footer, sign-in, favicon, phone
  icon, link preview. One component, `components/Mark.tsx`.
- **Look:** the 30 s video's colours (ember orange, near-black, off-white) as the theme's tokens, light and dark; tight semibold
  Geist for every heading (chapter headings asked for a font that was never loaded and fell back to the system's); labels in
  sentence case with the mark beside them, as in the video. The reading text stays Source Serif.
- **Artwork:** 13 scenes from the video as still images (`assets/art/`, made in code, no AI clips): volcanic hills behind the hero,
  one scene per chapter as its banner (`lib/art.ts`), on the landing cards and the contents.
- No text of any chapter changes. **Checks:** build, lint, `test:access` on port 3100, screenshots light/dark/phone. Deploy only
  when the user says so.

**Done:**
- Everything in the plan. Artwork is ~0.7 MB in all, served as it is (no image-optimizer use); a page loads only the scenes it shows.
- Fixed on the way: chapter headings, tables and boxes asked for `--font-inter`, which was never loaded, so they fell back to the
  system font; they are Geist now. The link preview reads files, which made it a per-request page; its files are cached, so it is
  static again.
- **Checks:** build and lint clean; `test:access` all passed on port 3100; screenshots of the landing page, sign-in, privacy and
  chapters (light, dark, phone): no sideways scroll, no console errors. No chapter text changed. **Live with the guides of 0.1.0rc12 (2027-01-02, on the user's word).

## 2027-01-02: Guides of 0.1.0rc12

Reading ahead while the user types, `ember logs --totals`, the new log lines, the order of an agent's prompt.**

**Second pass** (user: redo the numbers, "Ember, written by hand" without the terminal, "89 steps", "Who is reading", the visitor count):
numbers as scene tiles with comparison bars; the terminal replaced by the video's device (logo fixed, word and scene change,
`Stage.tsx`); 89 steps as a honeycomb of 89 coals on ember orange; the counter machine (Odometer) replaced by one sentence with the
live totals; the header's visitor count without its box. Same figures as before, no new claims.
- Second pass done: `Numbers.tsx`, `Stage.tsx`, `Steps.tsx`, `CountUp.tsx`, new `LivePanel.tsx`; `Odometer.tsx`, the terminal and their CSS removed.
  Bars are to scale (1.2–1.4 against 1; 107 against 100). Build, lint and `test:access` clean; still not committed or deployed.
- "Continue reading" (user: it needs a good look too): signed-in readers with a chapter open get a card (`ContinueCard.tsx`: scene, name,
  how far, or the next chapter once that one is ticked) in the hero and the last call; the header's button is an ember pill.
**Third pass** (user: the continue card in the middle is not good; sign-in, sign-out and the inner pages need a better look). Replaces the card above:
- Hero set left; a returning reader gets one plain button with the chapter named beside it (`Resume.tsx`). Closing section: headline left,
  the reader's next three chapters right (`NextChapters.tsx`). `ContinueCard.tsx` removed.
- Avatar menu on every page (`AccountMenu.tsx`, `Account.tsx`): chapters read, the way back in, sign out. The landing page had no sign-out before.
  Signing out does a full load of `/sign-in?out=1`, which says the reader's place is saved; if it fails the menu says they are still signed in.
- Sign-in: scene one side, one action the other; names the chapter when it was reached from a chapter link.
- Chapter page: scene across the full width, title and subtitle split at the colon, contents by part with only the current part open and a
  ticked count, next chapter as a scene. Tables, code and note boxes rounded. Privacy page has a scene header.
- Local note: `.env.local` has BETTER_AUTH_URL on port 3000, so a server on 3100 answers sign-out with 403 "Invalid origin". Start it with
  `BETTER_AUTH_URL=http://localhost:3100 npx next start -p 3100`.
- `test-access.mjs`: the home check expects "Continue reading" and "40% read" (it expected "Read the book"; the wording changed on purpose).
- User said deploy: committed, pushed, `vercel deploy --prod` (2026-12-22).
- Chapter page (user: the sidebar did not scroll, and the banner pushed it down): contents now start under the top bar at full height, with the
  banner beside them. `overscroll-contain` removed from both side panels: it swallowed the wheel when a panel had nothing to scroll.
**The film on the front page** (user's idea): the 30 s film between the numbers and "The engine" (`Film.tsx`), poster first, nothing downloaded until
play, then with sound and the browser's controls; the poster returns at the end. Two copies in `public/film/` (1080p, 720p for phones) made from the
20 MB original. `proxy.ts` lets `.mp4` through without a session (it would have sent signed-out visitors to sign-in); `test-access` checks that.

## 2026-12-22: Daily update 8: models that sleep (engine Steps 90–97)

**Done:**
- **Chapter 25, "Models that sleep"** (`models-that-sleep.md`), 8 sections + summary, every number from the engine's build log, Step 97's losses
  and its bug included. It is Part VII, "Many models". **The vision is now Chapter 26**, Part VIII: S4–S7 on the scoreboard, Stage 10 done,
  sections say what was built and what was not. References updated in the other chapters, the preface and Chapter 1.
- **Appendix A:** 210 terms (+12). **B:** 30 files / 124 tests, new B.16, renumbered B.17–B.19, two more caught problems. **C:** 7 new rows.
- **Landing page:** a seventh card (full width), 97 build steps, "~$23" of GPU time (~$15.70 before + ~$7.40 estimated from machine hours).
- **Checks:** build and lint clean; `test:access` all passed on port 3100 (75 checks); landing page screenshot; server stopped by pid.
- **Committed (`163ebd9`) and deployed** the same day, on the user's word. The laptop numbers (Chapter 17) are still owed.

## 2026-12-23: Daily update 9: the night run and mixture of experts (engine Steps 99–106)

**Plan** (user: "please update the book as well"):
- **Chapter 26, "One copy of the weights"** (`one-layout-overnight.md`, Part VII, Steps 99–102): how the agent worked alone, the memory that stayed
  behind, one 4-bit layout instead of three, one user of the 7B (target missed), vLLM's sleep mode on 72 GB of RAM.
- **Chapter 27, "Mixture of experts"** (`mixture-of-experts.md`, new Part VIII, Steps 103–106): routing, MXFP4, sliding window, sinks, YaRN, harmony,
  routing in a CUDA graph, the lost scoreboard, the CUDA kernel.
- **The vision becomes Chapter 28**, Part IX: scoreboard, built rows, stage 11, every reference. "Later" notes in Chapters 24 and 25.
- **Appendices, landing page, part lists.** Concepts explained, not only results: the user asked for that depth in the study guide.
- **Checks:** lint, build, `test:access` on port 3100, a look at the new pages. Commit and deploy only on the user's word.

**Done:**
- **Chapters 26 and 27** written; the vision is Chapter 28 (Part IX). Numbers come from the engine's build log, Steps 99–106.
- **An engine fault told in §26.8:** `test_fair_steps` failed about every second time because of a real unfairness between models (Step 94). Found while
  writing, fixed in the engine (Step 106b) before this update went out.
- **Appendix A:** 226 terms (+16). **B:** 34 files / 148 tests, new B.17, renumbered B.18–B.20, three more caught problems. **C:** 12 new rows.
- **Landing page:** eighth card (Part VIII), 106 build steps, "~$29" of GPU time ($15.70 + $7.40 + $4.96 + $1.35).
- **Fixed on the way:** the code font drew `<|` as an arrow (ligatures are off in code now). A formula written as `$$…$$` on one line is set as small
  inline math: put the `$$` on their own lines.
- **Checks:** build and lint clean; `test:access` all passed on port 3100 (77 checks); new pages looked at on desktop, no sideways scroll on a phone;
  server stopped by pid.
- **Committed, pushed and deployed** on the user's word. The laptop numbers (Chapter 17) are still owed.

## 2026-12-24: The site becomes the engine's site, with the book inside (engine Step 118b)

**Plan** (user: design H, "Workbench for launch", picked from eight on a canvas; instabox shown as compute sponsor):
- **`/`** is the engine: big headline, install box (GPU or CPU), sponsor, four pieces of the engine's real code with a plain explanation, the
  results table with its losses, tools and docs, the book.
- **`/docs/<page>`** (public): the engine's six guides. **`/benchmarks`** (public): the results from the engine's README and how they were measured.
- **`/book`** (public): the landing page there was until now, unchanged but for its links. `/read/…` keeps its addresses and its sign-in.
  Old links like `/#contents` go on to `/book#contents`.
- **One source of truth:** `scripts/sync-engine.mjs` copies the guides, the results and the four code pieces from the engine repo into `content/engine/`
  (committed, so a deploy does not need the engine repo). It stops if a piece of code is not found any more.
- **Checks:** lint, build, `test:access` on port 3100 with new checks (public pages open without a cookie, book text still not), phone and desktop, dark theme.
- **Not live before the user's word.** `pip install ember-llm` and the public repo must exist first.

**Built** on the branch `engine-site` (not committed, not deployed):
- Pages as planned. Header: Docs, Benchmarks, Book on every page and on phones; GitHub on the engine's pages, sign-in on the book's.
  Sponsor on the front page, the benchmarks page and in the engine pages' footer, with instabox's own link (`rel="sponsored"`).
- Link previews: the engine's for the site, the book's own for `/book`. Sitemap and robots name the new pages.
- **Checks:** lint and build clean; `test:access` all passed on port 3100, with 19 new checks; in Chrome: GPU/CPU, Copy, the four code pieces, an old
  link to `/#contents`; no sideways scroll at seven widths from 320 to 1920; dark theme.
- Known: the first request for a guide that does not exist answers 200 with "not found" and `noindex`, the next ones 404 (Next.js streams it).
- **Before it goes live:** the package on PyPI and the public repo (GitHub links and `pip install` do not work yet), then the user's word.

## 2026-12-28: The site is rebuilt around coding agents (engine vision, change 6)

**Plan** (user: "the full website restructuring"; the design of 24 December, "Workbench", stays):
- **Front page**, new order: the line "The local engine for agents" with the install box; a real agent run, step by step; "why was this slow?" with a real report; what two models did with the tasks, also what failed; how to connect OpenCode;
  then the engine's code, speed against vLLM, models, the book.
- **Docs:** a new guide, Coding agents; all guides copied again (tool calling, the report). **Benchmarks:** the agent first, then vLLM.
- **Titles, link previews, footer:** the new line. **Book:** the vision chapter gets the new focus; `/book` stays.
- **Numbers:** `scripts/sync-engine.mjs` takes the agent run from the engine's result files, so the picture cannot drift from the data. No claim against Ollama or llama.cpp before that benchmark exists.
- **Checks:** lint, build, `test:access` on port 3100, phone and desktop, dark theme. **Not deployed:** goes live with 0.1.0, on the user's word.

### Second round, the same day (user: richer backgrounds; the book not on a landing page of its own; docs with Mintlify)

- **One front page.** The film and the way in of `/book` move into a book section on `/`; the list of chapters with the reader's ticks, and the live totals, are inside the book, at `/read` (user: not on the landing page); `/book` forwards to `/#book`. Dropped: its hero, numbers, six-jobs stage, part cards and build steps, which repeat the rest.
- **Backgrounds:** the film's scenes carry the page: hills behind the headline, night and fire behind the two reading times, contours, smoke, coals. Quiet light sections between them for the tables.
- **Docs:** `mintlify/` (`docs.json`, `index.mdx`, and the engine's guides written by `sync-engine.mjs`). Preview: `npm run docs`, port 3200. Live: Mintlify's free plan, shown under `/docs` by rewrites (`DOCS_ORIGIN`).
  Needs the user: a Mintlify account with this repo connected. The site's own `/docs` pages go; a copy is in `~/Documents/ember-night-stage12/old-docs-pages/`.
- **A comparison leaves the front page:** gpt-oss-20b editing a text, 166 against 93 tokens/s. vLLM's `suffix` method reached 162 there (engine log, Step 111b). The engine's README gets the same correction.
- **Checks:** lint and build clean; `test:access` on a production build, 89 of 89 (its check for the chapter list now looks at `/read`, and that `/` does not have it); Mintlify's `validate` and `broken-links` clean; looked at in light, dark, 1280 and 390 wide. **Live with the guides of 0.1.0rc12 (2027-01-02, on the user's word).

## 2027-01-02: Guides of 0.1.0rc12

Reading ahead while the user types, `ember logs --totals`, the new log lines, the order of an agent's prompt.**

### Third round, the same day (user: nine fixes, then the hero again)

- **Hero:** two dark pictures were refused (the film's hills; a field of tokens replaying the agent run). Now the design chosen on 24 December (H): paper, very large type, install box; new is the warm dawn at the lower edge.
- **What the front page needs:** hero, Read once, Slow, Connect, speed, book. Gone from it: the tool-call table (it is on `/benchmarks`), the film (`Film.tsx` stays, unused), the list of models (one line now), the code (moved to `/read`).
- **Connect:** four ways (OpenCode, another agent, your own code, just chat), each in numbered steps with one thing to copy. The commands are copied from the guides by `sync-engine.mjs`. Tried: the settings with OpenCode 2.6.7 (one simple question), the Python and curl examples.
- **The book is `/read` again a page of its own:** the cover from design H (it opens under the pointer), the way in, the chapters, three pieces of code beside plain words. `/book` forwards there. The sign-in button and the account show only there and in chapters.
- **"The book does not open":** sign-in on this machine works only on port **3000** (`BETTER_AUTH_URL`, and the GitHub app's callback). The site ran on 3100, so GitHub sign-in answered 403. Run it on 3000.
- **Docs:** Inter instead of Geist, larger type and more air (`mintlify/style.css`), a new guide for chat and apps, fields and requirements as tables. Mintlify's site: `ember-a5b4d63b.mintlify.site`, from `main`. It needs the address `ember.theskilledguru.com/docs` set in Mintlify before `/docs` works there.
- **Pushed to `main`** on the user's word: `mintlify/` only. A push to `main` also deploys the site on Vercel.

### Fourth round, the same day (user: a premium background, better text structure, a better Connect, docs with proper font and borders)

- **The user's browser is in dark mode.** The third round was judged mostly in light. From now on every design is looked at in dark, 1920 wide, first.
- **Front page, one dark look in both themes:** a silk of ember light (made by a shader, `assets/art/silk-*.webp`), centred headline, install window. Then three bordered cards (reads only what is new, tells you why it was slow, side by side with vLLM), Connect, the book's cover. `/read`, `/benchmarks` and sign-in use the same pictures.
- **Connect:** one window with four choices. OpenCode now needs one command, `ember connect opencode` (new in the engine, Step 120g).
- **Docs:** Geist again, as on the site; text 17 px; one thin frame around code instead of a box in a box; framed tables with a head (`mintlify/style.css`).
- **Checks:** lint, types and build clean; `test:access` all passed on a production build; no sideways scroll from 320 to 1920; `/docs` through the rewrite answers; the sign-in button reaches GitHub's login (a whole login not tried); Mintlify's `validate` and `broken-links` clean. **Not committed, not deployed; Mintlify still shows the first version.**
- **Before it goes live:** a published Ember that has `ember connect` (rc3 does not).

### Live, 28 December (user: design liked, "make the full ember.theskilledguru.com live")

- rc4 is on PyPI with `ember connect`, and the engine's repo is public, so the commands and links on the site work.
- `sync-engine.mjs` reads the engine's new folders; the full results now come from `benchmarks/README.md` alone.
- `DOCS_ORIGIN` is set on Vercel; `/docs` is Mintlify behind our own address. The `ember` CNAME stays with Vercel.

## New headline (2026-12-28, chosen by the user after the second research)

"Run coding agents on your own GPU", and under it "Know why when something goes wrong." It replaces "The local engine for agents", which promised a difference to vLLM and SGLang that Ember does not have. Changed: front page, page titles, share picture (its title now breaks evenly), footer, access test. Looked at locally in dark mode, 1920 and 500 wide. The vision chapter in the book has the new line too. Live on 28 December, on the user's word.

## Share picture like the front page (2026-12-28)

The user wants the link preview to look like the front page's hero, not the hills. `lib/preview.tsx`: the silk light (as a JPEG, the image renderer takes no WebP), logo and headline centred. Check on this machine; deploy only on the user's word.

## Daily update 8: Chapters 28 to 30, and rc5 (2026-12-28, on the user's word)

- **New Part IX, "Guesses, strangers and agents":** Chapter 28 guessing on the GPU (engine Steps 107–111), Chapter 29 the package, tool calls and the agent tests (Steps 112–121), Chapter 30 Qwen3.5 and saved states (Steps 123–125). The plan is Chapter 31 now, in Part X; every reference to it moved along. Numbers checked against the engine's log.
- **Also:** eleven new glossary entries; Appendix B with a new B.18 (51 files, 229 tests now); Appendix C with the new measurements; the preface no longer says that no GPU is needed.
- **Site and docs:** a new guide, Memory; models, coding agents and benchmarks from rc5, the llama.cpp losses included; the prefix-cache code on `/read` has a new part and a note for it.
- **Checks:** lint, build, `test:access` all passed on a production build; Mintlify without broken links or anchors; `/read` and `/benchmarks` looked at in dark mode, 1920 wide.

## 2026-12-29: Guides of 0.1.0rc6

The guides and the results from the engine (`scripts/sync-engine.mjs`): room for agents without settings, 4 bits where 16 only just fit, what 4 bits cost, the comparison with llama.cpp and Ollama. No new chapter.

## Ember Hub on the front page (2027-01-01)

A section between Connect and the book (`components/site/Hub.tsx`): what Ember Hub does, marked as beta. No link, because it has no public address yet. It says that the Hub runs models on Ember, with vLLM as an option. Live with the guides of 0.1.0rc12 (2027-01-02, on the user's word).

## 2027-01-02: Guides of 0.1.0rc12

Reading ahead while the user types, `ember logs --totals`, the new log lines, the order of an agent's prompt.

## 2027-01-02: A link to Ember Hub

The Hub has its address now, https://ember-hub.theskilledguru.com. Its section on the front page has a button to it, and says that it is in beta with accounts by invitation. Live on the user's word.

Later the same day (the user wanted it in a better place): **Hub** in the menu of every page (not on phones under 430 pixels, where there is no room) and in the footer, and its section moved up, before Connect.
