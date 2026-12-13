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
