# The Ember book: plan

**What:** a complete book, *Building an LLM Inference Engine from Scratch*. It tells the whole story of building
Ember (repo `ember`, called `inference-engine` until 2026-12-14) chapter by chapter, with every decision, test, experiment, result and concept. It is
read on a private website modelled on Manning's liveBook. It is for the author first, then colleagues.

**Decided (2026-12-13):**
- **Web first.** PDF and a printed edition later, from the same Markdown chapters.
- **Next.js on Vercel**, online, private: nothing is readable without signing in.
- **Sign in with GitHub, with an allowlist** of GitHub accounts (by numeric user id, which never changes): the
  author only for now, colleagues later by adding their ids.
- **This separate private repo** for the site and the chapters.
- **Updated at the end of each working day**, from that day's build-log entries.

## Architecture

| Part | Choice | Why |
|---|---|---|
| Framework | Next.js (App Router), TypeScript | as decided; static rendering of chapters is fast |
| Chapters | Markdown files in `content/` (one per chapter, front matter for title, part, order) | one source for web now and PDF/print later; easy to diff and update daily |
| Rendering | remark/rehype: GitHub-flavoured Markdown (tables), syntax-highlighted code (Shiki), math (KaTeX) for formulas like perplexity and KL | the build log already uses tables, code and formulas |
| Auth | Better Auth, GitHub provider, allowlist checked when an account is created *and* on every page | users and sessions in our own database, no extra vendor dashboard |
| Database | Postgres (Neon, free tier, via Vercel Marketplace) | sessions, plus **reading progress** (last chapter and section per user, synced across devices) |
| Protection | `proxy.ts` sends visitors without a session cookie to the sign-in page; every page and API route checks the real session and the allowlist | the guidance: cookie check at the edge, real check in the page |
| Search | a search index built at build time, searched in the browser | no extra service; the book is small enough |

## Reader features (liveBook-style)

**First version:**
- table of contents sidebar (parts, chapters, sections);
- chapter pages with section anchors;
- previous / next chapter;
- **"continue where you left off"** (saved per user);
- progress bar per chapter;
- full-text search;
- light/dark mode;
- readable typography for long reading, code blocks with copy buttons, tables, formulas;
- a glossary page (from CONCEPTS.md) with terms linked from the chapters.

**Later:** highlights and notes, bookmarks, the PDF download, colleague accounts.

## Book outline (draft, to refine as chapters are written)

- **Front matter:** preface (why build an engine, Ember's vision), how to read this book, the hardware used.
- **Part I: A working engine**
  1. What an inference engine does
  2. The transformer from scratch
  3. Tokenizer, sampling and chat templates
  4. An OpenAI-compatible server
- **Part II: Measuring**
  5. Benchmarks and where time goes
- **Part III: Fitting and speeding up**
  6. Int8 weights
  7. Prefix caching
  8. Continuous batching
  9. Speculative decoding
- **Part IV: Down to the hardware**
  10. A Rust core and SIMD
  11. Int8 prompts with AVX-VNNI
  12. The GGUF format
  13. 4-bit kernels
  14. Matching llama.cpp: threads, clocks and heat
  15. Beating llama.cpp on prompts: the interleaved layout
  16. Shipping it: Docker
- **Part V: Where Ember goes next:** 17. Vision and roadmap
- **Appendices:** A. glossary, B. every test, C. every experiment with results, D. how we benchmark.

Each chapter:
- opens with "what you'll learn" and the key concepts;
- explains the idea before the code;
- shows the code and the tests that prove it right;
- gives the experiments and their numbers (with the conditions);
- covers the mistakes and dead ends (they teach as much);
- ends with a summary.

## Milestones

1. **Site skeleton, locally:** Next.js, Markdown rendering, table of contents, reader layout, one sample chapter.
2. **Auth and progress, locally:** Better Auth with GitHub, the allowlist, a local Postgres or a Neon dev branch,
   reading progress.
3. **First deploy**, after the author's OK. This step needs:
   - a GitHub OAuth app (the author creates it on GitHub; the secret is passed safely, never pasted in chat);
   - a Neon database through Vercel;
   - a Vercel project (`vercel` CLI, already logged in).
4. **Writing:** chapters in order, a few per session, from the build log, CONCEPTS, VISION, the code and the
   experiment results.
5. **Daily updates:** at each day's end, that day's work goes into the right chapters, and new terms into the
   glossary.

## Log

Work on this repo is logged in [LOG.md](LOG.md) before it is done, like the engine's build log.
