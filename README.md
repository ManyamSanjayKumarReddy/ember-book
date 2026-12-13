# Ember: the book

*Building an LLM Inference Engine from Scratch*: the story of building [Ember](https://github.com/ManyamSanjayKumarReddy/inference-engine),
chapter by chapter, read on a private website. Plan: [docs/PLAN.md](docs/PLAN.md) · work log: [docs/LOG.md](docs/LOG.md).

## Layout

| Path | What |
|---|---|
| `content/outline.ts` | The whole book in order (parts, chapters); unwritten chapters show as "not written yet" |
| `content/chapters/<slug>.md` | One chapter per file: Markdown with tables, code, math (`$$ … $$`) |
| `lib/book.ts` | Reads and renders chapters (unified: GFM, KaTeX, Shiki), sections for search |
| `lib/access.ts` | The gate every content page and API route passes through |
| `app/read/[slug]` | The reader: contents sidebar, chapter, "on this page", previous/next |
| `app/api/search` | The search index (readers only) |

## Run locally

```bash
npm install
npm run dev                      # http://localhost:3000 (content visible locally only)
npm run build && BOOK_LOCAL_PREVIEW=1 npm start   # production build, locally
```

Book content is never part of a prerendered page: every page that shows it checks the reader on each request.
