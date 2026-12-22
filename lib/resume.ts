import type { TocEntry } from "@/lib/book";

export type Place = { chapter: TocEntry; ratio: number; upNext: boolean };
type Row = { slug: string; ratio: number; finished: boolean };

/**
 * Where a returning reader picks up: the last chapter they opened or, once they have ticked it, the next one they have
 * not ticked. `rows` is their progress, latest first (lib/progress.ts). null: nothing opened yet, or everything read.
 */
export function resumeAt(written: TocEntry[], rows: Row[]): Place | null {
  const row = rows.find((r) => written.some((c) => c.slug === r.slug));
  if (!row) return null;
  const i = written.findIndex((c) => c.slug === row.slug);
  if (!row.finished) return { chapter: written[i], ratio: row.ratio, upNext: false };
  const done = new Set(rows.filter((r) => r.finished).map((r) => r.slug));
  const next = written.slice(i + 1).find((c) => !done.has(c.slug));
  return next ? { chapter: next, ratio: 0, upNext: true } : null;
}
