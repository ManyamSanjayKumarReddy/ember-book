import "server-only";

import fs from "node:fs/promises";
import path from "node:path";

import { cacheLife } from "next/cache";

import { OUTLINE, type OutlineChapter } from "@/content/outline";

const CHAPTER_DIR = path.join(process.cwd(), "content", "chapters");
// Chapters rendered to HTML at build time by scripts/render-chapters.mjs (prebuild / predev).
const RENDERED_DIR = path.join(process.cwd(), "content", ".rendered");

export type Heading = { depth: 2 | 3; id: string; text: string };
export type Section = { id: string; title: string; text: string };

export type TocEntry = OutlineChapter & { part: string; written: boolean };

export type Chapter = TocEntry & {
  summary: string;
  html: string;
  headings: Heading[];
  sections: Section[];
  words: number;
};

/** Every chapter of the outline, in order, with whether its text exists yet. */
export async function getToc(): Promise<TocEntry[]> {
  "use cache";
  cacheLife("max");
  const files = new Set(await fs.readdir(CHAPTER_DIR).catch(() => [] as string[]));
  return OUTLINE.flatMap((part) =>
    part.chapters.map((c) => ({ ...c, part: part.title, written: files.has(`${c.slug}.md`) })),
  );
}

/** One chapter as HTML. Rendered once at build time (scripts/render-chapters.mjs): the server only reads a JSON
 * file, so no Markdown, KaTeX or Shiki work happens when a reader opens a chapter, even on a fresh instance. */
export async function getChapter(slug: string): Promise<Chapter | null> {
  "use cache";
  cacheLife("max");
  const toc = await getToc();
  const entry = toc.find((c) => c.slug === slug);
  if (!entry?.written) return null;

  const file = path.join(RENDERED_DIR, `${slug}.json`);
  const raw = await fs.readFile(file, "utf8").catch(() => {
    throw new Error(`${file} is missing: run "node scripts/render-chapters.mjs" (npm runs it before dev and build)`);
  });
  const r = JSON.parse(raw) as Omit<Chapter, keyof TocEntry> & { title: string | null };
  return { ...entry, ...r, title: r.title ?? entry.title };
}

/** Minutes to read each written chapter (230 words a minute), from the build-time word counts. */
export async function getReadingMinutes(): Promise<Record<string, number>> {
  "use cache";
  cacheLife("max");
  const out: Record<string, number> = {};
  for (const c of (await getToc()).filter((c) => c.written)) {
    const ch = await getChapter(c.slug);
    if (ch) out[c.slug] = Math.max(1, Math.round(ch.words / 230));
  }
  return out;
}

/** The chapters before and after `slug` that have been written. */
export async function getNeighbours(slug: string): Promise<{ prev?: TocEntry; next?: TocEntry }> {
  const written = (await getToc()).filter((c) => c.written);
  const i = written.findIndex((c) => c.slug === slug);
  return { prev: i > 0 ? written[i - 1] : undefined, next: i >= 0 ? written[i + 1] : undefined };
}

export type SearchDoc = { id: string; slug: string; chapter: string; label?: string; section: string; text: string };

/** Search documents: one per section of every written chapter. */
export async function getSearchDocs(): Promise<SearchDoc[]> {
  "use cache";
  cacheLife("max");
  const docs: SearchDoc[] = [];
  for (const entry of (await getToc()).filter((c) => c.written)) {
    const ch = await getChapter(entry.slug);
    if (!ch) continue;
    for (const s of ch.sections) {
      docs.push({
        id: `${ch.slug}#${s.id}`,
        slug: ch.slug,
        chapter: ch.title,
        label: ch.label,
        section: s.title || ch.title,
        text: s.text.replace(/\s+/g, " ").trim(),
      });
    }
  }
  return docs;
}

export function chapterName(c: { label?: string; title: string }): string {
  if (!c.label) return c.title;
  return /^\d+$/.test(c.label) ? `Chapter ${c.label}: ${c.title}` : `Appendix ${c.label}: ${c.title}`;
}

/** "Chapter 18", "Appendix D", or the part for a chapter without a number. */
export function chapterLabel(c: { label?: string; part: string }): string {
  if (!c.label) return c.part;
  return /^\d+$/.test(c.label) ? `Chapter ${c.label}` : `Appendix ${c.label}`;
}

/** A title and its subtitle: "Onto the GPU", "a reference path and…". */
export function splitTitle(title: string): [string, string | null] {
  const i = title.indexOf(": ");
  return i < 0 ? [title, null] : [title.slice(0, i), title.slice(i + 2)];
}
