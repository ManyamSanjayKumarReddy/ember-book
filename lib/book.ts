import "server-only";

import fs from "node:fs/promises";
import path from "node:path";

import matter from "gray-matter";
import type { Element, Root } from "hast";
import { toString } from "hast-util-to-string";
import { cacheLife } from "next/cache";
import rehypeKatex from "rehype-katex";
import rehypeShiki from "@shikijs/rehype";
import rehypeSlug from "rehype-slug";
import rehypeStringify from "rehype-stringify";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkParse from "remark-parse";
import remarkRehype from "remark-rehype";
import { unified } from "unified";

import { OUTLINE, type OutlineChapter } from "@/content/outline";

const CHAPTER_DIR = path.join(process.cwd(), "content", "chapters");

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

/** Collects h2/h3 headings (after rehype-slug gave them ids) and the plain text of each section, for search. */
function collect(headings: Heading[], sections: Section[]) {
  return () => (tree: Root) => {
    let current: Section = { id: "", title: "", text: "" };
    sections.push(current);
    for (const node of tree.children) {
      if (node.type === "element" && (node.tagName === "h2" || node.tagName === "h3")) {
        const id = String((node as Element).properties?.id ?? "");
        const text = toString(node);
        headings.push({ depth: node.tagName === "h2" ? 2 : 3, id, text });
        current = { id, title: text, text: "" };
        sections.push(current);
      } else if (node.type === "element") {
        current.text += " " + toString(node);
      }
    }
  };
}

/** One chapter, rendered to HTML. Rendered once per deployment (the text only changes when we redeploy). */
export async function getChapter(slug: string): Promise<Chapter | null> {
  "use cache";
  cacheLife("max");
  const toc = await getToc();
  const entry = toc.find((c) => c.slug === slug);
  if (!entry?.written) return null;

  const source = await fs.readFile(path.join(CHAPTER_DIR, `${slug}.md`), "utf8");
  const { content, data } = matter(source);
  const headings: Heading[] = [];
  const sections: Section[] = [];

  const file = await unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkMath)
    .use(remarkRehype)
    .use(rehypeSlug)
    .use(collect(headings, sections))
    .use(rehypeKatex)
    .use(rehypeShiki, {
      themes: { light: "github-light", dark: "github-dark" },
      defaultColor: false,
      fallbackLanguage: "text",
    })
    .use(rehypeStringify)
    .process(content);

  return {
    ...entry,
    title: String(data.title ?? entry.title),
    summary: String(data.summary ?? ""),
    html: String(file),
    headings,
    sections: sections.filter((s) => s.text.trim() || s.title),
    words: content.split(/\s+/).filter(Boolean).length,
  };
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
