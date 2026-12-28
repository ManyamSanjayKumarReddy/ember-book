// Renders every chapter's Markdown to HTML once, at build time (run by `prebuild` and `predev`).
//
// Why: rendering at request time meant the first chapter opened on a fresh server instance waited ~3.3 s for Shiki
// (the code highlighter) to load its engine, grammars and themes; Vercel stops idle instances, so readers hit that
// often. Now the server only reads content/.rendered/<slug>.json (see lib/book.ts, getChapter).
//
// Output per chapter: { title, summary, html, headings, sections, words }.

import fs from "node:fs/promises";
import path from "node:path";

import matter from "gray-matter";
import { toString } from "hast-util-to-string";
import rehypeKatex from "rehype-katex";
import rehypeShiki from "@shikijs/rehype";
import rehypeSlug from "rehype-slug";
import rehypeStringify from "rehype-stringify";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import remarkParse from "remark-parse";
import remarkRehype from "remark-rehype";
import { unified } from "unified";

const ROOT = path.join(path.dirname(new URL(import.meta.url).pathname), "..");
const SRC = path.join(ROOT, "content", "chapters");
const OUT = path.join(ROOT, "content", ".rendered");

/** Collects h2/h3 headings (after rehype-slug gave them ids) and the plain text of each section, for search. */
function collect(headings, sections) {
  return () => (tree) => {
    let current = { id: "", title: "", text: "" };
    sections.push(current);
    for (const node of tree.children) {
      if (node.type === "element" && (node.tagName === "h2" || node.tagName === "h3")) {
        const id = String(node.properties?.id ?? "");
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

async function render(source) {
  const { content, data } = matter(source);
  const headings = [];
  const sections = [];
  const file = await unified()
    .use(remarkParse)
    .use(remarkGfm)
    .use(remarkMath)
    .use(remarkRehype)
    .use(rehypeSlug)
    .use(collect(headings, sections))
    .use(rehypeKatex)
    .use(rehypeShiki, { themes: { light: "github-light", dark: "github-dark" }, defaultColor: false, fallbackLanguage: "text" })
    .use(rehypeStringify)
    .process(content);
  return {
    title: data.title === undefined ? null : String(data.title),
    summary: String(data.summary ?? ""),
    html: String(file),
    headings,
    sections: sections.filter((s) => s.text.trim() || s.title),
    words: content.split(/\s+/).filter(Boolean).length,
  };
}

const t0 = performance.now();
await fs.rm(OUT, { recursive: true, force: true });
await fs.mkdir(OUT, { recursive: true });
const files = (await fs.readdir(SRC)).filter((f) => f.endsWith(".md")).sort();
for (const f of files) {
  const out = await render(await fs.readFile(path.join(SRC, f), "utf8"));
  await fs.writeFile(path.join(OUT, f.replace(/\.md$/, ".json")), JSON.stringify(out));
}
// The engine's part of the site (content/engine, copied by scripts/sync-engine.mjs).
const ENGINE = path.join(ROOT, "content", "engine");
await fs.mkdir(path.join(OUT, "engine"), { recursive: true });
await fs.writeFile(path.join(OUT, "engine", "benchmarks.json"), JSON.stringify(await render(await fs.readFile(path.join(ENGINE, "benchmarks.md"), "utf8"))));
const code = JSON.parse(await fs.readFile(path.join(ENGINE, "code.json"), "utf8"));
for (const c of Object.values(code)) c.html = (await render(`\`\`\`${c.lang}\n${c.code}\n\`\`\``)).html;
await fs.writeFile(path.join(OUT, "engine", "code.json"), JSON.stringify(code));
console.log(`rendered ${files.length} chapters to content/.rendered in ${Math.round(performance.now() - t0)} ms`);
