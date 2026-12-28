import { LookInside, type Part } from "@/components/site/LookInside";
import { getToc } from "@/lib/book";
import { getCode } from "@/lib/engine";

/** Pieces of the engine's code: each sentence is about the next so many lines. */
const PARTS: { id: "prefix" | "sampler" | "accept"; question: string; slug: string; notes: [string, number][] }[] = [
  {
    id: "prefix",
    question: "How does it remember?",
    slug: "prefix-caching",
    notes: [
      ["Look up which parts of this prompt were read before.", 1],
      ["Keep the last token out: it is always worked out again, because the next word depends on it.", 3],
      ["Some models, such as Qwen3.5, can only go on from a place where their state was saved. For them, step back to the last such place.", 7],
      ["Nothing known? Then start from the beginning.", 2],
      ["Otherwise take over the known parts, and read on from where they end.", 3],
    ],
  },
  {
    id: "sampler",
    question: "How does it choose a word?",
    slug: "tokenizer-sampling-chat",
    notes: [
      ["Only if you asked for the likeliest words (top_p):", 1],
      ["put all the words in order, the likeliest first,", 1],
      ["and add up their chances, one after the other.", 1],
      ["Once the words so far reach the share you asked for, the rest get no chance.", 3],
      ["Put the words back in their old order. One of those that are left is drawn next.", 1],
    ],
  },
  {
    id: "accept",
    question: "How does it guess ahead?",
    slug: "speculative-decoding",
    notes: [
      ["Ember has guessed several words, and the model has checked them all in one step. Start with none accepted.", 1],
      ["Go on for as long as the guess is what the model itself would have written.", 2],
      ["Keep the right guesses, and add one word of the model’s own.", 1],
    ],
  },
];

/** The highlighted lines, shared out among the sentences about them. */
function rows({ notes, id }: (typeof PARTS)[number], html: string): [string, string][] {
  const lines = html.slice(html.indexOf("<code>") + 6, html.lastIndexOf("</code>")).trimEnd().split("\n");
  if (lines.length !== notes.reduce((a, [, n]) => a + n, 0)) throw new Error(`The code piece "${id}" has changed: read it again and adjust its notes in components/site/CodeSample.tsx`);
  let at = 0;
  return notes.map(([words, n]) => [words, lines.slice(at, (at += n)).join("\n")]);
}

/** A taste of the book, without a sign-in: three questions, answered by the engine's own code with plain words beside it. */
export async function CodeSample() {
  const [code, toc] = await Promise.all([getCode(), getToc()]);
  const parts: Part[] = PARTS.map((p) => ({
    id: p.id,
    question: p.question,
    file: code[p.id].file,
    rows: rows(p, code[p.id].html),
    slug: p.slug,
    chapter: toc.find((c) => c.slug === p.slug)?.label ?? "",
  }));
  return <LookInside parts={parts} />;
}
