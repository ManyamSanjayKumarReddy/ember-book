import type { StaticImageData } from "next/image";

import batch from "@/assets/art/batch.webp";
import cache from "@/assets/art/cache.webp";
import circuit from "@/assets/art/circuit.webp";
import coals from "@/assets/art/coals.webp";
import contours from "@/assets/art/contours.webp";
import cores from "@/assets/art/cores.webp";
import fire from "@/assets/art/fire.webp";
import hills from "@/assets/art/hills.webp";
import lines from "@/assets/art/lines.webp";
import night from "@/assets/art/night.webp";
import silkHero from "@/assets/art/silk-hero.webp";
import silkLow from "@/assets/art/silk-low.webp";
import silkSide from "@/assets/art/silk-side.webp";
import smoke from "@/assets/art/smoke.webp";
import stream from "@/assets/art/stream.webp";

/** The video's scenes (docs/LOG.md, 2026-12-22), and the site's own ember light (`silk`, 2026-12-28). */
export const ART = { batch, cache, circuit, coals, contours, cores, fire, hills, lines, night, silkHero, silkLow, silkSide, smoke, stream };

/** Each part has a scene that says what it is about; a chapter with a better one of its own uses that. */
const PARTS: [string, StaticImageData][] = [
  ["Front matter", hills],
  ["Part I:", contours],
  ["Part II:", lines],
  ["Part III:", batch],
  ["Part IV:", circuit],
  ["Part V:", cache],
  ["Part VI:", cores],
  ["Part VII:", night],
  ["Part VIII:", coals],
  ["Part IX:", hills],
  ["Appendices", smoke],
];
const CHAPTERS: Record<string, StaticImageData> = {
  "openai-compatible-server": stream,
  "int8-weights": cores,
  "prefix-caching": cache,
  "speculative-decoding": stream,
  "gguf-format": cache,
  "matching-llama-cpp": coals,
  "beating-llama-cpp-prompts": fire,
  "closing-the-gap": stream,
  "our-own-cuda-kernel": circuit,
  "level-with-vllm": batch,
  "one-layout-overnight": smoke,
};

export const partArt = (part: string) => PARTS.find(([p]) => part.startsWith(p))?.[1] ?? smoke;
export const chapterArt = (slug: string, part: string) => CHAPTERS[slug] ?? partArt(part);
