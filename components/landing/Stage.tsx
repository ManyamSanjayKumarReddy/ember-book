"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Art } from "@/components/Art";
import { Mark } from "@/components/Mark";
import { ART } from "@/lib/art";

const SCENES = [
  { word: "Load", art: ART.hills, slug: "the-transformer-from-scratch", text: "Llama, Mistral, Qwen and SmolLM models, from Hugging Face files or llama.cpp's GGUF." },
  { word: "Quantize", art: ART.cores, slug: "four-bit-on-the-gpu", text: "Int8 and 4-bit weights: a fraction of the memory, and faster answers." },
  { word: "Batch", art: ART.batch, slug: "continuous-batching", text: "Everyone's next word in one pass over the weights, with people joining and leaving at any step." },
  { word: "Cache", art: ART.cache, slug: "many-users-paged-kv", text: "A paged KV cache, and prompts that begin the same way share the work already done." },
  { word: "Compute", art: ART.circuit, slug: "rust-and-simd", text: "Our own kernels: Rust and AVX-VNNI on the CPU, Triton and CUDA on the GPU." },
  { word: "Stream", art: ART.stream, slug: "openai-compatible-server", text: "Word by word, through an API any OpenAI client can talk to." },
];

/**
 * The video's device: the logo stays put while the word beside it and the scene behind it change. Moves on by itself
 * every few seconds until the reader points at it, focuses it or picks a word; never by itself with reduced motion.
 */
export function Stage() {
  const [at, setAt] = useState(0);
  const [held, setHeld] = useState(false);
  const [picked, setPicked] = useState(false);
  useEffect(() => {
    if (held || picked || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const id = setInterval(() => setAt((i) => (i + 1) % SCENES.length), 2600);
    return () => clearInterval(id);
  }, [held, picked]);
  const now = SCENES[at];
  return (
    <div
      className="on-dark relative isolate flex min-h-[30rem] flex-col overflow-hidden rounded-[32px] sm:min-h-[34rem]"
      onPointerEnter={() => setHeld(true)}
      onPointerLeave={() => setHeld(false)}
      onFocus={() => setHeld(true)}
      onBlur={() => setHeld(false)}
    >
      {SCENES.map((s, i) => (
        <span key={s.word} className={`absolute inset-0 -z-10 transition-opacity duration-300 ${i === at ? "opacity-100" : "opacity-0"}`} aria-hidden>
          <Art src={s.art} className={i === at ? "stage-push" : ""} />
        </span>
      ))}
      <span className="stage-shade absolute inset-0 -z-10" aria-hidden />

      <div className="flex flex-1 flex-col justify-center px-6 pt-12 sm:px-14">
        <p className="flex items-center gap-4 sm:gap-6">
          <Mark className="mark-glow h-16 sm:h-28" />
          <span key={now.word} className="stage-word display text-6xl leading-none sm:text-8xl lg:text-9xl">
            {now.word}
          </span>
        </p>
        <p className="mt-6 min-h-[5.5rem] max-w-xl text-lg leading-relaxed text-white/85 sm:mt-8 sm:min-h-[4rem] sm:text-xl">
          {now.text}{" "}
          <Link href={`/read/${now.slug}`} className="whitespace-nowrap font-medium text-[#ffc48a] underline-offset-4 hover:underline">
            Read how
          </Link>
        </p>
      </div>

      <div className="grid grid-cols-3 gap-x-4 px-6 pb-6 sm:grid-cols-6 sm:px-14 sm:pb-10">
        {SCENES.map((s, i) => (
          <button
            key={s.word}
            onClick={() => {
              setAt(i);
              setPicked(true);
            }}
            aria-pressed={i === at}
            className={`border-t-2 pb-2 pt-3 text-left font-medium tracking-[-0.02em] transition-colors duration-200 ${
              i === at ? "border-[#ff7434] text-white" : "border-white/25 text-white/65 hover:border-white/60 hover:text-white"
            }`}
          >
            {s.word}
          </button>
        ))}
      </div>
    </div>
  );
}
