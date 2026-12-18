import Link from "next/link";
import { Suspense } from "react";

import { Arrow } from "@/components/landing/Arrow";
import { BookContents } from "@/components/landing/BookContents";
import { GitHubStars } from "@/components/landing/GitHubStars";
import { LivePanel } from "@/components/landing/LivePanel";
import { Footer } from "@/components/landing/Footer";
import { Reveal } from "@/components/landing/Reveal";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { SignInButton } from "@/components/SignInButton";
import { BOOK_SUBTITLE, BOOK_TITLE } from "@/content/outline";
import { getReader } from "@/lib/access";
import { getReadingMinutes, getToc, type TocEntry } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";

/**
 * The public front page. Everything here is static (prerendered, served from the CDN) except three small holes that
 * stream in: the header's sign-in / avatar, the buttons (signed in or not), and the ticks in the contents.
 */
export default async function Home() {
  const [toc, minutes] = await Promise.all([getToc(), getReadingMinutes()]);
  const written = toc.filter((c) => c.written);
  const first = written[0];

  return (
    <>
      <SiteHeader />

      <main className="overflow-x-clip">
        {/* Hero */}
        <section className="hero-glow relative px-6 pb-20 pt-36 text-center sm:pt-44">
          <div className="mx-auto flex max-w-4xl flex-col items-center">
            <Reveal>
              <span className="inline-flex items-center gap-2 rounded-full border border-line bg-paper/70 px-3.5 py-1.5 text-xs font-medium text-muted shadow-xs backdrop-blur">
                <span className="h-1.5 w-1.5 rounded-full bg-accent" />
                A free book · {written.length} chapters and appendices
              </span>
            </Reveal>
            <Reveal delay={80}>
              <h1 className="mt-7 text-4xl leading-[1.05] tracking-tight sm:text-6xl lg:text-7xl">
                Build an LLM inference engine <span className="ember-text">from scratch</span>
              </h1>
            </Reveal>
            <Reveal delay={160}>
              <p className="mx-auto mt-6 max-w-2xl text-lg leading-relaxed text-muted sm:text-xl">
                {BOOK_SUBTITLE}. Every step written down before it was done, measured after, and checked against Hugging Face
                and llama.cpp.
              </p>
            </Reveal>
            <Reveal delay={240} className="mt-10 flex flex-col items-center gap-5">
              <div className="flex flex-wrap items-center justify-center gap-3">
                <Suspense fallback={<StartLink slug={first?.slug} />}>
                  <PrimaryAction toc={toc} />
                </Suspense>
                <GitHubStars large />
              </div>
              <Suspense fallback={null}>
                <FreeNote />
              </Suspense>
            </Reveal>
          </div>
        </section>

        {/* Numbers */}
        <section className="px-4">
          <div className="mx-auto grid max-w-6xl grid-cols-2 gap-3 lg:grid-cols-4">
            {[
              ["1.2–1.4×", "faster than llama.cpp on prompts", "Same model files, same laptop CPU (Chapter 15)"],
              ["107%", "of vLLM's speed for one user, same GPU", "bf16 on an L4; ahead on real code too (Chapter 23)"],
              ["$10.22", "of rented GPU time so far", "An L4 by the second, nothing left running"],
              ["14 GB", "laptop, no GPU", "Where all of it started"],
            ].map(([big, what, note], i) => (
              <Reveal key={big} delay={i * 90} className="lift rounded-3xl border border-line bg-panel/60 p-5 sm:p-6">
                <p className="text-3xl tracking-tight tabular-nums sm:text-4xl">{big}</p>
                <p className="mt-2 font-medium">{what}</p>
                <p className="mt-1 text-xs text-muted sm:text-sm">{note}</p>
              </Reveal>
            ))}
          </div>
        </section>

        {/* The engine */}
        <section id="engine" className="mx-4 mt-24 scroll-mt-20 rounded-[40px] bg-panel px-6 py-20 sm:px-10">
          <div className="mx-auto grid max-w-6xl items-center gap-14 md:grid-cols-2 lg:gap-20 [&>*]:min-w-0">
            <div>
              <Reveal>
                <p className="text-sm font-medium uppercase tracking-widest text-accent">The engine</p>
                <h2 className="mt-4 text-4xl leading-[1.1] tracking-tight sm:text-5xl">Ember, written by hand</h2>
              </Reveal>
              <Reveal delay={100}>
                <p className="mt-6 text-lg leading-relaxed text-muted">
                  The transformer, KV cache, sampler, streaming detokenizer, scheduler and HTTP server are all written from
                  scratch. It runs Llama-family models (Llama, Mistral, Qwen, SmolLM) from Hugging Face files or llama.cpp&apos;s
                  GGUF files, behind an OpenAI-compatible API.
                </p>
              </Reveal>
              <Reveal delay={180}>
                <ul className="mt-8 flex flex-wrap gap-2">
                  {[
                    "Paged KV cache",
                    "Prefix cache",
                    "Continuous batching",
                    "Speculative decoding",
                    "Int8 and 4-bit",
                    "Rust + AVX-VNNI",
                    "Triton on the GPU",
                  ].map((t) => (
                    <li key={t} className="chip rounded-full border border-line bg-paper px-3 py-1.5 text-sm">
                      {t}
                    </li>
                  ))}
                </ul>
              </Reveal>
            </div>
            <Reveal delay={120}>
              <Terminal />
            </Reveal>
          </div>
        </section>

        {/* What you build */}
        <section id="build" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-6">
          <Reveal className="max-w-2xl">
            <p className="text-sm font-medium uppercase tracking-widest text-accent">What you build</p>
            <h2 className="mt-4 text-4xl leading-[1.1] tracking-tight sm:text-5xl">From one matrix multiply to many users on a GPU</h2>
          </Reveal>
          <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {BUILD.map((b, i) => (
              <Reveal key={b.title} delay={(i % 3) * 90}>
                <Link href={`/read/${b.slug}`} className="lift group relative flex h-full flex-col rounded-3xl border border-line bg-paper p-6">
                  <span className="text-xs font-medium uppercase tracking-widest text-muted">{b.part}</span>
                  <h3 className="mt-3 pr-10 text-xl font-medium tracking-tight">{b.title}</h3>
                  <p className="mt-2 flex-1 text-sm leading-relaxed text-muted">{b.text}</p>
                  <span className="absolute right-5 top-5 grid h-9 w-9 place-items-center rounded-full border border-line text-muted transition-all duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:scale-110 group-hover:border-accent group-hover:bg-accent group-hover:text-white">
                    <Arrow diagonal className="h-4 w-4 transition-transform duration-300 group-hover:-translate-y-px group-hover:translate-x-px" />
                  </span>
                </Link>
              </Reveal>
            ))}
          </div>
        </section>

        {/* How it was written */}
        <section id="method" className="mx-4 mt-28 scroll-mt-20 rounded-[40px] border border-line bg-panel px-6 py-20 sm:px-10">
          <div className="mx-auto max-w-6xl">
            <div className="grid gap-6 md:grid-cols-[1fr_1fr] md:items-end">
              <Reveal>
                <p className="text-sm font-medium uppercase tracking-widest text-accent">How it was written</p>
                <h2 className="mt-4 text-4xl leading-[1.1] tracking-tight sm:text-5xl">{BUILD_STEPS} steps, one loop</h2>
              </Reveal>
              <Reveal delay={100}>
                <p className="text-lg leading-relaxed text-muted">
                  Every step of the engine went through the same four moves, and the build log kept all of them, including the
                  predictions that were wrong. The book is that log, rewritten for readers.
                </p>
              </Reveal>
            </div>
            <div className="relative mt-14">
              <div className="loop-line absolute left-0 right-0 top-[2.15rem] hidden h-px lg:block" aria-hidden />
              <ol className="relative grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {LOOP.map(([title, text], i) => (
                  <Reveal key={title} as="li" delay={i * 110} className="lift rounded-3xl border border-line bg-paper p-6">
                    <span className="grid h-11 w-11 place-items-center rounded-2xl border border-line bg-panel">
                      <span className="step-num text-lg font-semibold tabular-nums">{String(i + 1).padStart(2, "0")}</span>
                    </span>
                    <h3 className="mt-5 text-xl font-medium tracking-tight">{title}</h3>
                    <p className="mt-2 text-sm leading-relaxed text-muted">{text}</p>
                  </Reveal>
                ))}
              </ol>
            </div>
          </div>
        </section>

        {/* Contents */}
        <section id="contents" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-6">
          <div className="grid gap-6 md:grid-cols-[1fr_auto] md:items-end">
            <Reveal>
              <p className="text-sm font-medium uppercase tracking-widest text-accent">Contents</p>
              <h2 className="mt-4 max-w-2xl text-4xl leading-[1.1] tracking-tight sm:text-5xl">{BOOK_TITLE}</h2>
            </Reveal>
            <Reveal delay={100}>
              <p className="text-sm text-muted md:text-right">
                {written.length} chapters and appendices ·{" "}
                {Math.round(Object.values(minutes).reduce((a, b) => a + b, 0) / 60)} hours of reading
                <Suspense fallback={null}>
                  <TickedCount toc={toc} />
                </Suspense>
              </p>
            </Reveal>
          </div>
          <Reveal delay={150} className="mt-10">
            <Suspense fallback={<BookContents toc={toc} minutes={minutes} />}>
              <ContentsWithTicks toc={toc} minutes={minutes} />
            </Suspense>
          </Reveal>
        </section>

        <LivePanel />

        {/* Last call */}
        <section className="px-4 pb-24 pt-28">
          <Reveal className="cta-glow relative mx-auto max-w-6xl overflow-hidden rounded-[40px] border border-line px-6 py-20 text-center sm:py-24">
            <span className="mx-auto grid h-12 w-12 place-items-center rounded-2xl bg-ink shadow-[0_10px_30px_-10px_var(--accent)]">
              <span className="h-3.5 w-3.5 rounded-full bg-accent" />
            </span>
            <h2 className="mx-auto mt-8 max-w-3xl text-4xl leading-[1.1] tracking-tight sm:text-6xl">
              Start with a function that predicts the next word<span className="text-accent">.</span>
            </h2>
            <p className="mx-auto mt-6 max-w-xl text-lg leading-relaxed text-muted">
              Chapter 1 begins with &ldquo;a language model is a function&rdquo;. By Chapter 18 you are writing a GPU kernel
              for many users at once.
            </p>
            <div className="mt-10 flex flex-wrap items-center justify-center gap-3">
              <Suspense fallback={<StartLink slug={first?.slug} />}>
                <PrimaryAction toc={toc} />
              </Suspense>
              <a
                href="#contents"
                className="inline-flex items-center gap-2 rounded-2xl border border-line bg-paper/70 px-6 py-3.5 font-medium backdrop-blur transition-all duration-200 hover:-translate-y-0.5 hover:border-ink/30"
              >
                Browse the contents
              </a>
            </div>
            <p className="mt-8 text-xs text-muted">
              {written.length} chapters and appendices · {BUILD_STEPS} build steps · free to read
            </p>
          </Reveal>
        </section>
      </main>
      <Footer />
    </>
  );
}

/** Steps in the engine's build log (docs/BUILD_LOG.md) so far. */
const BUILD_STEPS = 83;

const LOOP: [string, string][] = [
  ["Plan", "Write down what to build, why, and a prediction of the result, before any code."],
  ["Build", "Write the code in one small step, with an AI pair programmer."],
  ["Check", "Compare with Hugging Face and llama.cpp. Tests and benchmarks decide, not opinions."],
  ["Record", "Write the result down, matched or not. Wrong guesses and missed bars stay in the book."],
];

const BUILD = [
  { part: "Part I", slug: "the-transformer-from-scratch", title: "A transformer by hand", text: "Every layer written out and checked number by number against Hugging Face." },
  { part: "Parts I and III", slug: "openai-compatible-server", title: "A real server", text: "OpenAI-compatible API with streaming, prefix caching, continuous batching and speculative decoding." },
  { part: "Parts III and IV", slug: "four-bit-kernels", title: "Int8 and 4-bit models", text: "Quantized weights, read straight from llama.cpp's GGUF files, down to the bit." },
  { part: "Part IV", slug: "beating-llama-cpp-prompts", title: "Rust and SIMD kernels", text: "AVX2 and AVX-VNNI, a spin-waiting thread pool and an interleaved layout that beat llama.cpp on prompts." },
  { part: "Part V", slug: "many-users-paged-kv", title: "Many users at once", text: "One pass over the weights for everyone, a paged KV cache and a prefix cache of shared blocks." },
  { part: "Part VI", slug: "onto-the-gpu", title: "Onto the GPU", text: "A rented L4 under a hard budget, Triton kernels debugged on a laptop, 4-bit weights, and our own 4-bit CUDA kernel, and a scoreboard against vLLM and SGLang on the same GPU, synthetic and real code." },
];

const big = "gap-2.5 rounded-2xl bg-ink px-6 py-3.5 text-paper shadow-[0_10px_30px_-12px_rgb(0_0_0/0.45)] hover:-translate-y-0.5";

function StartLink({ slug, label = "Start reading" }: { slug?: string; label?: string }) {
  return (
    <Link href={slug ? `/read/${slug}` : "#contents"} className={`group inline-flex items-center font-medium transition-all duration-200 active:scale-[0.97] ${big}`}>
      {label}
      <Arrow className="h-4 w-4 transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:translate-x-1" />
    </Link>
  );
}

/** Signed out: sign in with GitHub, then the first chapter. Signed in: straight back to the last chapter they opened. */
async function PrimaryAction({ toc }: { toc: TocEntry[] }) {
  const written = toc.filter((c) => c.written);
  const reader = await getReader();
  if (!reader) return <SignInButton next={`/read/${written[0]?.slug ?? ""}`} label="Start reading, free" className={big} />;
  const last = (await getAllProgress(reader.userId)).find((p) => written.some((c) => c.slug === p.slug));
  return <StartLink slug={last?.slug ?? written[0]?.slug} label="Read the book" />;
}

async function FreeNote() {
  if (await getReader()) return null;
  return <p className="text-xs text-muted">Free. Sign in with GitHub so the book remembers where you are.</p>;
}

async function TickedCount({ toc }: { toc: TocEntry[] }) {
  const reader = await getReader();
  if (!reader) return null;
  const n = (await getAllProgress(reader.userId)).filter((p) => p.finished).length;
  const total = toc.filter((c) => c.written).length;
  return (
    <span className="mt-1 block text-accent">
      You have ticked {n} of {total}
    </span>
  );
}

async function ContentsWithTicks({ toc, minutes }: { toc: TocEntry[]; minutes: Record<string, number> }) {
  const reader = await getReader();
  if (!reader) return <BookContents toc={toc} minutes={minutes} />;
  const progress = await getAllProgress(reader.userId);
  return <BookContents toc={toc} minutes={minutes} finished={new Set(progress.filter((p) => p.finished).map((p) => p.slug))} />;
}

/** The engine's quick start (from its README), typed in line by line when it scrolls into view (CSS only). */
function Terminal() {
  const lines: [string, string][] = [
    ["dim", "# one question, one answer"],
    ["cmd", '$ python -m engine run "Why is the sky blue?"'],
    ["dim", "# chat in the terminal, with speed stats"],
    ["cmd", "$ python -m engine chat --stats"],
    ["dim", "# a llama.cpp / Ollama 4-bit file works too"],
    ["cmd", "$ python -m engine chat --model qwen2.5-1.5b-instruct-q4_k_m.gguf"],
    ["dim", "# OpenAI-compatible API at http://127.0.0.1:8000/v1"],
    ["cmd", "$ python -m engine serve"],
    ["dim", "# check every number against Hugging Face"],
    ["cmd", "$ python tests/test_correctness.py"],
  ];
  return (
    <div className="terminal overflow-hidden rounded-3xl border border-line bg-[#141210] text-[#e9e4da] shadow-[0_30px_60px_-30px_rgb(0_0_0/0.55)]">
      <div className="flex items-center gap-1.5 border-b border-white/10 px-4 py-3">
        <span className="h-2.5 w-2.5 rounded-full bg-[#ff5f57]" />
        <span className="h-2.5 w-2.5 rounded-full bg-[#febc2e]" />
        <span className="h-2.5 w-2.5 rounded-full bg-[#28c840]" />
        <span className="ml-3 text-xs text-white/40">ember</span>
      </div>
      <pre className="overflow-x-auto p-5 font-mono text-[12.5px] leading-6">
        {lines.map(([kind, text], i) => (
          <span
            key={i}
            className={`term-line block ${kind === "cmd" ? "text-[#fdba74]" : "text-white/45"}`}
            style={{ "--i": i } as React.CSSProperties}
          >
            {text}
          </span>
        ))}
        <span className="term-line term-caret block" style={{ "--i": lines.length } as React.CSSProperties}>
          ▍
        </span>
      </pre>
    </div>
  );
}
