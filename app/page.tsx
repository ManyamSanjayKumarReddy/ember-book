import Link from "next/link";
import { Suspense } from "react";

import { Art, Sparks } from "@/components/Art";
import { Eyebrow } from "@/components/Mark";
import { Arrow } from "@/components/landing/Arrow";
import { BookContents } from "@/components/landing/BookContents";
import { Film } from "@/components/landing/Film";
import { GitHubStars } from "@/components/landing/GitHubStars";
import { LivePanel } from "@/components/landing/LivePanel";
import { Footer } from "@/components/landing/Footer";
import { NextChapters } from "@/components/landing/NextChapters";
import { Numbers } from "@/components/landing/Numbers";
import { bigButton as big, Resume } from "@/components/landing/Resume";
import { Reveal } from "@/components/landing/Reveal";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { Stage } from "@/components/landing/Stage";
import { Steps } from "@/components/landing/Steps";
import { SignInButton } from "@/components/SignInButton";
import { BOOK_SUBTITLE, BOOK_TITLE } from "@/content/outline";
import { getReader } from "@/lib/access";
import { ART, chapterArt } from "@/lib/art";
import { getReadingMinutes, getToc, type TocEntry } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";
import { resumeAt } from "@/lib/resume";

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
      <SiteHeader hero />

      <main className="overflow-x-clip">
        {/* Hero: type on the left over the scene, the way in below it */}
        <section className="on-dark relative isolate overflow-hidden px-6 pb-44 pt-32 sm:pb-52 sm:pt-44">
          <Art src={ART.hills} eager className="hero-drift -z-10" />
          <div className="hero-shade absolute inset-0 -z-10" aria-hidden />
          <Sparks />
          <div className="relative mx-auto max-w-6xl">
            <Reveal>
              <h1 className="display max-w-5xl text-5xl leading-[0.98] sm:text-7xl lg:text-8xl">
                Build an LLM inference engine <span className="ember-text">from scratch</span>
              </h1>
            </Reveal>
            <Reveal delay={100}>
              <p className="mt-7 max-w-xl text-lg leading-relaxed text-white/85 sm:text-xl">
                {BOOK_SUBTITLE}. Every step written down before it was done, measured after, and checked against Hugging Face
                and llama.cpp.
              </p>
            </Reveal>
            <Reveal delay={200} className="mt-10">
              <div className="flex flex-wrap items-center gap-3">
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
        <section className="relative z-10 -mt-24 px-4">
          <Numbers />
        </section>

        {/* The film */}
        <section id="film" className="mt-4 scroll-mt-20 px-4">
          <Reveal className="mx-auto max-w-6xl">
            <Film />
          </Reveal>
        </section>

        {/* The engine */}
        <section id="engine" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-4">
          <div className="grid gap-6 px-2 md:grid-cols-2 md:items-end">
            <Reveal>
              <Eyebrow>The engine</Eyebrow>
              <h2 className="display mt-4 text-5xl leading-[0.95] sm:text-7xl">Ember, written by hand</h2>
            </Reveal>
            <Reveal delay={100}>
              <p className="text-lg leading-relaxed text-muted">
                The transformer, KV cache, sampler, streaming detokenizer, scheduler and HTTP server are all written from
                scratch. These are its six jobs, and the chapter that explains each one.
              </p>
            </Reveal>
          </div>
          <Reveal delay={120} className="mt-10">
            <Stage />
          </Reveal>
        </section>

        {/* What you build */}
        <section id="build" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-6">
          <Reveal className="max-w-2xl">
            <Eyebrow>What you build</Eyebrow>
            <h2 className="mt-4 display text-4xl leading-[1.05] sm:text-6xl">From one matrix multiply to many users on a GPU</h2>
          </Reveal>
          <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {BUILD.map((b, i) => (
              <Reveal key={b.title} delay={(i % 3) * 90} className={i === BUILD.length - 1 && i % 3 === 1 ? "lg:col-span-2" : undefined}>
                <Link href={`/read/${b.slug}`} className="lift group relative flex h-full flex-col overflow-hidden rounded-3xl border border-line bg-paper p-6">
                  <span className="relative -mx-6 -mt-6 mb-6 block h-36 overflow-hidden bg-[#0f0e0d]">
                    <Art src={chapterArt(b.slug, `${b.part}:`)} className="transition-transform duration-700 ease-[cubic-bezier(0.2,0.8,0.2,1)] group-hover:scale-105" />
                  </span>
                  <span className="text-sm font-medium text-accent">{b.part}</span>
                  <h3 className="mt-2 text-2xl font-semibold tracking-[-0.04em]">{b.title}</h3>
                  <p className="mt-2 flex-1 text-sm leading-relaxed text-muted">{b.text}</p>
                  <span className="absolute right-5 top-5 grid h-9 w-9 place-items-center rounded-full bg-black/45 text-white backdrop-blur transition-all duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:scale-110 group-hover:bg-ember">
                    <Arrow diagonal className="h-4 w-4 transition-transform duration-300 group-hover:-translate-y-px group-hover:translate-x-px" />
                  </span>
                </Link>
              </Reveal>
            ))}
          </div>
        </section>

        <Steps steps={BUILD_STEPS} />

        {/* Contents */}
        <section id="contents" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-6">
          <div className="grid gap-6 md:grid-cols-[1fr_auto] md:items-end">
            <Reveal>
              <Eyebrow>Contents</Eyebrow>
              <h2 className="mt-4 max-w-2xl display text-4xl leading-[1.05] sm:text-6xl">{BOOK_TITLE}</h2>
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

        {/* Last call: the headline, and the next three chapters to open */}
        <section className="px-4 pb-24 pt-28">
          <Reveal className="on-dark relative isolate mx-auto grid max-w-6xl gap-12 overflow-hidden rounded-[40px] px-6 py-14 sm:px-12 sm:py-20 lg:grid-cols-[1.1fr_1fr] lg:items-end lg:gap-16">
            <Art src={ART.coals} className="-z-10" />
            <div className="call-shade absolute inset-0 -z-10" aria-hidden />
            <div>
              <h2 className="display text-4xl leading-[1.02] sm:text-6xl">Start with a function that predicts the next word</h2>
              <p className="mt-6 max-w-md text-lg leading-relaxed text-white/85">
                Chapter 1 begins with &ldquo;a language model is a function&rdquo;. By Chapter 18 you are writing a GPU kernel
                for many users at once.
              </p>
            </div>
            <div>
              <Suspense fallback={<NextChapters chapters={numbered(written).slice(0, 3)} minutes={minutes} />}>
                <NextForReader written={written} minutes={minutes} />
              </Suspense>
              <a href="#contents" className="mt-6 inline-block text-sm font-medium underline-offset-4 hover:underline">
                See all {written.length} chapters and appendices
              </a>
            </div>
          </Reveal>
        </section>
      </main>
      <Footer />
    </>
  );
}

/** Steps in the engine's build log (docs/BUILD_LOG.md) so far. */
const BUILD_STEPS = 106;

const BUILD = [
  { part: "Part I", slug: "the-transformer-from-scratch", title: "A transformer by hand", text: "Every layer written out and checked number by number against Hugging Face." },
  { part: "Parts I and III", slug: "openai-compatible-server", title: "A real server", text: "OpenAI-compatible API with streaming, prefix caching, continuous batching and speculative decoding." },
  { part: "Parts III and IV", slug: "four-bit-kernels", title: "Int8 and 4-bit models", text: "Quantized weights, read straight from llama.cpp's GGUF files, down to the bit." },
  { part: "Part IV", slug: "beating-llama-cpp-prompts", title: "Rust and SIMD kernels", text: "AVX2 and AVX-VNNI, a spin-waiting thread pool and an interleaved layout that beat llama.cpp on prompts." },
  { part: "Part V", slug: "many-users-paged-kv", title: "Many users at once", text: "One pass over the weights for everyone, a paged KV cache and a prefix cache of shared blocks." },
  { part: "Part VI", slug: "onto-the-gpu", title: "Onto the GPU", text: "A rented L4 under a hard budget, Triton kernels debugged on a laptop, 4-bit weights, our own 4-bit CUDA kernel, and a scoreboard against vLLM and SGLang on the same GPU, synthetic and real code." },
  { part: "Part VII", slug: "models-that-sleep", title: "Models that sleep", text: "An idle model gives its GPU memory away and wakes in a fraction of a second, conversations kept. Several models share one GPU." },
  { part: "Part VIII", slug: "mixture-of-experts", title: "Mixture of experts", text: "OpenAI's gpt-oss-20b on one 24 GB GPU: 32 small networks per layer, four per token, chosen without leaving the GPU, and a kernel of our own that brings it level with vLLM." },
];

function StartLink({ slug, label = "Start reading" }: { slug?: string; label?: string }) {
  return (
    <Link href={slug ? `/read/${slug}` : "#contents"} className={`group inline-flex items-center font-medium transition-all duration-200 active:scale-[0.97] ${big}`}>
      {label}
      <Arrow className="h-4 w-4 transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:translate-x-1" />
    </Link>
  );
}

/** Signed out: sign in with GitHub, then the first chapter. Signed in: back to where they were. */
async function PrimaryAction({ toc }: { toc: TocEntry[] }) {
  const written = toc.filter((c) => c.written);
  const reader = await getReader();
  if (!reader) return <SignInButton next={`/read/${written[0]?.slug ?? ""}`} label="Start reading, free" className={big} />;
  const place = resumeAt(written, await getAllProgress(reader.userId));
  return place ? <Resume {...place} /> : <StartLink slug={written[0]?.slug} label="Read the book" />;
}

/** The chapters with a number or letter: the closing list starts at Chapter 1, not the preface. */
const numbered = (written: TocEntry[]) => written.filter((c) => c.label);

/** From where this reader is, three chapters on (the last three when they are near the end). */
async function NextForReader({ written, minutes }: { written: TocEntry[]; minutes: Record<string, number> }) {
  const reader = await getReader();
  const place = reader && resumeAt(written, await getAllProgress(reader.userId));
  const list = place ? written : numbered(written);
  const i = place ? Math.min(written.indexOf(place.chapter), Math.max(0, written.length - 3)) : 0;
  return <NextChapters chapters={list.slice(i, i + 3)} minutes={minutes} />;
}

async function FreeNote() {
  if (await getReader()) return null;
  return <p className="mt-5 text-sm text-white/75">Free. Sign in with GitHub so the book remembers where you are.</p>;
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
