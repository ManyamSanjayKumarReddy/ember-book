import Link from "next/link";

import { Art } from "@/components/Art";
import { Footer } from "@/components/landing/Footer";
import { Reveal } from "@/components/landing/Reveal";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { Bars } from "@/components/site/Bars";
import { BookSection } from "@/components/site/BookSection";
import { Connect } from "@/components/site/Connect";
import { Hub } from "@/components/site/Hub";
import { Install } from "@/components/site/Install";
import { Sponsor } from "@/components/site/Sponsor";
import { ART } from "@/lib/art";
import { getAgentRun, getCode } from "@/lib/engine";

const wrap = "mx-auto w-full max-w-6xl";
const link = "font-medium text-[#ff9a66] underline decoration-[#ff9a66]/40 underline-offset-[5px] transition-colors hover:decoration-[#ff9a66]";
const pill = "inline-flex rounded-full px-7 py-[15px] text-[17px] font-medium transition duration-150";

/** The front page: what Ember is, why it is different, how to use it, and the book. One dark look, whatever the reader's theme. */
export default async function Home() {
  const [code, run] = await Promise.all([getCode(), getAgentRun()]);
  const [, same, moved] = run.clock;
  const sent = run.steps.reduce((a, s) => a + s.tokens, 0);
  const read = run.steps.reduce((a, s) => a + s.read, 0);

  return (
    <div className="on-dark home">
      <SiteHeader dark />
      <main className="overflow-x-clip">
        <section className="relative isolate flex min-h-[min(100svh,1080px)] flex-col items-center overflow-hidden px-6 pb-32 pt-32 text-center sm:pt-[min(19svh,190px)]">
          <Art src={ART.silkHero} eager className="hero-drift -z-10 object-bottom" />
          <div className="absolute inset-x-0 bottom-0 -z-10 h-72 bg-[linear-gradient(to_bottom,transparent,rgb(12_10_9/0.12)_25%,rgb(12_10_9/0.45)_55%,rgb(12_10_9/0.85)_82%,#0c0a09)]" aria-hidden />
          <Reveal className="flex w-full flex-col items-center">
            <h1 className="max-w-[15ch] text-[clamp(44px,6.9vw,100px)] font-medium leading-[0.98] tracking-[-0.055em] text-balance">Run coding agents on your own GPU</h1>
            <p className="mt-7 max-w-[50ch] text-[clamp(18px,1.5vw,21px)] leading-[1.55] text-[#d9d2c8] text-pretty">
              <span className="mb-2 block text-white">Know why when something goes wrong.</span>
              Ember runs open models on your NVIDIA GPU and reads only what is new. It works for your own apps and chat too.
            </p>
            <div className="mt-9 flex flex-wrap justify-center gap-3">
              <a href="/docs/quickstart" className={`${pill} bg-white text-[#1b1917] hover:bg-[#ffe9dd]`}>
                Get started
              </a>
              <a href="#connect" className={`${pill} border border-white/20 bg-black/30 text-white hover:border-white/45`}>
                Connect your agent
              </a>
            </div>
            <div className="mt-12 flex w-full justify-center">
              <Install />
            </div>
          </Reveal>
        </section>

        <div className="flex justify-center px-6 pb-8 pt-10">
          <Sponsor />
        </div>

        <section className="px-4 py-24 sm:px-6 sm:py-32">
          <div className={wrap}>
            <Head title="Built for long conversations">An agent sends everything again at every step: the instructions, the files, all it has done so far. That is where the waiting comes from.</Head>
            <div className="grid gap-4 lg:grid-cols-2">
              <Card title="It reads only what is new" text="Ember remembers what it has read, so a long session stays quick.">
                <p className="mb-10">
                  <span className="block text-[clamp(44px,5vw,64px)] font-medium leading-none tracking-[-0.055em] tabular-nums text-[#ff8a4d]">{Math.round((100 * read) / sent)}%</span>
                  <span className="mt-2 block text-[17px] text-muted">of what the agent sent had to be read</span>
                </p>
                <Bars
                  rows={[
                    { label: "Tokens the agent sent", value: sent, of: sent, hot: false },
                    { label: "Tokens Ember had to read", value: read, of: sent, hot: true },
                  ]}
                />
                <p className="mt-8 text-[15px] leading-relaxed text-muted">
                  One coding task in {run.steps.length} steps, with OpenCode and gpt-oss-20b on an NVIDIA L4.{" "}
                  <Link href="/benchmarks#a-coding-agent" className={link}>
                    The whole test
                  </Link>
                </p>
              </Card>
              <Card title="It tells you why it was slow" text="Here a clock at the top of the prompt had moved on by a minute. Ember names the place.">
                <dl className="grid grid-cols-2 gap-4">
                  {[
                    { label: "The same prompt", s: same.read_seconds, tone: "text-white" },
                    { label: "The clock had moved", s: moved.read_seconds, tone: "text-[#ff8a4d]" },
                  ].map((x) => (
                    <div key={x.label} className="flex flex-col-reverse justify-end">
                      <dt className="mt-2 text-[17px] text-muted">{x.label}</dt>
                      <dd className={`text-[clamp(44px,5vw,64px)] font-medium leading-none tracking-[-0.055em] tabular-nums ${x.tone}`}>{x.s.toFixed(1)} s</dd>
                    </div>
                  ))}
                </dl>
                <blockquote className="mt-7 rounded-[14px] border border-white/10 bg-black/40 px-5 py-4 font-mono text-sm leading-[1.75] text-[#d9d2c8] [overflow-wrap:anywhere]">{moved.read_again}</blockquote>
                <p className="mt-5 text-[15px] leading-relaxed text-muted">
                  Ember’s own words, and the time to read the prompt. A small model on a laptop’s CPU, one run.{" "}
                  <a href="/docs/api#why-was-this-slow" className={link}>
                    The report
                  </a>
                </p>
              </Card>
              <Card wide title="Side by side with vLLM" text="Tokens per second with 32 users, on the same NVIDIA L4. With the 7B, vLLM is ahead. For a large service on many GPUs, use vLLM.">
                <div className="grid gap-x-12 gap-y-10 md:grid-cols-3">
                  {SPEED.map(([model, ember, vllm]) => (
                    <div key={model}>
                      <h4 className="mb-5 text-lg font-medium">{model}</h4>
                      <Bars
                        rows={[
                          { label: "Ember", value: ember, of: Math.max(ember, vllm), hot: true },
                          { label: "vLLM 0.35", value: vllm, of: Math.max(ember, vllm), hot: false },
                        ]}
                      />
                    </div>
                  ))}
                </div>
                <p className="mt-9 text-[17px]">
                  <Link href="/benchmarks" className={link}>
                    All results, and how to repeat them
                  </Link>
                </p>
              </Card>
            </div>
          </div>
        </section>

        <section id="connect" className="scroll-mt-0 px-4 py-24 sm:px-6 sm:py-32">
          <Reveal className={wrap}>
            <Head title="Connect what you use">Start Ember, point your program at it, and work as usual.</Head>
            <Connect code={code} />
            <p className="mx-auto mt-10 max-w-[70ch] text-center text-[17px] leading-relaxed text-muted">
              Runs gpt-oss-20b, Qwen3.5 to 3.8, Qwen3, Qwen2.5, Llama 2 and 3, Mistral 7B, SmolLM2 and Granite-MoE.{" "}
              <a href="/docs/models" className={link}>
                How each was checked
              </a>
            </p>
          </Reveal>
        </section>

        <Hub />

        <BookSection />
      </main>
      <Footer />
    </div>
  );
}

function Head({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <Reveal className="mx-auto mb-14 flex max-w-3xl flex-col items-center gap-5 text-center sm:mb-16">
      <h2 className="title">{title}</h2>
      <p className="max-w-[54ch] text-[clamp(18px,1.5vw,20px)] leading-relaxed text-muted text-pretty">{children}</p>
    </Reveal>
  );
}

function Card({ title, text, wide = false, children }: { title: string; text: string; wide?: boolean; children: React.ReactNode }) {
  return (
    <Reveal className={`panel flex flex-col p-7 sm:p-10 ${wide ? "lg:col-span-2" : ""}`}>
      <h3 className="text-[clamp(24px,2.2vw,30px)] font-medium leading-tight tracking-[-0.035em]">{title}</h3>
      <p className="mt-3 max-w-[62ch] text-lg leading-relaxed text-muted text-pretty">{text}</p>
      <div className="mt-10 flex flex-1 flex-col justify-end">{children}</div>
    </Reveal>
  );
}

/** From the engine's benchmarks (content/engine/benchmarks.md has the full tables): model, Ember, vLLM. */
const SPEED: [string, number, number][] = [
  ["Qwen2.5-1.5B, 4 bit", 3621, 3408],
  ["gpt-oss-20b", 680, 665],
  ["Qwen2.5-7B, 4 bit", 1292, 1413],
];
