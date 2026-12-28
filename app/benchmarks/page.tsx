import type { Metadata } from "next";

import { Art } from "@/components/Art";
import { CodeCopy } from "@/components/CodeCopy";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { OnThisPage } from "@/components/OnThisPage";
import { Footer } from "@/components/landing/Footer";
import { Sponsor } from "@/components/site/Sponsor";
import { ART } from "@/lib/art";
import { getBenchmarks } from "@/lib/engine";

export const metadata: Metadata = {
  title: "Benchmarks",
  description: "A coding agent on Ember, and Ember against vLLM on the same NVIDIA L4: every result, where Ember loses, and how to measure it yourself.",
};

/** Every result, in the words of the engine's benchmarks/README.md, and how it was measured. */
export default async function Benchmarks() {
  const page = await getBenchmarks();
  return (
    <>
      <SiteHeader hero />
      <main>
        <header className="on-dark relative isolate overflow-hidden px-6 pb-16 pt-36 sm:pb-24 sm:pt-48">
          <Art src={ART.silkSide} eager className="-z-10" />
          <div className="banner-shade absolute inset-0 -z-10" aria-hidden />
          <div className="relative mx-auto max-w-6xl">
            <h1 className="display text-[clamp(40px,8vw,104px)] leading-[0.95]">The results, also the bad ones</h1>
            <p className="mt-8 max-w-[54ch] text-xl leading-relaxed text-white/85">
              First a coding agent at work. Then speed: Ember and vLLM take turns on the same graphics card and answer the same questions.
            </p>
            <div className="mt-10">
              <Sponsor small />
            </div>
          </div>
        </header>
        <div className="mx-auto flex max-w-[1200px] gap-14 px-6">
          <article className="min-w-0 flex-1 pb-24 pt-6">
            <div id="results" className="book-prose guide-prose prose max-w-none dark:prose-invert" dangerouslySetInnerHTML={{ __html: page.html }} />
            <CodeCopy targetId="results" />
          </article>
          <aside className="scroll-quiet sticky top-[73px] hidden h-[calc(100vh-73px)] w-56 shrink-0 overflow-y-auto py-14 xl:block">
            <OnThisPage headings={page.headings} />
          </aside>
        </div>
      </main>
      <Footer />
    </>
  );
}
