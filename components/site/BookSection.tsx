import Link from "next/link";

import { Art } from "@/components/Art";
import { Arrow } from "@/components/landing/Arrow";
import { Reveal } from "@/components/landing/Reveal";
import { BookCover } from "@/components/site/BookCover";
import { ART } from "@/lib/art";
import { getToc } from "@/lib/book";

/** The front page's pointer to the book. The book itself, its chapters and the sign-in are at /read. */
export async function BookSection() {
  const toc = await getToc();
  return (
    <section className="px-4 pb-24 sm:px-6 sm:pb-36">
      <Reveal className="relative isolate mx-auto max-w-6xl overflow-hidden rounded-[32px] border border-white/10 px-6 py-14 sm:px-16 sm:py-20">
        <Art src={ART.silkSide} className="-z-10" />
        <div className="flex flex-wrap items-center gap-x-20 gap-y-14">
          <BookCover toc={toc} />
          <div className="flex flex-[1_1_400px] flex-col items-start gap-6">
            <h2 className="title">And the book that explains it</h2>
            <p className="max-w-[42ch] text-xl leading-relaxed text-[#d9d2c8]">
              {toc.filter((c) => c.written).length} chapters, from one matrix multiply on a laptop to many users on a GPU. Every step is measured, also the ones that failed.
            </p>
            <Link href="/read" className="group mt-2 inline-flex items-center gap-2.5 rounded-full bg-white px-7 py-4 font-medium text-[#1b1917] transition-transform duration-150 hover:-translate-y-0.5">
              Open the book
              <Arrow className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-1" />
            </Link>
          </div>
        </div>
      </Reveal>
    </section>
  );
}
