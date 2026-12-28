import type { Metadata } from "next";
import Link from "next/link";
import { Suspense } from "react";

import { Art } from "@/components/Art";
import { Arrow } from "@/components/landing/Arrow";
import { BookContents } from "@/components/landing/BookContents";
import { Footer } from "@/components/landing/Footer";
import { LivePanel } from "@/components/landing/LivePanel";
import { Resume } from "@/components/landing/Resume";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { SignInButton } from "@/components/SignInButton";
import { BookCover } from "@/components/site/BookCover";
import { CodeSample } from "@/components/site/CodeSample";
import { BOOK_TITLE } from "@/content/outline";
import { getReader } from "@/lib/access";
import { ART } from "@/lib/art";
import { getReadingMinutes, getToc, type TocEntry } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";
import { resumeAt } from "@/lib/resume";

/** The buttons on the dark. */
const light = "gap-2.5 rounded-full bg-white px-7 py-4 text-[#1b1917] hover:-translate-y-0.5";

const DESCRIPTION = "Every chapter of the book about Ember: from one matrix multiply on a laptop to many users on a GPU.";

export const metadata: Metadata = {
  title: "The book",
  description: DESCRIPTION,
  openGraph: { type: "book", siteName: "Ember", title: BOOK_TITLE, description: DESCRIPTION },
};

/** The book's own page: what it is, the way in (or back to the reader's place), and every chapter with the reader's ticks. Titles only, so it is public; the chapters ask for a sign-in. */
export default async function Contents() {
  const [toc, minutes] = await Promise.all([getToc(), getReadingMinutes()]);
  const hours = Math.round(Object.values(minutes).reduce((a, b) => a + b, 0) / 60);
  const first = toc.find((c) => c.written)?.slug ?? "";
  return (
    <>
      <SiteHeader hero book />
      <main>
        <header className="on-dark relative isolate overflow-hidden px-6 pb-16 pt-28 sm:pb-24 sm:pt-40">
          <Art src={ART.silkSide} eager className="-z-10" />
          <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-24 gap-y-14">
            <BookCover toc={toc} eager />
            <div className="flex-[1_1_440px]">
              <h1 className="title max-w-[14ch] text-[clamp(38px,5.2vw,68px)]!">{BOOK_TITLE}</h1>
              <p className="mt-6 max-w-[44ch] text-xl leading-relaxed text-[#d9d2c8]">
                How Ember was made, from one matrix multiply on a laptop to many users on a GPU. {toc.filter((c) => c.written).length} chapters and appendices, {hours} hours of reading.
                <Suspense fallback={null}>
                  <TickedCount toc={toc} />
                </Suspense>
              </p>
              <div className="mt-9">
                <Suspense fallback={<StartLink slug={first} label="Start reading" />}>
                  <WayIn toc={toc} />
                </Suspense>
              </div>
            </div>
          </div>
        </header>
        <section id="contents" className="px-6 py-14 sm:py-20">
          <div className="mx-auto max-w-6xl">
            <h2 className="title mb-10">Every chapter</h2>
            <Suspense fallback={<BookContents toc={toc} minutes={minutes} />}>
              <ContentsWithTicks toc={toc} minutes={minutes} />
            </Suspense>
          </div>
        </section>
        <section className="bg-panel px-6 py-16 sm:py-24">
          <div className="mx-auto max-w-6xl">
            <h2 className="title">The code, in plain words</h2>
            <p className="mb-10 mt-5 max-w-[56ch] text-[clamp(19px,1.8vw,22px)] leading-relaxed">Three questions about Ember, each answered by its real code. This is how the book explains things.</p>
            <CodeSample />
          </div>
        </section>
        <LivePanel />
      </main>
      <Footer />
    </>
  );
}

function StartLink({ slug, label }: { slug: string; label: string }) {
  return (
    <Link href={`/read/${slug}`} className={`group inline-flex items-center font-medium transition-all duration-200 active:scale-[0.97] ${light}`}>
      {label}
      <Arrow className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-1" />
    </Link>
  );
}

/** Signed out: sign in with GitHub, then the first chapter. Signed in: back to where they were. */
async function WayIn({ toc }: { toc: TocEntry[] }) {
  const written = toc.filter((c) => c.written);
  const first = written[0]?.slug ?? "";
  const reader = await getReader();
  if (!reader)
    return (
      <>
        <SignInButton next={`/read/${first}`} label="Start reading, free" className={light} />
        <p className="mt-4 text-[#d9d2c8]">Sign in with GitHub, so the book remembers where you are.</p>
      </>
    );
  const place = resumeAt(written, await getAllProgress(reader.userId));
  return place ? <Resume {...place} button={light} /> : <StartLink slug={first} label="Read the book" />;
}

async function TickedCount({ toc }: { toc: TocEntry[] }) {
  const reader = await getReader();
  if (!reader) return null;
  const n = (await getAllProgress(reader.userId)).filter((p) => p.finished).length;
  const total = toc.filter((c) => c.written).length;
  return (
    <span className="mt-1 block font-semibold">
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
