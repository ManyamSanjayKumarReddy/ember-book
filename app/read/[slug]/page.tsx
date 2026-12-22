import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { Account } from "@/components/Account";
import { Art } from "@/components/Art";
import { CodeCopy } from "@/components/CodeCopy";
import { Arrow } from "@/components/landing/Arrow";
import { Mark as Logo } from "@/components/Mark";
import { MarkAsRead } from "@/components/MarkAsRead";
import { OnThisPage } from "@/components/OnThisPage";
import { ProgressTracker } from "@/components/ProgressTracker";
import { ScrollProgress } from "@/components/ScrollProgress";
import { Toc } from "@/components/Toc";
import { TopBar } from "@/components/TopBar";
import { requireReader } from "@/lib/access";
import { chapterArt } from "@/lib/art";
import { chapterLabel, chapterName, getChapter, getNeighbours, getToc, splitTitle, type TocEntry } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";

export async function generateStaticParams() {
  return (await getToc()).filter((c) => c.written).map((c) => ({ slug: c.slug }));
}

export async function generateMetadata(props: PageProps<"/read/[slug]">): Promise<Metadata> {
  const { slug } = await props.params;
  const c = (await getToc()).find((c) => c.slug === slug);
  return { title: c ? chapterName(c) : "Not found" };
}

export default function ReadPage(props: PageProps<"/read/[slug]">) {
  return (
    <Suspense fallback={<TopBar />}>
      <Reader params={props.params} />
    </Suspense>
  );
}

async function Reader({ params }: { params: Promise<{ slug: string }> }) {
  const reader = await requireReader();
  const { slug } = await params;
  const [chapter, toc, { prev, next }] = await Promise.all([getChapter(slug), getToc(), getNeighbours(slug)]);
  if (!chapter) notFound();
  // Reading progress comes from the database; the text doesn't wait for it. The ticks and the resume position
  // stream in when it arrives.
  const progress = getAllProgress(reader.userId);
  const minutes = Math.max(1, Math.round(chapter.words / 230));
  const [title, subtitle] = splitTitle(chapter.title);
  const plainToc = <Toc toc={toc} current={slug} />;
  const nextInfo = next ? { slug: next.slug } : undefined;

  return (
    <>
      <TopBar
        account={
          <Suspense fallback={null}>
            <Account reader={reader} rows={progress} />
          </Suspense>
        }
      >
        <details className="lg:hidden">
          <summary aria-label="Contents" className="grid h-9 w-9 cursor-pointer list-none place-items-center rounded-full hover:bg-panel [&::-webkit-details-marker]:hidden">
            <svg viewBox="0 0 16 16" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden>
              <path d="M2.5 5h11M2.5 11h7" />
            </svg>
          </summary>
          <div className="scroll-quiet absolute left-0 top-14 max-h-[80vh] w-[min(22rem,100vw)] overflow-y-auto rounded-br-3xl border-b border-r border-line bg-paper p-4 shadow-lg">
            <Suspense fallback={plainToc}>
              <TocWithTicks toc={toc} current={slug} progress={progress} />
            </Suspense>
          </div>
        </details>
      </TopBar>
      <ScrollProgress />
      <div className="flex w-full">
        <aside className="scroll-quiet sticky top-14 hidden h-[calc(100vh-3.5rem)] w-72 shrink-0 overflow-y-auto overflow-x-hidden border-r border-line px-4 py-6 lg:block 2xl:w-80">
          <Suspense fallback={plainToc}>
            <TocWithTicks toc={toc} current={slug} progress={progress} />
          </Suspense>
        </aside>
        <div className="min-w-0 flex-1">
      {/* The chapter's scene beside the contents; the type lines up with the text column below it. */}
      <header className="on-dark relative isolate overflow-hidden">
        <Art src={chapterArt(slug, chapter.part)} eager className="-z-10" />
        <div className="banner-shade absolute inset-0 -z-10" aria-hidden />
        <div className="px-4 pb-10 pt-24 sm:px-10 sm:pb-14 sm:pt-36 xl:mr-64 xl:px-16 2xl:mr-72">
          <div className="mx-auto max-w-[46rem] 2xl:max-w-[52rem]">
            <p className="flex items-center gap-2.5 text-lg font-semibold tracking-[-0.03em]">
              <Logo className="h-7" />
              {chapterLabel(chapter)}
            </p>
            <h1 className="display mt-4 text-5xl leading-[1] sm:text-7xl">{title}</h1>
            {subtitle && <p className="mt-4 max-w-2xl text-xl leading-snug tracking-[-0.02em] text-white/90 sm:text-2xl">{subtitle.charAt(0).toUpperCase() + subtitle.slice(1)}</p>}
            <p className="mt-6 text-white/75">{minutes} min read</p>
          </div>
        </div>
      </header>
        <div className="flex">
        <main className="min-w-0 flex-1 px-4 py-8 sm:px-10 sm:py-12 xl:px-16">
          <article className="mx-auto max-w-[46rem] 2xl:max-w-[52rem]">
            {chapter.summary && <p className="text-xl leading-relaxed tracking-[-0.01em] text-muted">{chapter.summary}</p>}
            <div
              id="chapter-body"
              className="book-prose prose prose-lg mt-10 max-w-none dark:prose-invert"
              dangerouslySetInnerHTML={{ __html: chapter.html }}
            />
            <CodeCopy targetId="chapter-body" />
            <Suspense fallback={null}>
              <Tracker slug={slug} progress={progress} />
            </Suspense>
            <Suspense fallback={<MarkAsRead slug={slug} initial={false} next={nextInfo} key="pending" />}>
              <Mark slug={slug} progress={progress} next={nextInfo} />
            </Suspense>
            <nav aria-label="Chapters before and after" className="mt-6 space-y-4">
              {next && (
                <Link href={`/read/${next.slug}`} className="on-dark group relative isolate flex min-h-56 items-end justify-between gap-6 overflow-hidden rounded-3xl p-6 sm:p-8">
                  <Art src={chapterArt(next.slug, next.part)} className="-z-10 transition-transform duration-700 group-hover:scale-105" />
                  <span className="banner-shade absolute inset-0 -z-10" aria-hidden />
                  <span>
                    <span className="block text-white/80">Next, {chapterLabel(next)}</span>
                    <span className="display mt-1 block text-3xl leading-[1.05] sm:text-4xl">{splitTitle(next.title)[0]}</span>
                  </span>
                  <Arrow className="mb-1 h-7 w-7 shrink-0 transition-transform duration-300 group-hover:translate-x-1.5" />
                </Link>
              )}
              {prev && (
                <Link href={`/read/${prev.slug}`} className="group inline-flex items-center gap-2 text-muted transition-colors hover:text-ink">
                  <Arrow className="h-4 w-4 shrink-0 rotate-180 transition-transform duration-300 group-hover:-translate-x-0.5" />
                  Back to {splitTitle(prev.title)[0]}
                </Link>
              )}
            </nav>
          </article>
        </main>
        <aside className="scroll-quiet sticky top-14 hidden h-[calc(100vh-3.5rem)] w-64 shrink-0 overflow-y-auto overflow-x-hidden px-4 py-6 xl:block 2xl:w-72">
          <OnThisPage headings={chapter.headings} />
        </aside>
        </div>
        </div>
      </div>
    </>
  );
}

type ProgressRows = ReturnType<typeof getAllProgress>;

async function TocWithTicks({ toc, current, progress }: { toc: TocEntry[]; current: string; progress: ProgressRows }) {
  const rows = await progress;
  return <Toc toc={toc} current={current} finished={new Set(rows.filter((p) => p.finished).map((p) => p.slug))} />;
}

async function Tracker({ slug, progress }: { slug: string; progress: ProgressRows }) {
  const here = (await progress).find((p) => p.slug === slug);
  return (
    <ProgressTracker slug={slug} bodyId="chapter-body" saved={here ? { anchor: here.anchor, ratio: here.ratio } : null} />
  );
}

async function Mark({ slug, progress, next }: { slug: string; progress: ProgressRows; next?: { slug: string } }) {
  const finished = !!(await progress).find((p) => p.slug === slug)?.finished;
  return <MarkAsRead slug={slug} initial={finished} next={next} key={String(finished)} />;
}
