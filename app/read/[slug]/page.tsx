import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { CodeCopy } from "@/components/CodeCopy";
import { MarkAsRead } from "@/components/MarkAsRead";
import { OnThisPage } from "@/components/OnThisPage";
import { ProgressTracker } from "@/components/ProgressTracker";
import { ScrollProgress } from "@/components/ScrollProgress";
import { Toc } from "@/components/Toc";
import { TopBar } from "@/components/TopBar";
import { requireReader } from "@/lib/access";
import { chapterName, getChapter, getNeighbours, getToc, type TocEntry } from "@/lib/book";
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
  const plainToc = <Toc toc={toc} current={slug} />;

  return (
    <>
      <TopBar>
        <details className="lg:hidden">
          <summary className="cursor-pointer list-none rounded-md px-2 py-1 text-muted hover:bg-panel">☰</summary>
          <div className="scroll-quiet absolute left-0 top-14 max-h-[80vh] w-80 overflow-y-auto border-b border-r border-line bg-paper p-4 shadow-lg">
            <Suspense fallback={plainToc}>
              <TocWithTicks toc={toc} current={slug} progress={progress} />
            </Suspense>
          </div>
        </details>
      </TopBar>
      <ScrollProgress />
      <div className="flex w-full">
        <aside className="scroll-quiet sticky top-14 hidden h-[calc(100vh-3.5rem)] w-72 shrink-0 overflow-y-auto overflow-x-hidden overscroll-contain border-r border-line px-4 py-6 lg:block 2xl:w-80">
          <Suspense fallback={plainToc}>
            <TocWithTicks toc={toc} current={slug} progress={progress} />
          </Suspense>
        </aside>
        <main className="min-w-0 flex-1 px-6 py-10 sm:px-10 xl:px-16">
          <article className="mx-auto max-w-[46rem] 2xl:max-w-[52rem]">
            <p className="font-sans text-sm font-medium uppercase tracking-widest text-accent">
              {chapter.label ? (/^\d+$/.test(chapter.label) ? `Chapter ${chapter.label}` : `Appendix ${chapter.label}`) : chapter.part}
            </p>
            <h1 className="mt-2 font-serif text-4xl font-semibold leading-tight">{chapter.title}</h1>
            {chapter.summary && <p className="mt-4 text-lg text-muted">{chapter.summary}</p>}
            <p className="mt-3 text-sm text-muted">{minutes} min read</p>
            <div
              id="chapter-body"
              className="book-prose prose prose-lg mt-10 max-w-none dark:prose-invert"
              dangerouslySetInnerHTML={{ __html: chapter.html }}
            />
            <CodeCopy targetId="chapter-body" />
            <Suspense fallback={null}>
              <Tracker slug={slug} progress={progress} />
            </Suspense>
            <Suspense fallback={<MarkAsRead slug={slug} initial={false} key="pending" />}>
              <Mark slug={slug} progress={progress} />
            </Suspense>
            <nav className="mt-10 grid gap-4 border-t border-line pt-8 sm:grid-cols-2">
              {prev ? (
                <Link href={`/read/${prev.slug}`} className="rounded-xl border border-line p-4 hover:bg-panel">
                  <p className="text-xs text-muted">← Previous</p>
                  <p className="font-medium">{chapterName(prev)}</p>
                </Link>
              ) : (
                <span />
              )}
              {next && (
                <Link href={`/read/${next.slug}`} className="rounded-xl border border-line p-4 text-right hover:bg-panel">
                  <p className="text-xs text-muted">Next →</p>
                  <p className="font-medium">{chapterName(next)}</p>
                </Link>
              )}
            </nav>
          </article>
        </main>
        <aside className="scroll-quiet sticky top-14 hidden h-[calc(100vh-3.5rem)] w-64 shrink-0 overflow-y-auto overflow-x-hidden overscroll-contain px-4 py-6 xl:block 2xl:w-72">
          <OnThisPage headings={chapter.headings} />
        </aside>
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

async function Mark({ slug, progress }: { slug: string; progress: ProgressRows }) {
  const finished = !!(await progress).find((p) => p.slug === slug)?.finished;
  return <MarkAsRead slug={slug} initial={finished} key={String(finished)} />;
}
