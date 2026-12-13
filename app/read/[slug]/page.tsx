import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Suspense } from "react";

import { CodeCopy } from "@/components/CodeCopy";
import { OnThisPage } from "@/components/OnThisPage";
import { ProgressTracker } from "@/components/ProgressTracker";
import { ScrollProgress } from "@/components/ScrollProgress";
import { Toc } from "@/components/Toc";
import { TopBar } from "@/components/TopBar";
import { requireReader } from "@/lib/access";
import { chapterName, getChapter, getNeighbours, getToc } from "@/lib/book";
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
  const [chapter, toc, { prev, next }, progress] = await Promise.all([
    getChapter(slug),
    getToc(),
    getNeighbours(slug),
    getAllProgress(reader.userId),
  ]);
  if (!chapter) notFound();
  const done = Object.fromEntries(progress.map((p) => [p.slug, p.ratio]));
  const here = progress.find((p) => p.slug === slug);
  const minutes = Math.max(1, Math.round(chapter.words / 230));

  return (
    <>
      <TopBar>
        <details className="lg:hidden">
          <summary className="cursor-pointer list-none rounded-md px-2 py-1 text-muted hover:bg-panel">☰</summary>
          <div className="absolute left-0 top-14 max-h-[80vh] w-80 overflow-y-auto border-b border-r border-line bg-paper p-4 shadow-lg">
            <Toc toc={toc} current={slug} progress={done} />
          </div>
        </details>
      </TopBar>
      <div className="sticky top-14 z-30">
        <ScrollProgress />
      </div>
      <div className="mx-auto flex max-w-[90rem]">
        <aside className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-72 shrink-0 overflow-y-auto border-r border-line p-5 lg:block">
          <Toc toc={toc} current={slug} progress={done} />
        </aside>
        <main className="min-w-0 flex-1 px-6 py-10 sm:px-10">
          <article className="mx-auto max-w-3xl">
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
            <ProgressTracker
              slug={slug}
              bodyId="chapter-body"
              saved={here ? { anchor: here.anchor, ratio: here.ratio } : null}
            />
            <nav className="mt-16 grid gap-4 border-t border-line pt-8 sm:grid-cols-2">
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
        <aside className="sticky top-14 hidden h-[calc(100vh-3.5rem)] w-64 shrink-0 overflow-y-auto p-5 xl:block">
          <OnThisPage headings={chapter.headings} />
        </aside>
      </div>
    </>
  );
}
