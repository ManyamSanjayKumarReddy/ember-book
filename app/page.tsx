import Link from "next/link";
import { Suspense } from "react";

import { Toc } from "@/components/Toc";
import { TopBar } from "@/components/TopBar";
import { BOOK_SUBTITLE, BOOK_TITLE } from "@/content/outline";
import { requireReader } from "@/lib/access";
import { getToc } from "@/lib/book";

export default function Home() {
  return (
    <>
      <TopBar />
      <main className="mx-auto max-w-3xl px-6 py-12">
        <Suspense fallback={<p className="text-muted">Loading…</p>}>
          <Contents />
        </Suspense>
      </main>
    </>
  );
}

async function Contents() {
  await requireReader();
  const toc = await getToc();
  const written = toc.filter((c) => c.written);
  const first = written[0];
  return (
    <>
      <section className="mb-12 rounded-2xl border border-line bg-panel p-8">
        <p className="text-sm font-medium uppercase tracking-widest text-accent">Ember</p>
        <h1 className="mt-3 font-serif text-4xl font-semibold leading-tight">{BOOK_TITLE}</h1>
        <p className="mt-3 text-lg text-muted">{BOOK_SUBTITLE}</p>
        <p className="mt-6 text-sm text-muted">
          {written.length} of {toc.length} chapters written · private reading copy
        </p>
        {first && (
          <Link
            href={`/read/${first.slug}`}
            className="mt-6 inline-block rounded-lg bg-accent px-5 py-2.5 font-medium text-white hover:opacity-90"
          >
            Start reading
          </Link>
        )}
      </section>
      <h2 className="mb-4 text-xl font-semibold">Contents</h2>
      <Toc toc={toc} />
    </>
  );
}
