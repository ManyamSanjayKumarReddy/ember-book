import Link from "next/link";

import { splitTitle, type TocEntry } from "@/lib/book";

/** The whole book by part. The part being read is open; the others show how much of them is ticked. */
export function Toc({ toc, current, finished }: { toc: TocEntry[]; current?: string; /** Chapters the reader has ticked. */ finished?: Set<string> }) {
  const parts = [...new Set(toc.map((c) => c.part))];
  const here = toc.find((c) => c.slug === current)?.part;
  return (
    <nav aria-label="Contents" className="text-sm">
      {parts.map((part) => {
        const chapters = toc.filter((c) => c.part === part);
        const done = chapters.filter((c) => finished?.has(c.slug)).length;
        const m = part.match(/^Part [IVX]+:\s*(.+)$/);
        return (
          <details key={part} open={part === here} className="group/part border-b border-line last:border-0">
            <summary className="flex cursor-pointer list-none items-center gap-2 rounded-lg px-2 py-3 font-semibold tracking-[-0.02em] transition-colors hover:text-accent [&::-webkit-details-marker]:hidden">
              <span className="flex-1">{m ? m[1] : part}</span>
              <span className={`text-xs font-medium tabular-nums ${done === chapters.length ? "text-accent" : "text-muted"}`}>
                {done}/{chapters.length}
              </span>
              <svg viewBox="0 0 16 16" className="h-3.5 w-3.5 text-muted transition-transform duration-200 group-open/part:rotate-90" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <path d="M6 4l4 4-4 4" />
              </svg>
            </summary>
            <ul className="space-y-0.5 pb-3">
              {chapters.map((c) => {
                const active = c.slug === current;
                const inner = (
                  <>
                    <span className={`w-6 shrink-0 tabular-nums ${active ? "text-white/85" : "text-muted"}`}>{c.label ?? "·"}</span>
                    <span className="flex-1">{splitTitle(c.title)[0]}</span>
                    {finished?.has(c.slug) && (
                      <svg viewBox="0 0 16 16" role="img" aria-label="read" className={`mt-0.5 h-4 w-4 shrink-0 ${active ? "" : "text-accent"}`} fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <path d="M3.5 8.5l3 3 6-7" />
                      </svg>
                    )}
                  </>
                );
                const row = "flex gap-1 rounded-xl px-2.5 py-2 leading-snug";
                return (
                  <li key={c.slug}>
                    {c.written ? (
                      <Link
                        href={`/read/${c.slug}`}
                        title={c.title}
                        aria-current={active ? "page" : undefined}
                        className={`${row} ${active ? "bg-ember font-medium text-white" : "transition-colors hover:bg-panel"}`}
                      >
                        {inner}
                      </Link>
                    ) : (
                      <span className={`${row} text-muted/60`} title="Not written yet">{inner}</span>
                    )}
                  </li>
                );
              })}
            </ul>
          </details>
        );
      })}
    </nav>
  );
}
