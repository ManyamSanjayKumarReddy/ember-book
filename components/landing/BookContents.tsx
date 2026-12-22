import Link from "next/link";

import { Art } from "@/components/Art";
import { Arrow } from "@/components/landing/Arrow";
import { partArt } from "@/lib/art";
import type { TocEntry } from "@/lib/book";

/**
 * The contents on the landing page: one card per part, flowing in two columns. Each chapter shows its number, title,
 * minutes to read and, for a signed-in reader, the tick they gave it.
 */
export function BookContents({
  toc,
  minutes,
  finished,
}: {
  toc: TocEntry[];
  minutes: Record<string, number>;
  finished?: Set<string>;
}) {
  const parts = [...new Set(toc.map((c) => c.part))];
  return (
    <div className="columns-1 gap-4 md:columns-2">
      {parts.map((part) => {
        const chapters = toc.filter((c) => c.part === part);
        const m = part.match(/^(Part [IVX]+):\s*(.+)$/);
        const [kicker, title] = m ? [m[1], m[2]] : [part === "Front matter" ? "Start here" : "Reference", part];
        const total = chapters.reduce((n, c) => n + (minutes[c.slug] ?? 0), 0);
        return (
          <section key={part} className="mb-4 break-inside-avoid rounded-3xl border border-line bg-paper p-2">
            <header className="on-dark relative isolate mb-2 flex items-end justify-between gap-4 overflow-hidden rounded-2xl px-4 pb-4 pt-12">
              <Art src={partArt(part)} className="-z-10" />
              <span className="banner-shade absolute inset-0 -z-10" aria-hidden />
              <div>
                <p className="text-sm font-medium text-[#ff9a5c]">{kicker}</p>
                <h3 className="text-2xl font-semibold leading-tight tracking-[-0.04em]">{title}</h3>
              </div>
              <p className="shrink-0 pb-0.5 text-xs tabular-nums text-white/80">
                {chapters.length} {chapters.length === 1 ? "chapter" : "chapters"}
                {total > 0 && ` · ${total} min`}
              </p>
            </header>
            <ul>
              {chapters.map((c) => {
                const done = finished?.has(c.slug);
                const inner = (
                  <>
                    <span
                      className={`grid h-7 w-7 shrink-0 place-items-center rounded-lg text-xs font-medium tabular-nums transition-colors duration-200 ${
                        done ? "bg-ember text-white" : "bg-panel text-muted group-hover:bg-accent-soft group-hover:text-accent"
                      }`}
                      aria-label={done ? "read" : undefined}
                      title={done ? "You ticked this as read" : undefined}
                    >
                      {done ? (
                        <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" aria-hidden>
                          <path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
                        </svg>
                      ) : (
                        (c.label ?? "·")
                      )}
                    </span>
                    <span className="min-w-0 flex-1 text-[15px] leading-snug">{c.title}</span>
                    {c.written ? (
                      <span className="relative ml-2 flex w-12 shrink-0 justify-end text-xs tabular-nums text-muted">
                        <span className="transition-all duration-300 group-hover:-translate-x-2 group-hover:opacity-0">
                          {minutes[c.slug] ? `${minutes[c.slug]} min` : ""}
                        </span>
                        <span className="absolute right-0 top-1/2 -translate-y-1/2 translate-x-1 text-accent opacity-0 transition-all duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:translate-x-0 group-hover:opacity-100">
                          <Arrow />
                        </span>
                      </span>
                    ) : (
                      <span className="ml-2 shrink-0 text-xs text-muted/70">soon</span>
                    )}
                  </>
                );
                return (
                  <li key={c.slug}>
                    {c.written ? (
                      <Link href={`/read/${c.slug}`} className="group flex items-center gap-3 rounded-2xl px-3 py-2.5 transition-colors duration-200 hover:bg-panel">
                        {inner}
                      </Link>
                    ) : (
                      <div className="flex items-center gap-3 px-3 py-2.5 opacity-60">{inner}</div>
                    )}
                  </li>
                );
              })}
            </ul>
          </section>
        );
      })}
    </div>
  );
}
