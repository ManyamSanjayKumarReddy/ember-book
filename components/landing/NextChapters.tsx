import Link from "next/link";

import { Arrow } from "@/components/landing/Arrow";
import { splitTitle, type TocEntry } from "@/lib/book";

/** The closing section's list: three chapters to go on with, from the reader's place (or from Chapter 1). */
export function NextChapters({ chapters, minutes }: { chapters: TocEntry[]; minutes: Record<string, number> }) {
  return (
    <ol className="border-t border-white/20">
      {chapters.map((c) => (
        <li key={c.slug}>
          <Link href={`/read/${c.slug}`} className="group flex items-center gap-4 border-b border-white/20 py-5 transition-colors duration-200 hover:border-[#ff7434]">
            <span className="w-8 shrink-0 text-lg font-semibold tabular-nums text-[#ff9a5c]">{c.label ?? "·"}</span>
            <span className="min-w-0 flex-1 text-xl font-semibold leading-tight tracking-[-0.035em] transition-transform duration-300 group-hover:translate-x-1">
              {splitTitle(c.title)[0]}
            </span>
            {minutes[c.slug] && <span className="shrink-0 text-sm tabular-nums text-white/75">{minutes[c.slug]} min</span>}
            <Arrow className="h-5 w-5 shrink-0 transition-transform duration-300 group-hover:translate-x-1" />
          </Link>
        </li>
      ))}
    </ol>
  );
}
