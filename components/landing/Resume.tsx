import Link from "next/link";

import { Arrow } from "@/components/landing/Arrow";
import { chapterLabel, splitTitle } from "@/lib/book";
import type { Place } from "@/lib/resume";

export const bigButton = "gap-2.5 rounded-full bg-ink px-7 py-4 text-paper hover:-translate-y-0.5";

/** The hero's button for a returning reader, with the chapter it opens named beside it. */
export function Resume({ chapter, ratio, upNext }: Place) {
  const pct = Math.round(Math.min(1, Math.max(0, ratio)) * 100);
  return (
    <Link href={`/read/${chapter.slug}`} className="group flex flex-wrap items-center gap-x-5 gap-y-4 text-left">
      <span className={`inline-flex items-center font-medium transition-all duration-200 active:scale-[0.97] ${bigButton}`}>
        {upNext ? "Read the next chapter" : "Continue reading"}
        <Arrow className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-1" />
      </span>
      <span className="leading-snug">
        <span className="block font-semibold tracking-[-0.02em] underline-offset-4 group-hover:underline">{splitTitle(chapter.title)[0]}</span>
        <span className="block text-sm text-white/75">
          {chapterLabel(chapter)}
          {!upNext && pct > 0 && `, ${pct}% read`}
        </span>
      </span>
    </Link>
  );
}
