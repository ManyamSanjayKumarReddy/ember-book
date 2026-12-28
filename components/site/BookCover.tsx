import { Art } from "@/components/Art";
import { BOOK_TITLE } from "@/content/outline";
import { ART } from "@/lib/art";
import type { TocEntry } from "@/lib/book";

/** The book as a thing on the table: its cover stands a little open, and opens further under the pointer to show the parts. */
export function BookCover({ toc, eager = false }: { toc: TocEntry[]; eager?: boolean }) {
  const parts = [...new Set(toc.map((c) => c.part))].map((p) => p.match(/^Part ([IVX]+):\s*(.+)$/)).filter((m) => m !== null);
  return (
    <div aria-hidden className="book">
      <div className="book-page">
        <p className="text-[1.35em] font-semibold tracking-[-0.03em]">Contents</p>
        <ul className="mt-[1.1em]">
          {parts.map(([, n, title]) => (
            <li key={n} className="flex gap-[0.8em] border-t border-[#d9d2c6] py-[0.62em] leading-snug">
              <span className="w-[1.9em] shrink-0 font-semibold text-[#c93a0c]">{n}</span>
              {title}
            </li>
          ))}
        </ul>
      </div>
      <div className="book-cover">
        <Art src={ART.hills} eager={eager} className="object-[45%_50%]" />
        <span className="absolute inset-0 bg-[linear-gradient(180deg,rgb(15_8_5/0.72),rgb(15_8_5/0.05)_60%)]" />
        <span className="absolute inset-y-0 left-0 w-[4%] bg-[rgb(15_8_5/0.35)]" />
        <span className="absolute left-[11.5%] right-[7%] top-[8%] text-[2em] font-semibold leading-[1.08] tracking-[-0.035em] text-white">{BOOK_TITLE}</span>
        <span className="absolute bottom-[6%] left-[11.5%] text-[1.15em] font-semibold tracking-[-0.03em] text-white">Ember</span>
      </div>
    </div>
  );
}
