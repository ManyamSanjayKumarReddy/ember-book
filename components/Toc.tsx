import Link from "next/link";

import type { TocEntry } from "@/lib/book";

/** The whole book: parts, chapters (written ones are links), with the current chapter highlighted. */
export function Toc({
  toc,
  current,
  progress = {},
}: {
  toc: TocEntry[];
  current?: string;
  /** How far the reader got in each chapter they opened (0..1). */
  progress?: Record<string, number>;
}) {
  const parts = [...new Set(toc.map((c) => c.part))];
  return (
    <nav className="space-y-5 text-sm">
      {parts.map((part) => (
        <div key={part}>
          <p className="mb-1.5 text-xs font-semibold uppercase tracking-wide text-muted">{part}</p>
          <ul className="space-y-0.5">
            {toc
              .filter((c) => c.part === part)
              .map((c) => {
                const label = c.label ? <span className="w-6 shrink-0 tabular-nums text-muted">{c.label}</span> : null;
                if (!c.written)
                  return (
                    <li key={c.slug} className="flex gap-1 rounded-md px-2 py-1 text-muted/60" title="Not written yet">
                      {label}
                      <span>{c.title}</span>
                    </li>
                  );
                return (
                  <li key={c.slug}>
                    <Link
                      href={`/read/${c.slug}`}
                      className={`flex gap-1 rounded-md px-2 py-1 ${
                        c.slug === current ? "bg-accent-soft font-medium text-ink" : "hover:bg-panel"
                      }`}
                    >
                      {label}
                      <span className="flex-1">{c.title}</span>
                      {c.slug in progress && (
                        <span className="shrink-0 pl-1 text-xs tabular-nums text-muted" title="How far you have read">
                          {progress[c.slug] >= 0.97 ? "✓" : `${Math.round(progress[c.slug] * 100)}%`}
                        </span>
                      )}
                    </Link>
                  </li>
                );
              })}
          </ul>
        </div>
      ))}
    </nav>
  );
}
