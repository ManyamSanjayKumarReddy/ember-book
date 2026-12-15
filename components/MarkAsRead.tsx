"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState, useTransition } from "react";

const Check = ({ className = "h-4 w-4" }: { className?: string }) => (
  <svg viewBox="0 0 16 16" className={className} aria-hidden>
    <path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
  </svg>
);

/**
 * The end of a chapter. The only way a chapter gets its tick is the reader saying so here; once ticked, the next
 * chapter is one click away and the tick can be undone.
 */
export function MarkAsRead({
  slug,
  initial,
  next,
}: {
  slug: string;
  initial: boolean;
  next?: { slug: string; name: string };
}) {
  const router = useRouter();
  const [done, setDone] = useState(initial);
  const [failed, setFailed] = useState(false);
  const [pending, start] = useTransition();

  const set = (value: boolean) => {
    setDone(value);
    setFailed(false);
    start(async () => {
      const r = await fetch("/api/progress/finished", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug, finished: value }),
      }).catch(() => null);
      if (!r?.ok) {
        setDone(!value);
        setFailed(true);
        return;
      }
      router.refresh(); // the ticks in the contents
    });
  };

  return (
    <section
      aria-live="polite"
      className={`mt-16 overflow-hidden rounded-3xl border font-sans transition-colors duration-500 ${
        done ? "border-accent/40 bg-accent-soft/60" : "border-line bg-panel/60"
      }`}
    >
      <div className="flex flex-col gap-5 p-6 sm:flex-row sm:items-center sm:p-7">
        <span
          className={`grid h-12 w-12 shrink-0 place-items-center rounded-2xl transition-all duration-500 ease-[cubic-bezier(0.34,1.56,0.64,1)] ${
            done ? "rotate-0 scale-100 bg-accent text-white shadow-[0_10px_24px_-10px_var(--accent)]" : "-rotate-6 border border-dashed border-line text-muted"
          }`}
        >
          <Check className={`h-5 w-5 transition-all duration-500 ${done ? "scale-100 opacity-100" : "scale-75 opacity-40"}`} />
        </span>
        <div className="min-w-0 flex-1">
          <p className="text-lg font-medium tracking-tight">{done ? "Marked as read" : "Finished this chapter?"}</p>
          <p className="mt-0.5 text-sm text-muted">
            {failed
              ? "That did not save. Please try again."
              : done
                ? "It has a tick in the contents now."
                : "Tick it, and the contents will show which chapters you have read. Only you can tick or untick it."}
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap items-center gap-2">
          {done ? (
            <>
              <button
                onClick={() => set(false)}
                disabled={pending}
                className="rounded-xl px-3.5 py-2 text-sm text-muted transition-colors hover:bg-paper hover:text-ink disabled:opacity-60"
              >
                Undo
              </button>
              {next && (
                <Link
                  href={`/read/${next.slug}`}
                  className="group inline-flex items-center gap-2 rounded-xl bg-ink px-4 py-2.5 text-sm font-medium text-paper transition-transform duration-200 hover:-translate-y-0.5 active:scale-[0.97]"
                >
                  Next chapter
                  <svg viewBox="0 0 16 16" className="h-4 w-4 transition-transform duration-300 group-hover:translate-x-0.5" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="M3 8h10M9 4l4 4-4 4" />
                  </svg>
                </Link>
              )}
            </>
          ) : (
            <button
              onClick={() => set(true)}
              disabled={pending}
              className="inline-flex items-center gap-2 rounded-xl bg-accent px-4 py-2.5 text-sm font-medium text-white shadow-[0_8px_20px_-10px_var(--accent)] transition-all duration-200 hover:-translate-y-0.5 hover:brightness-110 active:scale-[0.97] disabled:opacity-60"
            >
              <Check />
              Mark as read
            </button>
          )}
        </div>
      </div>
      {done && next && (
        <p className="border-t border-accent/20 px-6 py-3 text-xs text-muted sm:px-7">
          Up next: <span className="text-ink">{next.name}</span>
        </p>
      )}
    </section>
  );
}
