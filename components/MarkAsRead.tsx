"use client";

import { useRouter } from "next/navigation";
import { useState, useTransition } from "react";

/** The only way a chapter gets its tick: the reader says so. Clicking again takes the tick away. */
export function MarkAsRead({ slug, initial }: { slug: string; initial: boolean }) {
  const router = useRouter();
  const [done, setDone] = useState(initial);
  const [failed, setFailed] = useState(false);
  const [pending, start] = useTransition();

  const toggle = () => {
    const next = !done;
    setDone(next);
    setFailed(false);
    start(async () => {
      const r = await fetch("/api/progress/finished", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug, finished: next }),
      }).catch(() => null);
      if (!r?.ok) {
        setDone(!next);
        setFailed(true);
        return;
      }
      router.refresh(); // the ticks in the contents
    });
  };

  return (
    <div className="mt-16 flex flex-col items-center gap-2 text-center">
      <button
        onClick={toggle}
        disabled={pending}
        aria-pressed={done}
        className={`group inline-flex items-center gap-2.5 rounded-full border px-5 py-2.5 font-sans text-sm font-medium transition-all duration-300 ease-[cubic-bezier(0.2,0.8,0.2,1)] active:scale-95 ${
          done
            ? "border-accent bg-accent text-white shadow-[0_6px_20px_-8px_var(--accent)]"
            : "border-line bg-paper text-ink hover:border-accent hover:text-accent"
        }`}
      >
        <span
          className={`grid h-5 w-5 place-items-center rounded-full border transition-all duration-300 ${
            done ? "scale-110 border-white/70 bg-white/20" : "border-current"
          }`}
          aria-hidden
        >
          <svg viewBox="0 0 16 16" className={`h-3 w-3 transition-all duration-300 ${done ? "opacity-100" : "opacity-0 group-hover:opacity-60"}`}>
            <path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </span>
        {done ? "Read" : "Mark as read"}
      </button>
      <p className="font-sans text-xs text-muted">
        {failed ? "Could not save that. Please try again." : done ? "Ticked in the contents. Click again to undo." : "Adds a tick next to this chapter in the contents."}
      </p>
    </div>
  );
}
