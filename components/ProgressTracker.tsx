"use client";

import { useEffect, useRef, useState } from "react";

type Saved = { anchor: string; ratio: number } | null;

/**
 * Remembers where you are in a chapter. Coming back to the chapter (without a #section in the URL) scrolls to the
 * section you were reading; while you read, the section at the top of the screen is saved every few seconds and when
 * the tab is hidden or closed.
 */
export function ProgressTracker({ slug, saved, bodyId }: { slug: string; saved: Saved; bodyId: string }) {
  const savedAnchor = saved?.anchor ?? "";
  const savedRatio = saved?.ratio ?? 0;
  const [resumed, setResumed] = useState<string | null>(null);
  const last = useRef("");

  useEffect(() => {
    // 1. Restore. The saved position streams in after the text, so if the reader has already started scrolling,
    //    leave them where they are (the chapter page's text never waits for the database).
    if (!location.hash && savedRatio > 0.02 && scrollY < 200) {
      const el = savedAnchor ? document.getElementById(savedAnchor) : null;
      if (el) el.scrollIntoView({ block: "start", behavior: "instant" });
      else window.scrollTo({ top: savedRatio * (document.documentElement.scrollHeight - innerHeight), behavior: "instant" });
      const label = el?.textContent?.replace(/^#\s*/, "") || "where you left off";
      requestAnimationFrame(() => setResumed(label));
    }

    // 2. Save.
    const where = () => {
      const max = document.documentElement.scrollHeight - innerHeight;
      const ratio = max > 0 ? Math.min(1, scrollY / max) : 0;
      let anchor = "";
      for (const h of document.querySelectorAll<HTMLElement>(`#${bodyId} h2[id], #${bodyId} h3[id]`)) {
        if (h.getBoundingClientRect().top > 140) break;
        anchor = h.id;
      }
      return { slug, anchor, ratio: Math.round(ratio * 1000) / 1000 };
    };
    const send = () => {
      const body = JSON.stringify(where());
      if (body === last.current) return;
      last.current = body;
      fetch("/api/progress", { method: "POST", body, keepalive: true, headers: { "Content-Type": "application/json" } }).catch(
        () => {},
      );
    };
    let timer: ReturnType<typeof setTimeout> | undefined;
    const onScroll = () => {
      clearTimeout(timer);
      timer = setTimeout(send, 1500);
    };
    const onHide = () => document.visibilityState === "hidden" && send();
    // Record the visit even if the reader does not scroll.
    const first = setTimeout(send, 3000);
    addEventListener("scroll", onScroll, { passive: true });
    document.addEventListener("visibilitychange", onHide);
    addEventListener("pagehide", send);
    return () => {
      clearTimeout(timer);
      clearTimeout(first);
      removeEventListener("scroll", onScroll);
      document.removeEventListener("visibilitychange", onHide);
      removeEventListener("pagehide", send);
      send();
    };
  }, [slug, savedAnchor, savedRatio, bodyId]);

  if (!resumed) return null;
  return (
    <div className="fixed bottom-5 left-1/2 z-50 flex w-max max-w-[calc(100vw-2rem)] -translate-x-1/2 items-center gap-4 rounded-full bg-ink py-3 pl-5 pr-4 text-sm text-paper shadow-xl">
      <span className="min-w-0 truncate">
        Resumed at <span className="font-medium">{resumed}</span>
      </span>
      <button
        className="shrink-0 font-medium underline underline-offset-4"
        onClick={() => {
          scrollTo({ top: 0 });
          setResumed(null);
        }}
      >
        Start from the top
      </button>
      <button className="shrink-0 opacity-70 hover:opacity-100" aria-label="Dismiss" onClick={() => setResumed(null)}>
        ✕
      </button>
    </div>
  );
}
