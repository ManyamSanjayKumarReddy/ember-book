"use client";

import { useEffect, useRef } from "react";

/**
 * A thin bar under the top bar: how far through the chapter you are. Updated at most once per frame by setting a
 * transform directly (no React re-render, no layout), so it never makes scrolling stutter.
 */
export function ScrollProgress() {
  const bar = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let frame = 0;
    const update = () => {
      frame = 0;
      const max = document.documentElement.scrollHeight - window.innerHeight;
      const p = max > 0 ? Math.min(1, window.scrollY / max) : 0;
      if (bar.current) bar.current.style.transform = `scaleX(${p})`;
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    update();
    window.addEventListener("scroll", schedule, { passive: true });
    window.addEventListener("resize", schedule);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
    };
  }, []);
  return (
    <div className="pointer-events-none fixed inset-x-0 top-14 z-30 h-0.5" aria-hidden>
      <div ref={bar} className="h-full origin-left bg-accent will-change-transform" style={{ transform: "scaleX(0)" }} />
    </div>
  );
}
