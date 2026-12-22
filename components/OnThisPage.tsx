"use client";

import { useEffect, useRef, useState } from "react";

type Heading = { depth: 2 | 3; id: string; text: string };

/** Where a heading counts as "being read": this far below the top of the window. */
const LINE = 120;

/**
 * The chapter's sections, with the one being read highlighted. Heading positions are measured once (and again when the
 * page's size changes, e.g. fonts or images arriving); scrolling then only does a lookup in that list, at most once per
 * frame, so it never forces the browser to re-measure the page. The highlighted entry is kept in view inside the
 * panel without moving the page.
 */
export function OnThisPage({ headings }: { headings: Heading[] }) {
  const [active, setActive] = useState<string>(headings[0]?.id ?? "");
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => {
    const els = headings.map((h) => document.getElementById(h.id)).filter(Boolean) as HTMLElement[];
    if (!els.length) return;
    let tops: number[] = [];
    const measure = () => {
      tops = els.map((el) => el.getBoundingClientRect().top + window.scrollY);
    };
    let frame = 0;
    const update = () => {
      frame = 0;
      const y = window.scrollY + LINE;
      let i = 0;
      while (i + 1 < tops.length && tops[i + 1] <= y) i++;
      setActive(els[i].id);
    };
    const schedule = () => {
      if (!frame) frame = requestAnimationFrame(update);
    };
    measure();
    update();
    const ro = new ResizeObserver(() => {
      measure();
      schedule();
    });
    ro.observe(document.body);
    window.addEventListener("scroll", schedule, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      ro.disconnect();
      window.removeEventListener("scroll", schedule);
    };
  }, [headings]);

  useEffect(() => {
    const ul = list.current;
    const panel = ul?.closest("aside");
    const el = ul?.querySelector<HTMLElement>(`[data-id="${CSS.escape(active)}"]`);
    if (!panel || !el) return;
    const p = panel.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    const margin = p.height / 4;
    if (r.top < p.top + margin) panel.scrollBy({ top: r.top - p.top - margin });
    else if (r.bottom > p.bottom - margin) panel.scrollBy({ top: r.bottom - p.bottom + margin });
  }, [active]);

  if (!headings.length) return null;
  return (
    <nav className="text-sm">
      <p className="mb-2 text-sm font-semibold tracking-[-0.02em] text-ink">On this page</p>
      <ul ref={list} className="space-y-1.5 border-l border-line">
        {headings.map((h) => (
          <li key={h.id} className={h.depth === 3 ? "pl-4" : ""}>
            <a
              href={`#${h.id}`}
              data-id={h.id}
              className={`-ml-px block break-words border-l pl-3 leading-snug transition-colors ${
                active === h.id ? "border-accent font-medium text-accent" : "border-transparent text-muted hover:text-ink"
              }`}
            >
              {h.text}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
