"use client";

import { useEffect, useState } from "react";

type Heading = { depth: 2 | 3; id: string; text: string };

/** The chapter's sections, with the one being read highlighted. */
export function OnThisPage({ headings }: { headings: Heading[] }) {
  const [active, setActive] = useState<string>(headings[0]?.id ?? "");
  useEffect(() => {
    const els = headings.map((h) => document.getElementById(h.id)).filter(Boolean) as HTMLElement[];
    const onScroll = () => {
      let current = els[0]?.id ?? "";
      for (const el of els) if (el.getBoundingClientRect().top < 120) current = el.id;
      setActive(current);
    };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, [headings]);
  if (!headings.length) return null;
  return (
    <nav className="text-sm">
      <p className="mb-2 font-semibold uppercase tracking-wide text-muted text-xs">On this page</p>
      <ul className="space-y-1.5 border-l border-line">
        {headings.map((h) => (
          <li key={h.id} className={h.depth === 3 ? "pl-6" : "pl-3"}>
            <a
              href={`#${h.id}`}
              className={`-ml-px block border-l pl-3 leading-snug ${
                active === h.id ? "border-accent text-ink" : "border-transparent text-muted hover:text-ink"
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
