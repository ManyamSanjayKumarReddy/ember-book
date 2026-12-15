"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

/** Fixed header: transparent over the hero, a blurred paper background once the page scrolls. Rises in on load. */
export function LandingHeader({ stars, visitors, action }: { stars: React.ReactNode; visitors: React.ReactNode; action: React.ReactNode }) {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const on = () => setScrolled(scrollY > 8);
    on();
    addEventListener("scroll", on, { passive: true });
    return () => removeEventListener("scroll", on);
  }, []);
  return (
    <header
      className={`header-rise fixed inset-x-0 top-0 z-50 px-4 py-2 transition-[background-color,border-color,box-shadow,backdrop-filter] duration-300 ${
        scrolled ? "border-b border-line/70 bg-paper/75 shadow-[0_1px_12px_-6px_rgb(0_0_0/0.15)] backdrop-blur-md" : "border-b border-transparent"
      }`}
    >
      <nav className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-3">
        <Link href="/" className="group flex items-center gap-2.5">
          <span className="ember-dot grid h-8 w-8 place-items-center rounded-lg bg-ink transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:-rotate-6 group-hover:scale-110">
            <span className="h-2.5 w-2.5 rounded-full bg-accent" />
          </span>
          <span className="text-lg font-semibold tracking-tight">Ember</span>
        </Link>
        <ul className="hidden items-center gap-1 md:flex">
          {[
            ["/#engine", "The engine"],
            ["/#build", "What you build"],
            ["/#contents", "Contents"],
            ["/#live", "Live"],
          ].map(([href, label]) => (
            <li key={href}>
              <a href={href} className="rounded-lg px-3.5 py-2 text-sm font-medium text-muted transition-colors duration-150 hover:bg-panel hover:text-ink">
                {label}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex shrink-0 items-center gap-2">
          <span className="hidden sm:inline-flex">{visitors}</span>
          {stars}
          {action}
        </div>
      </nav>
    </header>
  );
}
