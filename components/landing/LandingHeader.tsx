"use client";

import Link from "next/link";
import { useEffect, useState } from "react";

import { Mark } from "@/components/Mark";
import { HUB_URL } from "@/lib/hub";

/** Fixed header: transparent over the hero (white type when that is dark: `hero`), a blurred background once the page scrolls. `dark`: the whole page is dark. Rises in on load. */
export function LandingHeader({ hero, dark, stars, visitors, action }: { hero: boolean; dark: boolean; stars?: React.ReactNode; visitors?: React.ReactNode; action?: React.ReactNode }) {
  const [scrolled, setScrolled] = useState(false);
  useEffect(() => {
    const on = () => setScrolled(scrollY > 8);
    on();
    addEventListener("scroll", on, { passive: true });
    return () => removeEventListener("scroll", on);
  }, []);
  return (
    <header
      className={`header-rise fixed inset-x-0 top-0 z-50 px-4 py-2 sm:px-6 transition-[background-color,border-color,box-shadow,backdrop-filter] duration-300 ${
        scrolled ? `${dark ? "on-dark bg-[#0c0a09]/80! " : "bg-paper/75 "}border-b border-line/70 shadow-[0_1px_12px_-6px_rgb(0_0_0/0.15)] backdrop-blur-md` : `border-b border-transparent ${hero || dark ? "on-dark" : ""}`
      }`}
    >
      <nav className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-2 sm:gap-3">
        <Link href="/" className="group flex items-center gap-2.5">
          <Mark className="h-8 transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:-rotate-6 group-hover:scale-110" />
          <span className="hidden text-2xl font-semibold tracking-[-0.045em] min-[430px]:inline">Ember</span>
          <span className="sr-only min-[430px]:hidden">Ember</span>
        </Link>
        <ul className="ml-auto flex items-center sm:gap-1">
          {[
            ["/docs", "Docs"],
            ["/benchmarks", "Benchmarks"],
            ["/read", "Book"],
            [HUB_URL, "Hub"],
          ].map(([href, label]) => (
            <li key={href} className={href === HUB_URL ? "max-[429px]:hidden" : undefined}>
              <a href={href} className="block rounded-lg px-1.5 py-3 min-[380px]:px-2 text-sm font-medium text-ink transition-colors duration-150 hover:bg-panel sm:px-3.5">
                {label}
              </a>
            </li>
          ))}
        </ul>
        <div className="flex shrink-0 items-center gap-2">
          {visitors && <span className="hidden lg:inline-flex">{visitors}</span>}
          {stars && <span className="hidden sm:inline-flex">{stars}</span>}
          {action}
        </div>
      </nav>
    </header>
  );
}
