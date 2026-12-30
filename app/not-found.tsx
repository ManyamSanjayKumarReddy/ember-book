import Link from "next/link";

import { Art } from "@/components/Art";
import { Footer } from "@/components/landing/Footer";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { ART } from "@/lib/art";

export const metadata = { title: "Page not found" };

// Plain links to the guides: they come from another server, and the client router would not find them.
const WAYS = [
  { To: "a" as const, href: "/docs/quickstart", title: "Quickstart", text: "Install Ember and start your first model." },
  { To: "a" as const, href: "/docs", title: "Guides", text: "Coding agents, the config file, memory, the API." },
  { To: Link, href: "/read", title: "The book", text: "How an inference engine is built, chapter by chapter." },
  { To: Link, href: "/benchmarks", title: "Benchmarks", text: "What was measured, and how." },
];

/** Every address that leads nowhere, also a chapter that does not exist. */
export default function NotFound() {
  return (
    <>
      <SiteHeader hero />
      <main className="on-dark relative isolate flex min-h-svh flex-col justify-center overflow-hidden px-6 pb-20 pt-40">
        <Art src={ART.night} eager className="-z-10" />
        <div className="banner-shade absolute inset-0 -z-10" aria-hidden />
        <div className="mx-auto w-full max-w-5xl">
          <p className="ember-text text-lg font-semibold">404</p>
          <h1 className="display mt-3 text-5xl leading-[1] sm:text-7xl">There is no page here</h1>
          <p className="mt-5 max-w-xl text-lg leading-relaxed opacity-80">
            The address may have a typo, or the page has moved. One of these is probably what you were looking for:
          </p>
          <ul className="mt-10 grid gap-3 sm:grid-cols-2">
            {WAYS.map((w) => (
              <li key={w.href}>
                <w.To href={w.href} className="block h-full rounded-2xl border border-white/15 bg-black/30 p-5 transition-colors hover:border-white/40 hover:bg-black/50">
                  <span className="text-lg font-semibold">{w.title}</span>
                  <span className="mt-1 block opacity-75">{w.text}</span>
                </w.To>
              </li>
            ))}
          </ul>
        </div>
      </main>
      <Footer />
    </>
  );
}
