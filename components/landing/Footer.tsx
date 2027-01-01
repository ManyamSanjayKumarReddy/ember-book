import Link from "next/link";

import { Art } from "@/components/Art";
import { Mark } from "@/components/Mark";
import { Reveal } from "@/components/landing/Reveal";
import { SOCIALS, SocialIcon, type Social } from "@/components/landing/SocialIcons";
import { Sponsor } from "@/components/site/Sponsor";
import { ART } from "@/lib/art";
import { ENGINE_URL } from "@/lib/github";
import { HUB_URL } from "@/lib/hub";

const external = (href: string) => href.startsWith("http");
/** The guides are Mintlify's pages behind a rewrite, not pages of this app. */
const plain = (href: string) => href.startsWith("/docs");

const COLUMNS: { title: string; links: [string, string, Social?][] }[] = [
  {
    title: "Use it",
    links: [
      ["Quickstart", "/docs/quickstart"],
      ["Coding agents", "/docs/agents"],
      ["Chat and apps", "/docs/apps"],
      ["API", "/docs/api"],
      ["Docker", "/docs/docker"],
      ["Benchmarks", "/benchmarks"],
      ["Ember Hub", HUB_URL],
    ],
  },
  {
    title: "Understand it",
    links: [
      ["The book", "/read"],
      ["Glossary", "/read/glossary"],
      ["How we benchmark", "/read/how-we-benchmark"],
      ["Roadmap", "/read/vision-and-roadmap"],
    ],
  },
  {
    title: "Connect",
    links: SOCIALS.map((x) => [x.label, x.href, x.name] as [string, string, Social]),
  },
  {
    title: "Project",
    links: [
      ["Source on GitHub", ENGINE_URL],
      ["License", `${ENGINE_URL}/blob/main/LICENSE`],
      ["Privacy", "/privacy"],
    ],
  },
];

export function Footer() {
  return (
    <footer className="on-dark relative isolate overflow-hidden px-6 pt-20 sm:px-12">
      <Art src={ART.silkLow} className="-z-10 object-bottom" />
      <div className="footer-shade absolute inset-0 -z-10" aria-hidden />
      <div className="relative z-10 mx-auto grid max-w-6xl gap-12 lg:grid-cols-[1fr_1.85fr] lg:gap-14">
        <Reveal className="flex flex-col justify-between text-center lg:text-left">
          <p className="display text-4xl leading-[1.05] sm:text-5xl">
            Run coding agents
            <br />
            on your own GPU
          </p>
          <div className="mt-6 text-xs leading-relaxed text-muted">
            <p>© {2026} Ember. The engine is Apache 2.0, the book is free to read.</p>
            <p className="mt-0.5">
              Written and built by{" "}
              <a href="https://github.com/ManyamSanjayKumarReddy" target="_blank" rel="noreferrer" className="font-semibold hover:text-ink">
                @ManyamSanjayKumarReddy
              </a>
              , with Claude as pair programmer.
            </p>
            <div className="mt-5">
              <Sponsor small />
            </div>
            <div className="mt-5 flex justify-center gap-2 lg:justify-start">
              {SOCIALS.map((x) => (
                <a
                  key={x.name}
                  href={x.href}
                  target="_blank"
                  rel="noreferrer"
                  aria-label={x.label}
                  title={x.label}
                  className="grid h-9 w-9 place-items-center rounded-xl border border-line bg-paper/60 text-muted backdrop-blur transition-all duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] hover:-translate-y-0.5 hover:border-accent hover:text-accent"
                >
                  <SocialIcon name={x.name} />
                </a>
              ))}
            </div>
          </div>
        </Reveal>
        <div className="grid grid-cols-2 gap-x-6 gap-y-10 text-center sm:grid-cols-4 sm:text-left">
          {COLUMNS.map((col, i) => (
            <Reveal key={col.title} delay={120 + i * 90}>
              <h3 className="text-base font-semibold tracking-[-0.03em] text-ink">{col.title}</h3>
              <ul className="mt-4 space-y-2.5">
                {col.links.map(([label, href, icon]) => {
                  const cls = "group relative inline-flex items-center py-0.5 text-sm font-medium text-muted transition-colors duration-200 hover:text-ink";
                  const dot = (
                    <span
                      aria-hidden
                      className="pointer-events-none absolute left-full top-1/2 ml-2 h-1.5 w-1.5 -translate-y-1/2 scale-0 rounded-full bg-accent opacity-0 transition-all duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:scale-100 group-hover:opacity-100"
                    />
                  );
                  return (
                    <li key={label}>
                      {external(href) ? (
                        <a href={href} target="_blank" rel="noreferrer" className={`${cls} gap-2`}>
                          {icon && <SocialIcon name={icon} className="h-3.5 w-3.5 opacity-70 transition-opacity group-hover:opacity-100" />}
                          {label}
                          {dot}
                        </a>
                      ) : plain(href) ? (
                        <a href={href} className={cls}>
                          {label}
                          {dot}
                        </a>
                      ) : (
                        <Link href={href} className={cls}>
                          {label}
                          {dot}
                        </Link>
                      )}
                    </li>
                  );
                })}
              </ul>
            </Reveal>
          ))}
        </div>
      </div>
      <p
        aria-hidden
        className="wordmark relative z-0 mx-auto mt-16 flex max-w-6xl select-none items-center justify-center gap-[0.12em] font-semibold leading-[0.8] tracking-[-0.06em]"
      >
        <Mark className="h-[0.78em]" />
        Ember
      </p>
    </footer>
  );
}
