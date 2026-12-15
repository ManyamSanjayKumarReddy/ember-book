import { LocalTime } from "@/components/landing/LocalTime";
import { Odometer } from "@/components/landing/Odometer";
import { Reveal } from "@/components/landing/Reveal";
import { getSiteStats } from "@/lib/stats";

const ROWS = [
  ["readers", "Readers", "Signed in with GitHub"],
  ["visitors", "Visitors", "Unique browsers"],
  ["opened", "Chapters opened", "By all readers"],
  ["finished", "Chapters finished", "Ticked as read"],
] as const;

const Screw = ({ className }: { className: string }) => (
  <span className={`live-screw absolute ${className}`} aria-hidden>
    <span />
  </span>
);

/** "In the open": the site's own totals, from its database, refreshed hourly. Counts only, never who. */
export async function LivePanel() {
  const stats = await getSiteStats();
  if (!stats) return null;
  return (
    <section id="live" className="mx-auto mt-28 max-w-6xl scroll-mt-20 px-6">
      <div className="grid gap-6 md:grid-cols-[1fr_1fr] md:items-end">
        <Reveal>
          <p className="text-sm font-medium uppercase tracking-widest text-accent">In the open</p>
          <h2 className="mt-4 text-4xl leading-[1.1] tracking-tight sm:text-5xl">Who is reading, in numbers</h2>
        </Reveal>
        <Reveal delay={100}>
          <p className="text-lg leading-relaxed text-muted">
            Straight from the book&apos;s own database, refreshed every hour. Totals only: nobody is named, and nothing
            here can be traced to one reader.
          </p>
        </Reveal>
      </div>
      <Reveal delay={150} className="mt-10">
        <div className="live-panel relative rounded-xl border px-7 py-2 sm:px-10">
          <Screw className="left-2.5 top-2.5" />
          <Screw className="right-2.5 top-2.5" />
          <Screw className="bottom-2.5 left-2.5" />
          <Screw className="bottom-2.5 right-2.5" />
          <div className="live-face overflow-hidden rounded-md border">
            <div className="flex items-center gap-4 border-b px-4 py-3 sm:px-5">
              <span className="font-mono text-[11px] font-semibold tracking-[0.25em] text-white/85">EMBER</span>
              <span className="live-ticks h-3 flex-1" aria-hidden />
              <span className="relative flex h-2 w-2" title="Live">
                <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
                <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-400" />
              </span>
            </div>
            {ROWS.map(([key, label, note]) => (
              <div key={key} className="grid items-center gap-3 border-b px-4 py-3 last:border-b-0 sm:grid-cols-[14rem_1fr] sm:px-5">
                <div className="flex items-center gap-2.5">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" aria-hidden />
                  <div>
                    <p className="font-mono text-sm uppercase tracking-[0.12em] text-white/85">{label}</p>
                    <p className="font-mono text-[11px] text-white/35">{note}</p>
                  </div>
                </div>
                <div className="live-display flex items-center justify-end rounded-md border px-4 py-2 sm:px-5">
                  <Odometer value={stats[key]} />
                </div>
              </div>
            ))}
          </div>
        </div>
      </Reveal>
      <p className="mt-4 text-center text-xs text-muted">
        Last counted <LocalTime iso={stats.at} /> · updated every hour ·{" "}
        <a href="/privacy" className="underline hover:text-ink">
          what is stored
        </a>
      </p>
    </section>
  );
}
