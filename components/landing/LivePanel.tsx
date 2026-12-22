import { Art, Sparks } from "@/components/Art";
import { Eyebrow } from "@/components/Mark";
import { CountUp } from "@/components/landing/CountUp";
import { LocalTime } from "@/components/landing/LocalTime";
import { Reveal } from "@/components/landing/Reveal";
import { ART } from "@/lib/art";
import { getSiteStats } from "@/lib/stats";

/** A total and its noun, in ember: "1 reader", "1,204 readers". */
function Total({ n, one, many }: { n: number; one: string; many: string }) {
  return (
    <span className="whitespace-nowrap tabular-nums text-[#ff9a5c]">
      <CountUp value={n} /> {n === 1 ? one : many}
    </span>
  );
}

/** "In the open": the site's own totals as one sentence, from its database, refreshed hourly. Counts only, never who. */
export async function LivePanel() {
  const stats = await getSiteStats();
  if (!stats) return null;
  return (
    <section id="live" className="mt-28 scroll-mt-20 px-4">
      <div className="on-dark relative isolate mx-auto max-w-6xl overflow-hidden rounded-[40px] px-6 py-16 sm:px-14 sm:py-24">
        <Art src={ART.smoke} className="-z-10" />
        <span className="smoke-shade absolute inset-0 -z-10" aria-hidden />
        <Sparks n={10} />
        <Reveal className="relative">
          <Eyebrow>Who is reading, in numbers</Eyebrow>
          <h2 className="display mt-8 max-w-4xl text-4xl leading-[1.12] sm:text-6xl">
            <Total n={stats.visitors} one="visitor" many="visitors" /> came by. <Total n={stats.readers} one="reader" many="readers" /> signed
            in, opened <Total n={stats.opened} one="chapter" many="chapters" /> and finished{" "}
            <span className="tabular-nums text-[#ff9a5c]">
              <CountUp value={stats.finished} />
            </span>
            .
          </h2>
          <p className="mt-10 max-w-xl leading-relaxed text-white/75">
            Straight from the book&apos;s own database, refreshed every hour. Totals only: nobody is named, and nothing here
            can be traced to one reader. Last counted <LocalTime iso={stats.at} />.{" "}
            <a href="/privacy" className="whitespace-nowrap font-medium text-white underline underline-offset-4">
              What is stored
            </a>
          </p>
        </Reveal>
      </div>
    </section>
  );
}
