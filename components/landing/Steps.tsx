import { Eyebrow } from "@/components/Mark";
import { Reveal } from "@/components/landing/Reveal";

const LOOP: [string, string][] = [
  ["Plan", "Write down what to build, why, and a prediction of the result, before any code."],
  ["Build", "Write the code in one small step, with an AI pair programmer."],
  ["Check", "Compare with Hugging Face and llama.cpp. Tests and benchmarks decide, not opinions."],
  ["Record", "Write the result down, matched or not. Wrong guesses and missed bars stay in the book."],
];

const COLS = 10;

/** A honeycomb with one coal per build step; they light up in order when it scrolls into view. */
function Honeycomb({ steps }: { steps: number }) {
  const rows = Math.ceil(steps / COLS);
  return (
    <svg viewBox={`0 0 ${COLS * 40 + 20} ${rows * 35 + 12}`} className="w-full" role="img" aria-label={`${steps} build steps`}>
      {Array.from({ length: steps }, (_, i) => {
        const x = (i % COLS) * 40 + 20 + (Math.floor(i / COLS) % 2) * 20;
        const y = Math.floor(i / COLS) * 35 + 23;
        return (
          <path
            key={i}
            className="step-coal"
            style={{ "--i": i } as React.CSSProperties}
            d={`M${x} ${y - 17}l14.700 8.500v17l-14.700 8.500l-14.700 -8.500v-17z`}
            fill={i === steps - 1 ? "#fff" : "#ffc48a"}
            fillOpacity={i === steps - 1 ? 1 : 0.3 + ((i * 29) % 60) / 100}
            stroke={i === steps - 1 ? "#fff" : "none"}
            strokeWidth="4"
            strokeLinejoin="round"
          />
        );
      })}
    </svg>
  );
}

export function Steps({ steps }: { steps: number }) {
  return (
    <section id="method" className="mx-4 mt-28 scroll-mt-20 rounded-[40px] bg-ember px-6 py-20 text-white sm:px-10 sm:py-24">
      <div className="mx-auto grid max-w-6xl gap-14 lg:grid-cols-[5fr_6fr] lg:gap-20">
        <Reveal>
          <Eyebrow light>How it was written</Eyebrow>
          <h2 className="display mt-4 text-5xl leading-[0.95] sm:text-7xl">{steps} steps, one loop</h2>
          <p className="mt-6 text-lg leading-relaxed">
            Every step of the engine went through the same four moves, and the build log kept all of them, including the
            predictions that were wrong. The book is that log, rewritten for readers.
          </p>
          <div className="mt-10 max-w-md">
            <Honeycomb steps={steps} />
            <p className="mt-3 text-sm">One coal for every step so far. The white one is the latest in the book.</p>
          </div>
        </Reveal>
        <ol className="self-center">
          {LOOP.map(([title, text], i) => (
            <Reveal key={title} as="li" delay={i * 100} className="border-t border-white/35 py-7 last:border-b sm:py-8">
              <h3 className="display text-5xl leading-none sm:text-7xl">{title}</h3>
              <p className="mt-3 max-w-md text-lg leading-relaxed">{text}</p>
            </Reveal>
          ))}
        </ol>
      </div>
    </section>
  );
}
