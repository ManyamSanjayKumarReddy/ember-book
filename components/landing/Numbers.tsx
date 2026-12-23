import { Art } from "@/components/Art";
import { Reveal } from "@/components/landing/Reveal";
import { ART } from "@/lib/art";

/** One bar of a comparison: `to` is its length in % of the row, `from` starts the paler part of a range. */
function Bar({ name, value, to, from = to, strong = false }: { name: string; value: string; to: number; from?: number; strong?: boolean }) {
  return (
    <div className="grid grid-cols-[5.5rem_1fr] items-center gap-3 text-sm sm:text-base">
      <span className={strong ? "font-semibold" : "text-white/80"}>{name}</span>
      <span className="flex items-center gap-3">
        <span className="relative h-7 flex-1">
          <span className={`bar absolute inset-y-0 left-0 rounded-r-full ${strong ? "bg-white/45" : "bg-white/25"}`} style={{ width: `${to}%` }} />
          {strong && <span className="bar absolute inset-y-0 left-0 rounded-r-full bg-white" style={{ width: `${from}%` }} />}
        </span>
        <span className="w-16 shrink-0 text-right font-semibold tabular-nums">{value}</span>
      </span>
    </div>
  );
}

const tile = "relative isolate flex h-full flex-col justify-between overflow-hidden rounded-[32px] p-6 sm:p-8";
const figure = "display text-6xl leading-[0.9] tabular-nums sm:text-8xl";

/** The four figures, as scenes. The bars are drawn to scale from the same figures. */
export function Numbers() {
  return (
    <div className="mx-auto grid max-w-6xl gap-4 lg:grid-cols-12">
      <Reveal className="lg:col-span-7">
        <div className={`${tile} min-h-[24rem] bg-ember text-white`}>
          <div>
            <p className={figure}>1.2–1.4×</p>
            <p className="mt-4 text-2xl font-semibold tracking-[-0.035em]">faster than llama.cpp on prompts</p>
          </div>
          <div className="mt-10 space-y-2.5">
            <Bar name="Ember" value="1.2–1.4" to={100} from={86} strong />
            <Bar name="llama.cpp" value="1" to={71.4} />
            <p className="pt-2 text-sm text-white">Same model files, same laptop CPU (Chapter 15)</p>
          </div>
        </div>
      </Reveal>
      <Reveal delay={90} className="lg:col-span-5">
        <div className={`${tile} on-dark min-h-[24rem]`}>
          <Art src={ART.cores} className="-z-10" />
          <span className="tile-shade absolute inset-0 -z-10" aria-hidden />
          <div>
            <p className={figure}>107%</p>
            <p className="mt-4 text-2xl font-semibold tracking-[-0.035em]">of vLLM&apos;s speed for one user, same GPU</p>
          </div>
          <div className="mt-10 space-y-2.5">
            <Bar name="Ember" value="107" to={100} strong />
            <Bar name="vLLM" value="100" to={93.5} />
            <p className="pt-2 text-sm text-white/85">bf16 on an L4; 104% with 128 users (Chapter 24)</p>
          </div>
        </div>
      </Reveal>
      <Reveal delay={60} className="lg:col-span-5">
        <div className={`${tile} min-h-[15rem] bg-panel`}>
          <p className={`${figure} text-accent`}>~$29</p>
          <div className="mt-8">
            <p className="text-2xl font-semibold tracking-[-0.035em]">of rented GPU time so far</p>
            <p className="mt-1 text-muted">An L4 by the second, nothing left running</p>
          </div>
        </div>
      </Reveal>
      <Reveal delay={150} className="lg:col-span-7">
        <div className={`${tile} on-dark min-h-[15rem]`}>
          <Art src={ART.circuit} className="-z-10" />
          <span className="tile-shade absolute inset-0 -z-10" aria-hidden />
          <p className={figure}>14 GB</p>
          <div className="mt-8">
            <p className="text-2xl font-semibold tracking-[-0.035em]">laptop, no GPU</p>
            <p className="mt-1 text-white/85">Where all of it started</p>
          </div>
        </div>
      </Reveal>
    </div>
  );
}
