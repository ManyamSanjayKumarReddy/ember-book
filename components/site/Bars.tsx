/** Pairs of figures as bars: the longer one of a pair fills the width. */
export function Bars({ rows }: { rows: { label: string; value: number; of: number; hot: boolean }[] }) {
  return (
    <dl className="flex flex-col gap-5">
      {rows.map((r) => (
        <div key={r.label}>
          <div className="mb-2 flex items-baseline justify-between gap-4">
            <dt className="text-[17px] text-muted">{r.label}</dt>
            <dd className={`text-2xl font-medium tracking-[-0.03em] tabular-nums ${r.hot ? "text-[#ff8a4d]" : "text-white"}`}>{r.value.toLocaleString("en-US")}</dd>
          </div>
          <span aria-hidden className="block h-2.5 rounded-full bg-white/[0.07]">
            <span className={`bar block h-full rounded-full ${r.hot ? "bg-[linear-gradient(90deg,#b8330a,#ff8a4d)]" : "bg-white/35"}`} style={{ width: `${(100 * r.value) / r.of}%` }} />
          </span>
        </div>
      ))}
    </dl>
  );
}
