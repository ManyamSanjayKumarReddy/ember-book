"use client";

import { useEffect, useState } from "react";

/** Unique visitors so far (counted in Postgres by /api/visit). Fetched after the page loads; counts up when it arrives. */
export function VisitorCount() {
  const [target, setTarget] = useState<number | null>(null);
  const [shown, setShown] = useState(0);

  useEffect(() => {
    fetch("/api/visit", { method: "POST" })
      .then((r) => r.json())
      .then((d: { visitors: number | null }) => typeof d.visitors === "number" && setTarget(d.visitors))
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (target === null) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return void requestAnimationFrame(() => setShown(target));
    const start = performance.now();
    const ms = 900;
    let raf = 0;
    const tick = (t: number) => {
      const k = Math.min(1, (t - start) / ms);
      setShown(Math.round(target * (1 - Math.pow(1 - k, 3))));
      if (k < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [target]);

  return (
    <span
      title="Unique visitors, counted live in Postgres"
      className={`mr-2 inline-flex items-center gap-2 text-sm text-muted transition-opacity duration-500 ${target === null ? "opacity-0" : "opacity-100"}`}
    >
      <span className="live-ember" aria-hidden />
      <span>
        <span className="font-semibold tabular-nums text-ink">{shown.toLocaleString("en-US")}</span> {target === 1 ? "visitor" : "visitors"}
      </span>
    </span>
  );
}
