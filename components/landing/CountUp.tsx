"use client";

import { useEffect, useRef } from "react";

/** A number that counts up the first time it is seen. The server sends the real value, so it is right without scripts. */
export function CountUp({ value }: { value: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    const el = ref.current;
    if (!el || value < 2 || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e.isIntersecting) return;
      io.disconnect();
      const start = performance.now();
      const tick = (t: number) => {
        const k = Math.min(1, (t - start) / 1200);
        el.textContent = Math.round(value * (1 - Math.pow(1 - k, 3))).toLocaleString("en-US");
        if (k < 1) raf = requestAnimationFrame(tick);
      };
      raf = requestAnimationFrame(tick);
    });
    io.observe(el);
    return () => {
      io.disconnect();
      cancelAnimationFrame(raf);
      el.textContent = value.toLocaleString("en-US");
    };
  }, [value]);
  return <span ref={ref}>{value.toLocaleString("en-US")}</span>;
}
