"use client";

import { useEffect, useRef, useState } from "react";

/**
 * A fixed-width counter, "000,000,042": leading zeros dimmed, each digit a strip of 0–9 that rolls to its value the
 * first time the counter scrolls into view (rightmost digits last, like a mechanical counter settling).
 */
export function Odometer({ value, digits = 9 }: { value: number; digits?: number }) {
  const ref = useRef<HTMLSpanElement>(null);
  const [on, setOn] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    if (matchMedia("(prefers-reduced-motion: reduce)").matches) return void requestAnimationFrame(() => setOn(true));
    const io = new IntersectionObserver(
      ([e]) => {
        if (e.isIntersecting) {
          setOn(true);
          io.disconnect();
        }
      },
      { threshold: 0.4 },
    );
    io.observe(el);
    return () => io.disconnect();
  }, []);

  const text = String(Math.max(0, Math.floor(value))).padStart(digits, "0").slice(-digits);
  const firstSignificant = Math.min(text.search(/[1-9]/) === -1 ? digits - 1 : text.search(/[1-9]/), digits - 1);
  const cells: React.ReactNode[] = [];
  [...text].forEach((d, i) => {
    if (i > 0 && (digits - i) % 3 === 0)
      cells.push(
        <span key={`c${i}`} className={`odo-comma ${i <= firstSignificant ? "odo-dim" : ""}`}>
          ,
        </span>,
      );
    cells.push(
      <span key={i} className={`odo-cell ${i < firstSignificant ? "odo-dim" : ""}`}>
        <span
          className="odo-strip"
          style={{ transform: `translateY(-${(on ? +d : 0) * 10}%)`, transitionDelay: `${i * 70}ms` }}
        >
          {"0123456789".split("").map((n) => (
            <span key={n}>{n}</span>
          ))}
        </span>
      </span>,
    );
  });
  return (
    <span ref={ref} className="odo" aria-label={value.toLocaleString("en-US")} role="img">
      {cells}
    </span>
  );
}
