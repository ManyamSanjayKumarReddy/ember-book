"use client";

import { useEffect, useState } from "react";

/** A thin bar under the top bar: how far through the chapter you are. */
export function ScrollProgress() {
  const [p, setP] = useState(0);
  useEffect(() => {
    const update = () => {
      const max = document.documentElement.scrollHeight - window.innerHeight;
      setP(max > 0 ? Math.min(1, window.scrollY / max) : 0);
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, []);
  return (
    <div className="h-0.5 w-full bg-transparent" aria-hidden>
      <div className="h-full bg-accent transition-[width] duration-150" style={{ width: `${p * 100}%` }} />
    </div>
  );
}
