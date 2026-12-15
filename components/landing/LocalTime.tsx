"use client";

import { useEffect, useState } from "react";

/** A time shown in the reader's own time zone (UTC until the page has loaded, so server and browser agree). */
export function LocalTime({ iso }: { iso: string }) {
  const d = new Date(iso);
  const [text, setText] = useState(`${d.toISOString().slice(11, 16)} UTC`);
  useEffect(() => {
    const t = new Date(iso).toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZoneName: "short" });
    requestAnimationFrame(() => setText(t));
  }, [iso]);
  return <time dateTime={iso}>{text}</time>;
}
