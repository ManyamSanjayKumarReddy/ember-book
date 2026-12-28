"use client";

import { useState } from "react";

export function CopyButton({ text, what }: { text: string; what?: string }) {
  const [said, setSaid] = useState("");
  const copy = async () => {
    const ok = await navigator.clipboard.writeText(text).then(() => true, () => false);
    setSaid(ok ? "Copied" : "Select it");
    setTimeout(() => setSaid(""), 1600);
  };
  return (
    <button type="button" onClick={copy} aria-label={said || (what ? `Copy: ${what}` : undefined)} className="min-h-10 min-w-[72px] shrink-0 rounded-[10px] px-3 text-[15px] font-medium text-[#d9d2c8] transition-colors hover:bg-white/10 hover:text-white">
      <span aria-live="polite">{said || "Copy"}</span>
    </button>
  );
}
