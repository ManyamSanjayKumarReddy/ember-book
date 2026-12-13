"use client";

import { useEffect } from "react";

/** Adds a "Copy" button to every code block inside the element with id `targetId`. */
export function CodeCopy({ targetId }: { targetId: string }) {
  useEffect(() => {
    const root = document.getElementById(targetId);
    if (!root) return;
    const buttons: HTMLButtonElement[] = [];
    root.querySelectorAll("pre").forEach((pre) => {
      const b = document.createElement("button");
      b.textContent = "Copy";
      b.className =
        "absolute right-2 top-2 rounded border border-line bg-paper px-2 py-0.5 font-sans text-xs text-muted hover:text-ink";
      b.onclick = async () => {
        await navigator.clipboard.writeText(pre.querySelector("code")?.innerText ?? pre.innerText);
        b.textContent = "Copied";
        setTimeout(() => (b.textContent = "Copy"), 1500);
      };
      pre.appendChild(b);
      buttons.push(b);
    });
    return () => buttons.forEach((b) => b.remove());
  }, [targetId]);
  return null;
}
