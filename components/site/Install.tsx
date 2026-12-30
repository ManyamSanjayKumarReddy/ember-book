"use client";

import { useState } from "react";

import { CopyButton } from "@/components/site/CopyButton";

const GET = "pip install ember-llm";
const HOW = {
  gpu: { label: "NVIDIA GPU", lines: [GET, "ember serve openai/gpt-oss-20b -d", "ember chat"], note: "For a card with 24 GB. Linux, Python 3.10 or newer." },
  cpu: { label: "CPU only", lines: [`${GET} --extra-index-url https://download.pytorch.org/whl/cpu`, "ember serve Qwen/Qwen2.5-0.5B-Instruct -d", "ember chat"], note: "A small model, to try it. Linux, Python 3.10 or newer." },
};

/** The commands, for a GPU or a CPU machine, with a copy button. */
export function Install() {
  const [on, setOn] = useState<keyof typeof HOW>("gpu");
  return (
    <div className="panel-solid w-full max-w-[600px] text-left">
      <div className="flex items-center justify-between gap-3 border-b border-white/10 p-2">
        <div role="group" aria-label="Your machine" className="flex">
          {(["gpu", "cpu"] as const).map((k) => (
            <button
              key={k}
              type="button"
              aria-pressed={on === k}
              onClick={() => setOn(k)}
              className={`min-h-10 rounded-[10px] px-4 text-[15px] font-medium transition-colors ${on === k ? "bg-white/10 text-white" : "text-muted hover:text-white"}`}
            >
              {HOW[k].label}
            </button>
          ))}
        </div>
        <CopyButton text={HOW[on].lines.join("\n")} />
      </div>
      <code className="block px-5 py-4 font-mono text-[15px] leading-[1.9]">
        {HOW[on].lines.map((l) => (
          <span key={l} className="flex gap-3">
            <span aria-hidden className="select-none text-[#ff7434]">$</span>
            <span className="min-w-0 [overflow-wrap:anywhere]">{l}</span>
          </span>
        ))}
      </code>
      <p className="border-t border-white/10 px-5 py-3 text-sm text-muted">{HOW[on].note}</p>
    </div>
  );
}
