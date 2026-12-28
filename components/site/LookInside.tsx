"use client";

import Link from "next/link";
import { useState } from "react";

/** `rows`: a sentence, and the highlighted lines of code that do what it says. */
export type Part = { id: string; question: string; file: string; rows: [string, string][]; chapter: string; slug: string };

/** The engine's own code beside plain words: each sentence stands next to the lines it is about. */
export function LookInside({ parts }: { parts: Part[] }) {
  const [on, setOn] = useState(parts[0].id);
  return (
    <div>
      <div role="group" aria-label="Pieces of the engine" className="flex flex-wrap gap-2">
        {parts.map((p) => (
          <button
            key={p.id}
            type="button"
            aria-pressed={on === p.id}
            aria-controls={`code-${p.id}`}
            onClick={() => setOn(p.id)}
            className={`min-h-12 rounded-full px-5 text-left text-[17px] font-medium transition-colors sm:px-6 ${on === p.id ? "bg-ink text-paper" : "bg-paper text-ink hover:bg-line"}`}
          >
            {p.question}
          </button>
        ))}
      </div>
      {parts.map((p) => (
        <div key={p.id} id={`code-${p.id}`} hidden={on !== p.id} className="mt-8">
          <div className="overflow-hidden rounded-[24px] border border-line bg-paper">
            <div className="hidden border-b border-line text-sm text-muted lg:grid lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]">
              <p className="px-8 py-3.5">In plain words</p>
              <p className="on-dark px-8 py-3.5 font-mono text-[#c0b8ad]">{p.file}</p>
            </div>
            {p.rows.map(([words, html]) => (
              <div key={words} className="border-b border-line last:border-0 lg:grid lg:grid-cols-[minmax(0,5fr)_minmax(0,8fr)]">
                <p className="px-6 py-5 text-lg leading-relaxed sm:px-8">{words}</p>
                <div className="engine-code on-dark flex items-center px-6 py-5 text-[15px] leading-[1.8] sm:px-8">
                  <pre className="shiki">
                    <code className="whitespace-pre-wrap [overflow-wrap:anywhere]" dangerouslySetInnerHTML={{ __html: html }} />
                  </pre>
                </div>
              </div>
            ))}
          </div>
          <p className="mt-6 text-lg text-muted">
            <span className="lg:hidden">
              From <span className="font-mono text-base">{p.file}</span>.{" "}
            </span>
            <Link href={`/read/${p.slug}`} className="font-medium text-accent underline underline-offset-4">
              Chapter {p.chapter} of the book explains it from the beginning
            </Link>
          </p>
        </div>
      ))}
    </div>
  );
}
