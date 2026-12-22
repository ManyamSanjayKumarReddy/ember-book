"use client";

import MiniSearch from "minisearch";
import Link from "next/link";
import { useEffect, useMemo, useRef, useState } from "react";

type Doc = { id: string; slug: string; chapter: string; label?: string; section: string; text: string };

/** Full-text search over every section of the book. The index is fetched (signed in only) on first open. */
export function Search() {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const [docs, setDocs] = useState<Doc[] | null>(null);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setOpen(true);
      } else if (e.key === "Escape") setOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (!open) return;
    input.current?.focus();
    if (docs) return;
    fetch("/api/search")
      .then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
      .then(setDocs)
      .catch(() => setError("Search isn't available right now."));
  }, [open, docs]);

  const index = useMemo(() => {
    if (!docs) return null;
    const ms = new MiniSearch<Doc>({
      fields: ["section", "text", "chapter"],
      storeFields: ["slug", "chapter", "label", "section", "text"],
      searchOptions: { boost: { section: 3, chapter: 2 }, prefix: true, fuzzy: 0.15 },
    });
    ms.addAll(docs);
    return ms;
  }, [docs]);

  const results = index && q.trim() ? index.search(q).slice(0, 12) : [];

  function snippet(text: string) {
    const first = q.trim().split(/\s+/)[0]?.toLowerCase() ?? "";
    const i = Math.max(0, text.toLowerCase().indexOf(first));
    const start = Math.max(0, i - 60);
    return (start > 0 ? "…" : "") + text.slice(start, start + 180) + "…";
  }

  return (
    <>
      <button
        onClick={() => setOpen(true)}
        className="flex h-9 items-center gap-2 rounded-full bg-panel px-3.5 text-sm text-muted transition-colors hover:text-ink sm:w-56"
      >
        <svg viewBox="0 0 16 16" className="h-4 w-4" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden>
          <circle cx="7" cy="7" r="4.2" />
          <path d="M10.2 10.2l3.3 3.3" />
        </svg>
        <span>Search</span>
        <kbd className="ml-auto hidden text-xs sm:inline">Ctrl K</kbd>
      </button>
      {open && (
        <div className="fixed inset-0 z-50 flex items-start justify-center bg-black/50 p-4 pt-[10vh] backdrop-blur-sm" onClick={() => setOpen(false)}>
          <div className="w-full max-w-2xl overflow-hidden rounded-3xl border border-line bg-paper shadow-2xl" onClick={(e) => e.stopPropagation()}>
            <input
              ref={input}
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="Search the book: KV cache, perplexity, AVX-VNNI…"
              className="w-full border-b border-line bg-transparent px-6 py-4 text-lg outline-none"
            />
            <div className="max-h-[60vh] overflow-y-auto p-2">
              {error && <p className="p-3 text-sm text-muted">{error}</p>}
              {!error && !docs && <p className="p-3 text-sm text-muted">Loading…</p>}
              {docs && q.trim() && results.length === 0 && <p className="p-3 text-sm text-muted">No matches.</p>}
              {results.map((r) => (
                <Link
                  key={r.id}
                  href={`/read/${r.slug}${String(r.id).includes("#") && String(r.id).split("#")[1] ? "#" + String(r.id).split("#")[1] : ""}`}
                  onClick={() => setOpen(false)}
                  className="block rounded-2xl px-4 py-3 hover:bg-panel"
                >
                  <p className="text-xs text-muted">{r.label ? `${/^\d+$/.test(r.label) ? "Ch." : "App."} ${r.label} · ` : ""}{r.chapter}</p>
                  <p className="font-medium">{r.section}</p>
                  <p className="mt-1 line-clamp-2 text-sm text-muted">{snippet(r.text)}</p>
                </Link>
              ))}
            </div>
          </div>
        </div>
      )}
    </>
  );
}
