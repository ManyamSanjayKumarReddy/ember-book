"use client";

import Link from "next/link";
import { useEffect, useRef, useState } from "react";

import { authClient } from "@/lib/auth-client";

type Props = { name: string; image: string | null; read: number; total: number; resume: { href: string; label: string; title: string } | null };

/** The reader's avatar and what is behind it: how much they have read, the way back in, and signing out. */
export function AccountMenu({ name, image, read, total, resume }: Props) {
  const [open, setOpen] = useState(false);
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const root = useRef<HTMLDivElement>(null);
  const button = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    const key = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      setOpen(false);
      button.current?.focus();
    };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", key);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", key);
    };
  }, [open]);

  const signOut = async () => {
    setState("busy");
    const { error } = await authClient.signOut().catch(() => ({ error: true }));
    if (error) return setState("failed");
    // A full load on purpose: no chapter stays in the router's memory after signing out.
    // eslint-disable-next-line @next/next/no-location-assign-relative-destination
    location.assign("/sign-in?out=1");
  };

  const face = (size: string) =>
    image ? (
      // eslint-disable-next-line @next/next/no-img-element
      <img src={image} alt="" className={`${size} rounded-full object-cover`} />
    ) : (
      <span className={`${size} grid place-items-center rounded-full bg-ember font-semibold text-white`}>{name.trim().charAt(0).toUpperCase() || "?"}</span>
    );

  return (
    <div ref={root} className="relative">
      <button
        ref={button}
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        aria-label="Your account"
        className={`block rounded-full p-0.5 ring-2 transition-shadow duration-200 ${open ? "ring-accent" : "ring-line hover:ring-accent"}`}
      >
        {face("h-8 w-8 text-sm")}
      </button>
      {open && (
        <div className="menu-in absolute right-0 top-full z-50 mt-3 w-72 overflow-hidden rounded-3xl border border-line bg-paper text-left text-ink shadow-[0_24px_60px_-20px_rgb(0_0_0/0.5)]">
          <div className="flex items-center gap-3 p-5 pb-4">
            {face("h-11 w-11 text-lg")}
            <div className="min-w-0">
              <p className="truncate font-semibold tracking-[-0.02em]">{name}</p>
              <p className="text-sm text-muted">
                {read} of {total} chapters read
              </p>
            </div>
          </div>
          <div className="mx-5 h-1.5 overflow-hidden rounded-full bg-line" aria-hidden>
            <div className="h-full rounded-full bg-ember" style={{ width: `${total ? (read / total) * 100 : 0}%` }} />
          </div>
          <div className="mt-4 border-t border-line p-2">
            {resume && (
              <Link href={resume.href} onClick={() => setOpen(false)} className="block rounded-2xl px-3 py-2.5 transition-colors hover:bg-panel">
                <span className="block text-sm text-muted">{resume.label}</span>
                <span className="block font-medium leading-snug">{resume.title}</span>
              </Link>
            )}
            <Link href="/#contents" onClick={() => setOpen(false)} className="block rounded-2xl px-3 py-2.5 transition-colors hover:bg-panel">
              All chapters
            </Link>
          </div>
          <div className="border-t border-line p-2">
            <button
              onClick={signOut}
              disabled={state === "busy"}
              className="flex w-full items-center justify-between rounded-2xl px-3 py-2.5 text-left transition-colors hover:bg-panel disabled:opacity-60"
            >
              {state === "busy" ? "Signing out…" : "Sign out"}
              <svg viewBox="0 0 16 16" className="h-4 w-4 text-muted" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                <path d="M6 2.5H3.5v11H6M7 8h6.5M11 5.5L13.5 8 11 10.5" />
              </svg>
            </button>
            {state === "failed" && <p role="alert" className="px-3 pb-2 text-sm text-accent">You are still signed in. Please try again.</p>}
          </div>
        </div>
      )}
    </div>
  );
}
