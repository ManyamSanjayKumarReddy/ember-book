import Link from "next/link";
import { Suspense } from "react";

import { SignInButton } from "@/components/SignInButton";

export const metadata = { title: "Sign in" };

export default function SignIn(props: PageProps<"/sign-in">) {
  return (
    <main className="hero-glow relative mx-auto flex min-h-screen max-w-md flex-col justify-center px-6">
      <Link href="/" className="text-sm font-medium uppercase tracking-widest text-accent">
        Ember · the book
      </Link>
      <h1 className="mt-3 text-4xl leading-[1.1] tracking-tight">Building an LLM Inference Engine from Scratch</h1>
      <p className="mt-4 text-muted">
        The book is free. Sign in with any GitHub account and it keeps your place in every chapter, and the ticks you
        give the chapters you have read.
      </p>
      <Suspense fallback={<SignInButton next="/" />}>
        <Form searchParams={props.searchParams} />
      </Suspense>
    </main>
  );
}

async function Form({ searchParams }: { searchParams: PageProps<"/sign-in">["searchParams"] }) {
  const sp = await searchParams;
  const one = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);
  const raw = one(sp.next) ?? "/";
  const next = raw.startsWith("/") && !raw.startsWith("//") && !raw.startsWith("/\\") ? raw : "/";
  const error = one(sp.error);
  return (
    <>
      {error && (
        <p className="mt-6 rounded-lg border border-red-300 bg-red-50 px-4 py-3 text-sm text-red-800 dark:border-red-900 dark:bg-red-950 dark:text-red-200">
          Sign-in did not work. Please try again.
        </p>
      )}
      <SignInButton next={next} className="mt-8 gap-3 rounded-2xl bg-ink px-6 py-3.5 text-paper shadow-[0_10px_30px_-12px_rgb(0_0_0/0.45)]" />
      <p className="mt-4 text-xs text-muted">
        Only your GitHub name, email and avatar are read. No repository access. <Link href="/privacy" className="underline hover:text-ink">Privacy</Link>
      </p>
    </>
  );
}
