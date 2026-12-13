import { Suspense } from "react";

import { SignInButton } from "@/components/SignInButton";

export const metadata = { title: "Sign in" };

export default function SignIn(props: PageProps<"/sign-in">) {
  return (
    <main className="mx-auto flex min-h-screen max-w-md flex-col justify-center px-6">
      <p className="text-sm font-medium uppercase tracking-widest text-accent">Ember · the book</p>
      <h1 className="mt-2 font-serif text-3xl font-semibold">Building an LLM Inference Engine from Scratch</h1>
      <p className="mt-3 text-muted">This book is private. Sign in with an invited GitHub account to read it.</p>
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
          {/not_allowed/i.test(error)
            ? "That GitHub account is not on the reader list for this book."
            : "Sign-in did not work. Please try again."}
        </p>
      )}
      <SignInButton next={next} />
    </>
  );
}
