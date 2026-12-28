import Link from "next/link";
import { Suspense } from "react";

import { Art, Sparks } from "@/components/Art";
import { Mark } from "@/components/Mark";
import { SignInButton } from "@/components/SignInButton";
import { ART } from "@/lib/art";
import { chapterLabel, getToc, splitTitle } from "@/lib/book";

export const metadata = { title: "Sign in" };

/** Signing in, and where signing out lands (?out=1): the scene on one side, one thing to do on the other. */
export default function SignIn(props: PageProps<"/sign-in">) {
  return (
    <main className="grid min-h-svh grid-rows-[auto_1fr] lg:grid-cols-[1.15fr_1fr] lg:grid-rows-1">
      <section className="on-dark relative isolate flex min-h-[34svh] flex-col justify-between overflow-hidden p-6 sm:p-10 lg:p-14">
        <Art src={ART.silkHero} eager className="hero-drift -z-10" />
        <div className="signin-shade absolute inset-0 -z-10" aria-hidden />
        <Sparks />
        <Link href="/" className="relative flex items-center gap-2.5 self-start text-2xl font-semibold tracking-[-0.045em]">
          <Mark className="h-9" /> Ember
        </Link>
        <p className="display relative max-w-2xl text-4xl leading-[1] sm:text-6xl xl:text-7xl">
          Build an LLM inference engine <span className="ember-text">from scratch</span>
        </p>
      </section>
      <section className="flex items-center px-6 py-12 sm:px-10 lg:px-16">
        <div className="w-full max-w-md">
          <Suspense fallback={<Panel title="Sign in to read" text={WHY} next="/read" />}>
            <Form searchParams={props.searchParams} />
          </Suspense>
        </div>
      </section>
    </main>
  );
}

const WHY = "The book is free. Signing in lets it remember your place in every chapter and the ones you have read.";

function Panel({ title, text, next, button, error }: { title: string; text: string; next: string; button?: string; error?: boolean }) {
  return (
    <>
      <h1 className="display text-4xl leading-[1.05] sm:text-5xl">{title}</h1>
      <p className="mt-4 text-lg leading-relaxed text-muted">{text}</p>
      {error && (
        <p role="alert" className="mt-6 rounded-2xl bg-accent-soft px-4 py-3 text-sm">
          GitHub sign-in did not finish. Please try again.
        </p>
      )}
      <SignInButton next={next} label={button} className="mt-8 w-full gap-3 rounded-full bg-ink px-6 py-4 text-lg text-paper" />
      <p className="mt-5 text-sm leading-relaxed text-muted">
        Only your GitHub name, email and avatar are read, never your repositories.{" "}
        <Link href="/privacy" className="underline underline-offset-2 hover:text-ink">Privacy</Link>
      </p>
      <Link href="/" className="mt-8 inline-block text-sm font-medium underline-offset-4 hover:underline">Back to the front page</Link>
    </>
  );
}

async function Form({ searchParams }: { searchParams: PageProps<"/sign-in">["searchParams"] }) {
  const sp = await searchParams;
  const one = (v: string | string[] | undefined) => (Array.isArray(v) ? v[0] : v);
  const raw = one(sp.next) ?? "/read";
  const next = raw.startsWith("/") && !raw.startsWith("//") && !raw.startsWith("/\\") ? raw : "/read";
  const error = !!one(sp.error);
  if (one(sp.out) && !error)
    return <Panel title="You are signed out" text="Your place and the chapters you have read are saved for when you come back." next="/read" button="Sign in again" />;
  const chapter = (await getToc()).find((c) => c.written && next === `/read/${c.slug}`);
  return (
    <Panel
      title={chapter ? `Sign in to read “${splitTitle(chapter.title)[0]}”` : "Sign in to read"}
      text={chapter ? `${chapterLabel(chapter)} opens as soon as you are in. ${WHY}` : WHY}
      next={next}
      error={error}
    />
  );
}
