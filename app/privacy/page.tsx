import Link from "next/link";

import { Arrow } from "@/components/landing/Arrow";
import { Footer } from "@/components/landing/Footer";
import { SiteHeader } from "@/components/landing/SiteHeader";

export const metadata = { title: "Privacy" };

export default function Privacy() {
  return (
    <>
      <SiteHeader />
      <main className="hero-glow relative mx-auto max-w-2xl px-6 pb-24 pt-32 sm:pt-40">
        <Link href="/" className="group inline-flex items-center gap-1.5 text-sm text-muted transition-colors hover:text-ink">
          <Arrow className="h-3.5 w-3.5 rotate-180 transition-transform duration-300 group-hover:-translate-x-0.5" />
          Back to Ember
        </Link>
        <p className="mt-8 text-sm font-medium uppercase tracking-widest text-accent">Privacy</p>
        <h1 className="mt-3 text-4xl leading-[1.1] tracking-tight sm:text-5xl">What this site keeps about you</h1>
        <div className="prose mt-8 max-w-none prose-a:text-accent dark:prose-invert">
          <p>The book is free. You sign in with GitHub so the site can remember where you are. This is everything it keeps:</p>
          <ul>
            <li>
              <strong>From GitHub, when you sign in:</strong> your GitHub user id, name, email address and avatar, as GitHub
              sends them. Nothing is posted to GitHub and no repository access is asked for.
            </li>
            <li>
              <strong>While you read:</strong> for each chapter you open, the section you were last at, how far down you were, and
              whether you ticked it as read.
            </li>
            <li>
              <strong>Your session:</strong> a sign-in cookie, valid for a month.
            </li>
            <li>
              <strong>The visitor count:</strong> a random id in a cookie, so each browser is counted once. It is not linked to
              your account and nothing else is recorded with it.
            </li>
          </ul>
          <p>
            Data is stored in a Postgres database (Neon) and the site runs on Vercel. There are no ads, no analytics scripts and
            no tracking by third parties. Nothing is sold or shared.
          </p>
          <p>
            To have your account and reading history deleted, contact the author on{" "}
            <a href="https://github.com/ManyamSanjayKumarReddy">GitHub</a> or{" "}
            <a href="https://www.linkedin.com/in/manyamsanjaykumarreddy/">LinkedIn</a>.
          </p>
        </div>
      </main>
      <Footer />
    </>
  );
}
