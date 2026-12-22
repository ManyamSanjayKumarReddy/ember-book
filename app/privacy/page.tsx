import { Art } from "@/components/Art";
import { Footer } from "@/components/landing/Footer";
import { SiteHeader } from "@/components/landing/SiteHeader";
import { ART } from "@/lib/art";

export const metadata = { title: "Privacy" };

export default function Privacy() {
  return (
    <>
      <SiteHeader hero />
      <section className="on-dark relative isolate overflow-hidden px-6 pb-14 pt-40 sm:pb-20 sm:pt-56">
        <Art src={ART.night} eager className="-z-10" />
        <div className="banner-shade absolute inset-0 -z-10" aria-hidden />
        <h1 className="display mx-auto max-w-3xl text-5xl leading-[1] sm:text-7xl">What this site keeps about you</h1>
      </section>
      <main className="mx-auto max-w-[51rem] px-6 pb-24 pt-6">
        <div className="prose prose-lg max-w-none [--tw-prose-body:var(--ink)] [--tw-prose-bold:var(--ink)] [--tw-prose-bullets:var(--muted)] prose-a:text-accent dark:prose-invert">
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
