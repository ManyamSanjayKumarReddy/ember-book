import Link from "next/link";
import { Suspense } from "react";

import { Arrow } from "@/components/landing/Arrow";
import { GitHubStars } from "@/components/landing/GitHubStars";
import { LandingHeader } from "@/components/landing/LandingHeader";
import { VisitorCount } from "@/components/landing/VisitorCount";
import { SignInButton } from "@/components/SignInButton";
import { getReader } from "@/lib/access";
import { getToc } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";

const pill = "rounded-xl px-3.5 py-1.5 text-xs";

/** The header of the public pages (landing, privacy): logo, sections, visitor count, stars, and the reader's button. */
export function SiteHeader() {
  return (
    <LandingHeader
      stars={<GitHubStars />}
      visitors={<VisitorCount />}
      action={
        <Suspense fallback={<HeaderSignIn />}>
          <HeaderAction />
        </Suspense>
      }
    />
  );
}

function HeaderSignIn() {
  return <SignInButton next="/" label="Sign in" className={`gap-2 bg-ink text-paper ${pill}`} />;
}

/** Signed in: their avatar and one click back to the last chapter they opened (or the first, if none yet). */
async function HeaderAction() {
  const reader = await getReader();
  if (!reader) return <HeaderSignIn />;
  const written = (await getToc()).filter((c) => c.written);
  const last = (await getAllProgress(reader.userId)).find((p) => written.some((c) => c.slug === p.slug));
  return (
    <Link
      href={`/read/${last?.slug ?? written[0]?.slug ?? ""}`}
      title={reader.name}
      className={`group inline-flex items-center gap-2 bg-ink font-medium text-paper transition-all duration-200 hover:-translate-y-px active:scale-[0.97] ${pill}`}
    >
      {reader.image ? (
        // eslint-disable-next-line @next/next/no-img-element
        <img src={reader.image} alt="" className="-ml-1 h-5 w-5 rounded-full ring-1 ring-paper/30" />
      ) : null}
      {last ? "Continue reading" : "Start reading"}
      <Arrow className="h-3.5 w-3.5 transition-transform duration-300 group-hover:translate-x-0.5" />
    </Link>
  );
}
