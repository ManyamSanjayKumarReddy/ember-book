import { Suspense } from "react";

import { Account } from "@/components/Account";
import { GitHubStars } from "@/components/landing/GitHubStars";
import { LandingHeader } from "@/components/landing/LandingHeader";
import { VisitorCount } from "@/components/landing/VisitorCount";
import { SignInButton } from "@/components/SignInButton";
import { getReader } from "@/lib/access";

const pill = "rounded-full px-4 py-2 text-sm";

/** The header of the public pages (landing, privacy): logo, sections, visitor count, stars, and the reader's button. */
export function SiteHeader({ hero = false }: { hero?: boolean }) {
  return (
    <LandingHeader
      hero={hero}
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

/** Signed in: their account menu (progress, the way back in, sign out). */
async function HeaderAction() {
  const reader = await getReader();
  return reader ? <Account reader={reader} /> : <HeaderSignIn />;
}
