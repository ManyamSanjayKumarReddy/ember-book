import { Suspense } from "react";

import { Account } from "@/components/Account";
import { GitHubStars } from "@/components/landing/GitHubStars";
import { LandingHeader } from "@/components/landing/LandingHeader";
import { VisitorCount } from "@/components/landing/VisitorCount";
import { SignInButton } from "@/components/SignInButton";
import { getReader } from "@/lib/access";

const pill = "rounded-full px-4 py-2 text-sm";

/** The header of every page but the chapters. Only the book has readers, so only its page (`book`) has the sign-in button or the account. */
export function SiteHeader({ hero = false, dark = false, book = false }: { hero?: boolean; dark?: boolean; book?: boolean }) {
  return (
    <LandingHeader
      hero={hero}
      dark={dark}
      stars={<GitHubStars />}
      visitors={<VisitorCount />}
      action={
        book && (
          <Suspense fallback={<HeaderSignIn />}>
            <HeaderAction />
          </Suspense>
        )
      }
    />
  );
}

function HeaderSignIn() {
  return <SignInButton next="/read" label="Sign in" className={`gap-2 bg-ink text-paper max-sm:px-3 max-sm:[&_svg]:hidden ${pill}`} />;
}

/** Signed in: their account menu (progress, the way back in, sign out). */
async function HeaderAction() {
  const reader = await getReader();
  return reader ? <Account reader={reader} /> : <HeaderSignIn />;
}
