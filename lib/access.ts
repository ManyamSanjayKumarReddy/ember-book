import "server-only";

import { headers } from "next/headers";
import { redirect } from "next/navigation";

import { isAllowed } from "@/lib/allowlist";
import { auth } from "@/lib/auth";
import { db } from "@/lib/db";

export type Reader = { userId: string; name: string; githubId: string; image: string | null };

/**
 * The gate in front of every page and API route that shows book content. It runs on every request (it reads the
 * request's headers), so no chapter is ever part of a prerendered page that could be served without this check.
 *
 * A reader is someone with a valid Better Auth session whose GitHub account is on the allowlist right now. The GitHub
 * id comes from the user's `github` account row: Better Auth sets `accountId` from GitHub's own profile, so nothing
 * the user can edit decides it. The proxy (proxy.ts) only looks for a session cookie; this is the real check.
 */
export async function getReader(): Promise<Reader | null> {
  const session = await auth.api.getSession({ headers: await headers() });
  if (!session) return null;
  const { rows } = await db.query<{ accountId: string }>(
    `SELECT "accountId" FROM account WHERE "userId" = $1 AND "providerId" = 'github'`,
    [session.user.id],
  );
  const githubId = rows.map((r) => r.accountId).find(isAllowed);
  if (!githubId) return null;
  return { userId: session.user.id, name: session.user.name, githubId, image: session.user.image ?? null };
}

/** For pages: the reader, or a redirect to the sign-in page. */
export async function requireReader(): Promise<Reader> {
  const reader = await getReader();
  if (!reader) redirect("/sign-in");
  return reader;
}
