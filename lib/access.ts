import "server-only";

import { headers } from "next/headers";
import { redirect } from "next/navigation";

import { isAllowed } from "@/lib/allowlist";
import { auth } from "@/lib/auth";

export type Reader = { userId: string; name: string; login: string | null; image: string | null };

/**
 * The gate in front of every page and API route that shows book content. It runs on every request (it reads the
 * request's headers), so no chapter is ever part of a prerendered page that could be served without this check.
 *
 * A reader is someone with a valid Better Auth session whose GitHub id is on the allowlist right now. The proxy
 * (proxy.ts) only looks for a session cookie; this is the real check.
 */
export async function getReader(): Promise<Reader | null> {
  const session = await auth.api.getSession({ headers: await headers() });
  if (!session) return null;
  const user = session.user as typeof session.user & { githubId?: string | null; githubLogin?: string | null };
  if (!isAllowed(user.githubId)) return null;
  return { userId: user.id, name: user.name, login: user.githubLogin ?? null, image: user.image ?? null };
}

/** For pages: the reader, or a redirect to the sign-in page. */
export async function requireReader(): Promise<Reader> {
  const reader = await getReader();
  if (!reader) redirect("/sign-in");
  return reader;
}
