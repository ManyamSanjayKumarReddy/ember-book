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
/**
 * The allowlist answer per user, remembered in this server process for 5 minutes: most page loads then need no
 * database query before the text is sent. Five minutes is the same window the session cookie cache already trusts a
 * session for, and a redeploy (which is how the allowlist changes) starts with an empty map.
 */
const GATE_TTL_MS = 5 * 60_000;
const gate = new Map<string, { githubId: string | null; until: number }>();

async function allowedGithubId(userId: string): Promise<string | null> {
  const now = Date.now();
  const hit = gate.get(userId);
  if (hit && hit.until > now) return hit.githubId;
  const { rows } = await db.query<{ accountId: string }>(
    `SELECT "accountId" FROM account WHERE "userId" = $1 AND "providerId" = 'github'`,
    [userId],
  );
  const githubId = rows.map((r) => r.accountId).find(isAllowed) ?? null;
  if (gate.size > 1000) for (const [k, v] of gate) if (v.until <= now) gate.delete(k);
  gate.set(userId, { githubId, until: now + GATE_TTL_MS });
  return githubId;
}

export async function getReader(): Promise<Reader | null> {
  const session = await auth.api.getSession({ headers: await headers() });
  if (!session) return null;
  const githubId = await allowedGithubId(session.user.id);
  if (!githubId || !isAllowed(githubId)) return null;
  return { userId: session.user.id, name: session.user.name, githubId, image: session.user.image ?? null };
}

/** For pages: the reader, or a redirect to the sign-in page. */
export async function requireReader(): Promise<Reader> {
  const reader = await getReader();
  if (!reader) redirect("/sign-in");
  return reader;
}
