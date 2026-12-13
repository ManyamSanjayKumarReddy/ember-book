import "server-only";

import { headers } from "next/headers";
import { redirect } from "next/navigation";

export type Reader = { name: string };

/**
 * The gate in front of every page and API route that shows book content. It runs on every request (it reads the
 * request's headers), so no chapter is ever part of a prerendered page that could be served without this check.
 *
 * Milestone 1: no sign-in yet, so content is shown only on a local machine (the dev server, or `next start` with
 * BOOK_LOCAL_PREVIEW=1), never on Vercel. Milestone 2 replaces this with the real check: a Better Auth session whose
 * GitHub account is on the allowlist.
 */
export async function getReader(): Promise<Reader | null> {
  await headers(); // a request-time API: keeps every caller dynamic
  const local = !process.env.VERCEL && (process.env.NODE_ENV !== "production" || process.env.BOOK_LOCAL_PREVIEW === "1");
  return local ? { name: "local preview" } : null;
}

/** For pages: the reader, or a redirect to the sign-in page. */
export async function requireReader(): Promise<Reader> {
  const reader = await getReader();
  if (!reader) redirect("/sign-in");
  return reader;
}
