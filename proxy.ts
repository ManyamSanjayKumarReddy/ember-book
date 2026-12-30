import { getSessionCookie } from "better-auth/cookies";
import { NextRequest, NextResponse } from "next/server";

/**
 * Two jobs, before any page code runs:
 *  1. The old vercel.app address (OLD_HOST) is sent to the book's own domain (CANONICAL_HOST), path and query kept.
 *  2. An optimistic first check: a request for book content with no session cookie at all goes to /sign-in. It does
 *     not read the database and does not trust the cookie (a cookie can be forged). The real check (a valid session
 *     from a GitHub sign-in) is lib/access.ts, in every page and route.
 * The front page, /benchmarks, the book's contents (/read), the guides (/docs, and what Mintlify's pages load), sign-in, auth endpoints and the visitor count are public and never reach the second check.
 */
const PUBLIC = new Set(["/", "/benchmarks", "/sign-in", "/privacy", "/read", "/api/visit", "/api/request"]);
const PUBLIC_UNDER = /^\/(docs|book|_mintlify|mintlify-assets)(\/|$)/;

export function proxy(request: NextRequest) {
  const canonical = process.env.CANONICAL_HOST;
  const host = request.headers.get("host");
  if (canonical && host && host === process.env.OLD_HOST && host !== canonical) {
    const url = request.nextUrl.clone();
    url.host = canonical;
    url.protocol = "https";
    url.port = "";
    return NextResponse.redirect(url, 308);
  }
  const path = request.nextUrl.pathname;
  if (PUBLIC.has(path) || PUBLIC_UNDER.test(path)) return NextResponse.next();
  if (getSessionCookie(request)) return NextResponse.next();
  if (path.startsWith("/api/")) {
    return NextResponse.json({ error: "Sign in to read the book." }, { status: 401 });
  }
  const url = new URL("/sign-in", request.url);
  url.searchParams.set("next", path);
  return NextResponse.redirect(url);
}

export const config = {
  // Everything except the auth endpoints, Next.js internals and public files. (Sign-in is matched so the old host
  // redirect applies to it; it has no cookie check of its own below.)
  matcher: ["/((?!api/auth|_next/static|_next/image|favicon\\.ico|opengraph-image|.*\\.(?:png|svg|ico|txt|xml|webmanifest|mp4|sh)$).*)"],
};
