import { getSessionCookie } from "better-auth/cookies";
import { NextRequest, NextResponse } from "next/server";

/**
 * Two jobs, before any page code runs:
 *  1. The old vercel.app address (OLD_HOST) is sent to the book's own domain (CANONICAL_HOST), path and query kept.
 *  2. An optimistic first check: a request for book content with no session cookie at all goes to /sign-in. It does
 *     not read the database and does not trust the cookie (a cookie can be forged). The real check (a valid session
 *     from a GitHub sign-in) is lib/access.ts, in every page and route.
 * Only chapters (/read/...) and the API reach the second check. Everything else is public, or does not exist: then the visitor sees that at
 * once, and is not asked to sign in for it.
 */
const PUBLIC_API = new Set(["/api/visit", "/api/request"]);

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
  const api = path.startsWith("/api/") && !PUBLIC_API.has(path);
  if (!api && !path.startsWith("/read/")) return NextResponse.next();
  if (getSessionCookie(request)) return NextResponse.next();
  if (api) {
    return NextResponse.json({ error: "Sign in to read the book." }, { status: 401 });
  }
  const url = new URL("/sign-in", request.url);
  url.searchParams.set("next", path);
  return NextResponse.redirect(url);
}

export const config = {
  // Everything except the auth endpoints, Next.js internals and public files. (Sign-in is matched so the old host
  // redirect applies to it; it has no cookie check of its own below.)
  matcher: ["/((?!api/auth|_next/static|_next/image|favicon\\.ico|opengraph-image|.*\\.(?:png|svg|ico|txt|xml|webmanifest|mp4)$).*)"],
};
