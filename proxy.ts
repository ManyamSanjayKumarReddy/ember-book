import { getSessionCookie } from "better-auth/cookies";
import { NextRequest, NextResponse } from "next/server";

/**
 * An optimistic first check: a request with no session cookie at all is sent to /sign-in before any page code runs,
 * so a stranger never even gets the page shell. It does not read the database and does not trust the cookie: a
 * cookie can be forged. The real check (a valid session on the allowlist) is lib/access.ts, in every page and route.
 */
export function proxy(request: NextRequest) {
  if (getSessionCookie(request)) return NextResponse.next();
  if (request.nextUrl.pathname.startsWith("/api/")) {
    return NextResponse.json({ error: "Sign in to read the book." }, { status: 401 });
  }
  const url = new URL("/sign-in", request.url);
  if (request.nextUrl.pathname !== "/") url.searchParams.set("next", request.nextUrl.pathname);
  return NextResponse.redirect(url);
}

export const config = {
  // Everything except the sign-in page, the auth endpoints, Next.js internals and public files.
  matcher: ["/((?!sign-in|api/auth|_next/static|_next/image|favicon\\.ico|.*\\.(?:png|svg|ico|txt|webmanifest)$).*)"],
};
