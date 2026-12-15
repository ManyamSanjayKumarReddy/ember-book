import { cookies } from "next/headers";

import { countVisit } from "@/lib/visitors";

const COOKIE = "ember_vid";

/**
 * Public. The landing page calls this once after it loads: a browser seen for the first time gets an anonymous random
 * id in a cookie and is counted; the answer is the number of unique visitors so far. Sent by script (POST), so most
 * crawlers, which don't run scripts, are not counted.
 */
export async function POST() {
  const jar = await cookies();
  let id = jar.get(COOKIE)?.value ?? "";
  if (!id) {
    id = crypto.randomUUID();
    jar.set(COOKIE, id, { httpOnly: true, sameSite: "lax", secure: process.env.NODE_ENV === "production", maxAge: 60 * 60 * 24 * 400, path: "/" });
  }
  try {
    return Response.json({ visitors: await countVisit(id) }, { headers: { "Cache-Control": "no-store" } });
  } catch {
    return Response.json({ visitors: null }, { status: 503 });
  }
}
