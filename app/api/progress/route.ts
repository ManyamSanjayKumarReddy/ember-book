import { getReader } from "@/lib/access";
import { getToc } from "@/lib/book";
import { saveProgress } from "@/lib/progress";

/** Saves where the reader is in a chapter. Body: { slug, anchor, ratio }. Sent with fetch keepalive / sendBeacon. */
export async function POST(request: Request) {
  const reader = await getReader();
  if (!reader) return Response.json({ error: "Sign in first." }, { status: 401 });
  let body: { slug?: unknown; anchor?: unknown; ratio?: unknown };
  try {
    body = JSON.parse(await request.text());
  } catch {
    return Response.json({ error: "Bad JSON." }, { status: 400 });
  }
  const { slug, anchor, ratio } = body;
  if (typeof slug !== "string" || typeof anchor !== "string" || typeof ratio !== "number") {
    return Response.json({ error: "Expected { slug, anchor, ratio }." }, { status: 400 });
  }
  if (!(await getToc()).some((c) => c.slug === slug && c.written)) {
    return Response.json({ error: "No such chapter." }, { status: 404 });
  }
  if (!(await saveProgress(reader.userId, slug, anchor, ratio))) {
    return Response.json({ error: "Bad values." }, { status: 400 });
  }
  return new Response(null, { status: 204 });
}
