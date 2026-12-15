import { getReader } from "@/lib/access";
import { getToc } from "@/lib/book";
import { setFinished } from "@/lib/progress";

/** The reader marks a chapter as read, or not. Body: { slug, finished }. */
export async function POST(request: Request) {
  const reader = await getReader();
  if (!reader) return Response.json({ error: "Sign in first." }, { status: 401 });
  let body: { slug?: unknown; finished?: unknown };
  try {
    body = JSON.parse(await request.text());
  } catch {
    return Response.json({ error: "Bad JSON." }, { status: 400 });
  }
  const { slug, finished } = body;
  if (typeof slug !== "string" || typeof finished !== "boolean") {
    return Response.json({ error: "Expected { slug, finished }." }, { status: 400 });
  }
  if (!(await getToc()).some((c) => c.slug === slug && c.written)) {
    return Response.json({ error: "No such chapter." }, { status: 404 });
  }
  if (!(await setFinished(reader.userId, slug, finished))) return Response.json({ error: "Bad values." }, { status: 400 });
  return new Response(null, { status: 204 });
}
