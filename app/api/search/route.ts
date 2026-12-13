import { getReader } from "@/lib/access";
import { getSearchDocs } from "@/lib/book";

/** The search index: the text of every section. Signed-in readers only. */
export async function GET() {
  if (!(await getReader())) return Response.json({ error: "Sign in to search the book." }, { status: 401 });
  return Response.json(await getSearchDocs(), { headers: { "Cache-Control": "private, no-store" } });
}
