// Access tests against a running server (default http://localhost:3000) and the local database.
//   npm run test:access            (needs .env.local loaded and `next start` running)
//   TEST_BASE_URL=https://… TEST_PUBLIC_ONLY=1 npm run test:access
//                                  (a deployed site: only the checks that need no database or auth secret)
// Checks that the landing page is public and carries no chapter text, that book text is shown only to a valid session
// from a GitHub sign-in (any GitHub account), that reading progress is saved and validated, that ticks come only from
// "Mark as read", and that the visitor count counts a browser once. Creates throwaway users and visitor rows (test-*)
// and removes them after.
import { createHmac, randomBytes } from "node:crypto";
import { readFileSync, readdirSync } from "node:fs";
import pg from "pg";

const BASE = process.env.TEST_BASE_URL ?? "http://localhost:3000";
const CH = "what-an-inference-engine-does";
// A sentence from the chapter: if it appears in a response, the text leaked.
const PROBE = readFileSync(`content/chapters/${CH}.md`, "utf8").match(/^A language model is a function\.[^\n]{0,20}/m)[0];
const PUBLIC_ONLY = process.env.TEST_PUBLIC_ONLY === "1";
const db = PUBLIC_ONLY ? null : new pg.Client({ connectionString: process.env.DATABASE_URL });
await db?.connect();

let failed = 0;
const check = (name, ok, extra = "") => {
  console.log(`${ok ? "PASS" : "FAIL"}  ${name}${extra ? `  (${extra})` : ""}`);
  if (!ok) failed++;
};
const get = (path, cookie) => fetch(BASE + path, { redirect: "manual", headers: cookie ? { cookie } : {} });
const post = (path, cookie, body) =>
  fetch(BASE + path, {
    method: "POST",
    redirect: "manual",
    headers: cookie ? { cookie } : {},
    body: body === null ? undefined : JSON.stringify(body),
  });
const sign = (v) =>
  encodeURIComponent(`${v}.${createHmac("sha256", process.env.BETTER_AUTH_SECRET).update(v).digest("base64")}`);

// A user, (optionally) their GitHub account row as a real sign-in creates it, and a live session.
async function makeSession(tag, githubId) {
  const uid = `test-${tag}`;
  const token = randomBytes(24).toString("hex");
  await db.query(`DELETE FROM "user" WHERE id = $1`, [uid]);
  await db.query(
    `INSERT INTO "user"(id, name, email, "emailVerified", "createdAt", "updatedAt") VALUES ($1, $2, $3, true, now(), now())`,
    [uid, `Test ${tag}`, `${tag}@test.invalid`],
  );
  if (githubId)
    await db.query(
      `INSERT INTO account(id, "accountId", "providerId", "userId", "createdAt", "updatedAt")
       VALUES ($1, $2, 'github', $3, now(), now())`,
      [`a-${tag}`, githubId, uid],
    );
  await db.query(
    `INSERT INTO session(id, token, "userId", "expiresAt", "createdAt", "updatedAt")
     VALUES ($1, $2, $3, now() + interval '1 hour', now(), now())`,
    [`s-${tag}`, token, uid],
  );
  return `better-auth.session_token=${sign(token)}`;
}

const visitorIds = [];
const tickedHere = (html) => new RegExp(`/read/${CH}"[^>]*>(?:(?!</a>).)*aria-label="read"`, "s").test(html);

try {
  check("auth endpoint up", (await get("/api/auth/ok")).status === 200);

  // 1. Signed out: the landing page is public and has no chapter text; chapters, search and progress are not.
  for (const [path, text] of [["/", "Run coding agents on your own GPU"], ["/benchmarks", "Results against vLLM"], ["/privacy", "Privacy"], ["/read", "Speculative decoding"]]) {
    const res = await get(path);
    const html = await res.text();
    check(`no cookie: ${path} is public, without chapter text`, res.status === 200 && html.includes(text) && !html.includes(PROBE), String(res.status));
    check(`no cookie: ${path} names the sponsor with its link`, html.includes("https://go.instabox.sh/manyam-sanjay-kumar-reddy"));
  }
  const docs = await get("/docs/quickstart");
  check("no cookie: the guides do not ask for a sign-in", !docs.headers.get("location")?.includes("/sign-in"), String(docs.status));
  const old = await get("/book");
  check("no cookie: /book goes to the book's page", old.status === 307 && old.headers.get("location")?.endsWith("/read"), old.headers.get("location"));
  const landing = await get("/");
  const landingHtml = await landing.text();
  check("no cookie: the front page has the book", landing.status === 200 && landingHtml.includes("the book that explains it"));
  check("no cookie: landing has no chapter text", !landingHtml.includes(PROBE));
  check("no cookie: the front page has no sign-in button", !/Start reading, free|Sign in</.test(landingHtml));
  check("no cookie: the front page leads to /read", landingHtml.includes('href="/read"') && !landingHtml.includes("#book"));
  check("no cookie: the chapter list is not on the front page", !landingHtml.includes("/read/onto-the-gpu"));
  const contentsHtml = await (await get("/read")).text();
  check("no cookie: /read offers GitHub sign-in", contentsHtml.includes("Start reading, free"));
  check("no cookie: /read lists the chapters", contentsHtml.includes("/read/onto-the-gpu"));
  check("no cookie: /read has no chapter text", !contentsHtml.includes(PROBE));
  const film = await fetch(BASE + "/film/ember-1080.mp4", { redirect: "manual", headers: { range: "bytes=0-99" } });
  check("no cookie: the film is public and can be seeked", film.status === 206 && film.headers.get("content-type") === "video/mp4", String(film.status));
  await film.arrayBuffer();
  check("no cookie: privacy page is public", (await get("/privacy")).status === 200);
  const r = await get(`/read/${CH}`);
  check(`no cookie: /read/${CH} redirects to sign-in`, r.status === 307 && r.headers.get("location")?.includes(`/sign-in?next=%2Fread%2F${CH}`));
  check("no cookie: sign-in page loads", (await get("/sign-in")).status === 200);
  check("no cookie: search is 401", (await get("/api/search")).status === 401);
  check("no cookie: progress is 401", (await post("/api/progress", null, {})).status === 401);
  check("no cookie: mark-as-read is 401", (await post("/api/progress/finished", null, { slug: CH, finished: true })).status === 401);

  // 2. Visitor count: a new browser gets an id cookie and is counted once.
  if (!PUBLIC_ONLY) {
    const v1 = await post("/api/visit", null, null);
    const n1 = (await v1.json()).visitors;
    const vid = v1.headers.get("set-cookie")?.match(/ember_vid=([^;]+)/)?.[1];
    if (vid) visitorIds.push(vid);
    check("visit: new browser gets an id cookie", !!vid, v1.headers.get("set-cookie") ?? "none");
    const n2 = (await (await post("/api/visit", `ember_vid=${vid}`, null)).json()).visitors;
    check("visit: same browser is not counted twice", typeof n1 === "number" && n2 === n1, `${n1} then ${n2}`);
    const v3 = await post("/api/visit", null, null);
    const vid3 = v3.headers.get("set-cookie")?.match(/ember_vid=([^;]+)/)?.[1];
    if (vid3) visitorIds.push(vid3);
    check("visit: another browser is counted", (await v3.json()).visitors === n1 + 1);
    const n4 = (await (await post("/api/visit", "ember_vid=not-a-uuid", null)).json()).visitors;
    check("visit: a made-up id is not stored", n4 === n1 + 1);
  }

  // 3. Forged cookie, and a session with no GitHub account behind it: refused.
  const cases = [["forged cookie", "better-auth.session_token=forged.c2lnbmF0dXJl"]];
  if (!PUBLIC_ONLY) cases.push(["session without a GitHub account", await makeSession("nogithub", null)]);
  for (const [who, cookie] of cases) {
    const body = await (await get(`/read/${CH}`, cookie)).text();
    check(`${who}: no chapter text`, !body.includes(PROBE));
    check(`${who}: told to sign in`, body.includes("NEXT_REDIRECT;replace;/sign-in"));
    check(`${who}: search is 401`, (await get("/api/search", cookie)).status === 401);
    check(`${who}: progress is 401`, (await post("/api/progress", cookie, { slug: CH, anchor: "", ratio: 0.1 })).status === 401);
  }
  if (PUBLIC_ONLY) throw "public-only";

  // 4. Any GitHub account can read.
  const reader = await makeSession("reader", "987654321");
  const body = await (await get(`/read/${CH}`, reader)).text();
  check("any GitHub reader: sees the chapter", body.includes(PROBE));
  check("any GitHub reader: search works", (await get("/api/search", reader)).status === 200);
  const written = readdirSync("content/chapters").filter((f) => f.endsWith(".md")).map((f) => f.slice(0, -3));
  for (const slug of written) {
    const res = await get(`/read/${slug}`, reader);
    const html = await res.text();
    const ok = res.status === 200 && html.includes('id="chapter-body"') && !html.includes("katex-error");
    check(`reader: chapter ${slug} renders`, ok, ok ? "" : `status ${res.status}`);
  }

  // 5. Reading progress, and ticks only from "Mark as read".
  const anchor = [...body.matchAll(/<h2 id="([a-z0-9-]+)"/g)][1]?.[1] ?? "";
  check("reader: progress saved", (await post("/api/progress", reader, { slug: CH, anchor, ratio: 0.4 })).status === 204);
  const row = (await db.query(`SELECT anchor, ratio FROM reading_progress WHERE user_id = 'test-reader'`)).rows[0];
  check("reader: progress row", row?.anchor === anchor && Math.abs(row.ratio - 0.4) < 1e-6, JSON.stringify(row));
  const home = await (await get("/read", reader)).text();
  check("reader: the book's page offers Continue reading at the chapter, no sign-in button", home.includes("Continue reading") && home.replaceAll("<!-- -->", "").includes("40% read") && home.includes(`href="/read/${CH}"`) && !home.includes("Start reading, free"));
  check("reader: chapter page has the Mark as read button", body.includes("Mark as read"));
  await post("/api/progress", reader, { slug: CH, anchor, ratio: 1 });
  const scrolled = (await db.query(`SELECT finished FROM reading_progress WHERE user_id = 'test-reader'`)).rows[0];
  check("reader: scrolling to the end does not tick", scrolled?.finished === false);
  check("reader: no tick on the book's page after scrolling to the end", !tickedHere(await (await get("/read", reader)).text()));
  check("reader: Mark as read", (await post("/api/progress/finished", reader, { slug: CH, finished: true })).status === 204);
  check("reader: ticked chapter shows a tick on the book's page", tickedHere(await (await get("/read", reader)).text()));
  await post("/api/progress", reader, { slug: CH, anchor, ratio: 0.2 });
  const kept = (await db.query(`SELECT finished, ratio FROM reading_progress WHERE user_id = 'test-reader'`)).rows[0];
  check("reader: tick kept while reading on", kept?.finished === true && Math.abs(kept.ratio - 0.2) < 1e-6, JSON.stringify(kept));
  check("reader: untick", (await post("/api/progress/finished", reader, { slug: CH, finished: false })).status === 204);
  check("reader: tick gone after untick", !tickedHere(await (await get("/read", reader)).text()));
  const again = await (await get(`/read/${CH}`, reader)).text();
  check("reader: chapter page carries the saved anchor", again.includes(anchor));
  for (const [name, b, want] of [
    ["unknown chapter", { slug: "no-such-chapter", anchor: "", ratio: 0 }, 404],
    ["path in slug", { slug: "../etc", anchor: "", ratio: 0 }, 404],
    ["markup in anchor", { slug: CH, anchor: "<script>", ratio: 0 }, 400],
    ["ratio not a number", { slug: CH, anchor: "", ratio: "1" }, 400],
  ]) {
    const st = (await post("/api/progress", reader, b)).status;
    check(`progress rejects ${name}`, st === want, `got ${st}`);
  }
  for (const [name, b, want] of [
    ["unknown chapter", { slug: "no-such-chapter", finished: true }, 404],
    ["finished not a boolean", { slug: CH, finished: "yes" }, 400],
  ]) {
    const st = (await post("/api/progress/finished", reader, b)).status;
    check(`mark-as-read rejects ${name}`, st === want, `got ${st}`);
  }
} catch (e) {
  if (e !== "public-only") throw e;
} finally {
  await db?.query(`DELETE FROM "user" WHERE id IN ('test-nogithub', 'test-reader')`); // sessions + progress cascade
  if (visitorIds.length) await db?.query(`DELETE FROM site_visitor WHERE id = ANY($1::uuid[])`, [visitorIds]);
  await db?.end();
}
console.log(failed ? `\n${failed} FAILED` : "\nall passed");
process.exit(failed ? 1 : 0);
