// Access tests against a running server (default http://localhost:3000) and the local database.
//   npm run test:access            (needs .env.local loaded and `next start` running)
//   TEST_BASE_URL=https://… TEST_PUBLIC_ONLY=1 npm run test:access
//                                  (a deployed site: only the checks that need no database or auth secret)
// Checks that book text is shown only to a valid session whose GitHub id is on the allowlist, and that reading
// progress is saved and validated. Creates two throwaway users (test-stranger, test-owner) and removes them after.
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
  fetch(BASE + path, { method: "POST", redirect: "manual", headers: cookie ? { cookie } : {}, body: JSON.stringify(body) });
const sign = (v) =>
  encodeURIComponent(`${v}.${createHmac("sha256", process.env.BETTER_AUTH_SECRET).update(v).digest("base64")}`);

// A user, their GitHub account row (as a real sign-in creates it) and a live session. `claimedId` is written to the
// old user."githubId" column, which the gate must ignore.
async function makeSession(tag, githubId, claimedId = null) {
  const uid = `test-${tag}`;
  const token = randomBytes(24).toString("hex");
  await db.query(`DELETE FROM "user" WHERE id = $1`, [uid]);
  await db.query(
    `INSERT INTO "user"(id, name, email, "emailVerified", "createdAt", "updatedAt") VALUES ($1, $2, $3, true, now(), now())`,
    [uid, `Test ${tag}`, `${tag}@test.invalid`],
  );
  if (claimedId) await db.query(`UPDATE "user" SET "githubId" = $2 WHERE id = $1`, [uid, claimedId]);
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

try {
  check("auth endpoint up", (await get("/api/auth/ok")).status === 200);

  // 1. No cookie: the proxy stops the request before any page code runs.
  for (const p of ["/", `/read/${CH}`]) {
    const r = await get(p);
    check(`no cookie: ${p} redirects to sign-in`, r.status === 307 && r.headers.get("location")?.includes("/sign-in"));
  }
  check("no cookie: search is 401", (await get("/api/search")).status === 401);
  check("no cookie: progress is 401", (await post("/api/progress", null, {})).status === 401);

  // 2. Forged cookie, unknown stranger, and the owner.
  const forged = "better-auth.session_token=forged.c2lnbmF0dXJl";
  const cases = [["forged cookie", forged]];
  const allowed = process.env.ALLOWED_GITHUB_IDS?.split(",")[0].trim();
  if (!PUBLIC_ONLY) {
    cases.push(["signed-in stranger", await makeSession("stranger", "1")]);
    cases.push(["stranger claiming the owner's id", await makeSession("claimer", "2", allowed)]);
  }
  for (const [who, cookie] of cases) {
    const body = await (await get(`/read/${CH}`, cookie)).text();
    check(`${who}: no chapter text`, !body.includes(PROBE));
    check(`${who}: told to sign in`, body.includes("NEXT_REDIRECT;replace;/sign-in"));
    check(`${who}: search is 401`, (await get("/api/search", cookie)).status === 401);
    check(`${who}: progress is 401`, (await post("/api/progress", cookie, { slug: CH, anchor: "", ratio: 0.1 })).status === 401);
  }
  if (PUBLIC_ONLY) throw "public-only";
  const owner = await makeSession("owner", allowed);
  const body = await (await get(`/read/${CH}`, owner)).text();
  check("owner: sees the chapter", body.includes(PROBE));
  check("owner: search works", (await get("/api/search", owner)).status === 200);

  // Every written chapter renders for the owner, with no KaTeX errors.
  const written = readdirSync("content/chapters").filter((f) => f.endsWith(".md")).map((f) => f.slice(0, -3));
  for (const slug of written) {
    const r = await get(`/read/${slug}`, owner);
    const html = await r.text();
    const ok = r.status === 200 && html.includes('id="chapter-body"') && !html.includes("katex-error");
    check(`owner: chapter ${slug} renders`, ok, ok ? "" : `status ${r.status}`);
  }

  // 3. Reading progress.
  const anchor = [...body.matchAll(/<h2 id="([a-z0-9-]+)"/g)][1]?.[1] ?? "";
  check("owner: progress saved", (await post("/api/progress", owner, { slug: CH, anchor, ratio: 0.4 })).status === 204);
  const row = (await db.query(`SELECT anchor, ratio FROM reading_progress WHERE user_id = 'test-owner'`)).rows[0];
  check("owner: progress row", row?.anchor === anchor && Math.abs(row.ratio - 0.4) < 1e-6, JSON.stringify(row));
  const home = await (await get("/", owner)).text();
  check("owner: home offers Continue reading, no percentage", home.includes("Continue reading") && !/\d(<!-- -->)?% read/.test(home));
  check("owner: unfinished chapter has no tick", !home.includes('aria-label="read"'));
  // Reading to the end marks the chapter finished, and scrolling back up keeps the tick.
  await post("/api/progress", owner, { slug: CH, anchor, ratio: 1 });
  await post("/api/progress", owner, { slug: CH, anchor, ratio: 0.3 });
  const fin = (await db.query(`SELECT finished, ratio FROM reading_progress WHERE user_id = 'test-owner'`)).rows[0];
  check("owner: finished stays after scrolling back", fin?.finished === true && Math.abs(fin.ratio - 0.3) < 1e-6, JSON.stringify(fin));
  const home2 = await (await get("/", owner)).text();
  check("owner: finished chapter shows a tick", home2.includes('aria-label="read"'));
  const again = await (await get(`/read/${CH}`, owner)).text();
  check("owner: chapter page carries the saved anchor", again.includes(anchor));
  for (const [name, b, want] of [
    ["unknown chapter", { slug: "no-such-chapter", anchor: "", ratio: 0 }, 404],
    ["path in slug", { slug: "../etc", anchor: "", ratio: 0 }, 404],
    ["markup in anchor", { slug: CH, anchor: "<script>", ratio: 0 }, 400],
    ["ratio not a number", { slug: CH, anchor: "", ratio: "1" }, 400],
  ]) {
    const s = (await post("/api/progress", owner, b)).status;
    check(`progress rejects ${name}`, s === want, `got ${s}`);
  }
} catch (e) {
  if (e !== "public-only") throw e;
} finally {
  await db?.query(`DELETE FROM "user" WHERE id IN ('test-stranger', 'test-claimer', 'test-owner')`); // sessions + progress cascade
  await db?.end();
}
console.log(failed ? `\n${failed} FAILED` : "\nall passed");
process.exit(failed ? 1 : 0);
