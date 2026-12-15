// Times chapter pages for a signed-in owner against a running server (local DB fixture, like test-access).
import { createHmac, randomBytes } from "node:crypto";
import pg from "pg";
const BASE = process.env.TEST_BASE_URL ?? "http://localhost:3000";
const db = new pg.Client({ connectionString: process.env.DATABASE_URL });
await db.connect();
const sign = (v) => encodeURIComponent(`${v}.${createHmac("sha256", process.env.BETTER_AUTH_SECRET).update(v).digest("base64")}`);
const uid = "test-timer", token = randomBytes(24).toString("hex");
const gh = "987654321"; // any GitHub id: the book is open to every GitHub account
await db.query(`DELETE FROM "user" WHERE id = $1`, [uid]);
await db.query(`INSERT INTO "user"(id, name, email, "emailVerified", "createdAt", "updatedAt") VALUES ($1,'T','t@test.invalid',true,now(),now())`, [uid]);
await db.query(`INSERT INTO account(id,"accountId","providerId","userId","createdAt","updatedAt") VALUES ('a-timer',$1,'github',$2,now(),now())`, [gh, uid]);
await db.query(`INSERT INTO session(id,token,"userId","expiresAt","createdAt","updatedAt") VALUES ('s-timer',$1,$2,now()+interval '1 hour',now(),now())`, [token, uid]);
const cookie = `better-auth.session_token=${sign(token)}`;
try {
  for (const slug of (process.argv[2] ?? "glossary,gguf-format,four-bit-kernels").split(",")) {
    const times = [];
    let size = 0;
    for (let i = 0; i < 3; i++) {
      const t = performance.now();
      const r = await fetch(`${BASE}/read/${slug}`, { headers: { cookie } });
      const body = await r.text();
      times.push(Math.round(performance.now() - t));
      size = body.length;
    }
    console.log(`${slug}: ${times.join(" / ")} ms, ${(size / 1024).toFixed(0)} KB HTML`);
  }
} finally {
  await db.query(`DELETE FROM "user" WHERE id = $1`, [uid]);
  await db.end();
}
