// Applies our own tables (db/*.sql) after Better Auth's (`npx auth@latest migrate`). Safe to run again.
import { readFileSync, readdirSync } from "node:fs";
import pg from "pg";

const client = new pg.Client({ connectionString: process.env.DATABASE_URL });
await client.connect();
for (const f of readdirSync("db").filter((f) => f.endsWith(".sql")).sort()) {
  await client.query(readFileSync(`db/${f}`, "utf8"));
  console.log(`applied db/${f}`);
}
await client.end();
