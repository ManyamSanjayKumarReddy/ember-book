import { Pool } from "pg";

const g = globalThis as unknown as { bookPool?: Pool };
/** One small pool per server process (kept across dev hot reloads). */
export const db = (g.bookPool ??= new Pool({ connectionString: process.env.DATABASE_URL, max: 5 }));
