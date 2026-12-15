import "server-only";

import { db } from "@/lib/db";

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;

/** Counts this browser once (by its random id) and returns how many browsers have visited. */
export async function countVisit(id: string): Promise<number> {
  if (UUID.test(id)) await db.query(`INSERT INTO site_visitor (id) VALUES ($1) ON CONFLICT DO NOTHING`, [id]);
  const { rows } = await db.query<{ n: string }>(`SELECT count(*) AS n FROM site_visitor`);
  return Number(rows[0].n);
}
