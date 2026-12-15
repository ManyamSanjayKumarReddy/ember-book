import "server-only";

import { cacheLife } from "next/cache";

import { db } from "@/lib/db";

export type SiteStats = { readers: number; visitors: number; opened: number; finished: number; at: string };

/**
 * Totals for the live panel. Only counts: nothing about any one person. Throwaway test users are left out. Cached
 * for an hour and rebuilt in the background, so the landing page stays static. null if the database doesn't answer.
 */
export async function getSiteStats(): Promise<SiteStats | null> {
  "use cache";
  cacheLife("hours");
  try {
    return await query();
  } catch {
    return null;
  }
}

async function query(): Promise<SiteStats> {
  const { rows } = await db.query<Record<keyof SiteStats, string>>(`
    SELECT
      (SELECT count(*) FROM "user" WHERE id NOT LIKE 'test-%') AS readers,
      (SELECT count(*) FROM site_visitor) AS visitors,
      (SELECT count(*) FROM reading_progress WHERE user_id NOT LIKE 'test-%') AS opened,
      (SELECT count(*) FROM reading_progress WHERE finished AND user_id NOT LIKE 'test-%') AS finished`);
  const r = rows[0];
  return { readers: +r.readers, visitors: +r.visitors, opened: +r.opened, finished: +r.finished, at: new Date().toISOString() };
}
