import "server-only";

import { db } from "@/lib/db";

export type Progress = { slug: string; anchor: string; ratio: number; finished: boolean; updatedAt: Date };

/** How far down a chapter counts as having read it (the contents then shows a tick, for good). */
export const FINISHED_AT = 0.95;

const SLUG = /^[a-z0-9-]{1,100}$/;
const ANCHOR = /^[a-z0-9-]{0,120}$/;

export async function saveProgress(userId: string, slug: string, anchor: string, ratio: number): Promise<boolean> {
  if (!SLUG.test(slug) || !ANCHOR.test(anchor) || !Number.isFinite(ratio)) return false;
  await db.query(
    `INSERT INTO reading_progress (user_id, slug, anchor, ratio, finished, updated_at) VALUES ($1, $2, $3, $4, $4::real >= $5::real, now())
     ON CONFLICT (user_id, slug) DO UPDATE
       SET anchor = $3, ratio = $4, finished = reading_progress.finished OR $4::real >= $5::real, updated_at = now()`,
    [userId, slug, anchor, Math.min(1, Math.max(0, ratio)), FINISHED_AT],
  );
  return true;
}

export async function getProgress(userId: string, slug: string): Promise<Progress | null> {
  const r = await db.query(
    `SELECT slug, anchor, ratio, finished, updated_at FROM reading_progress WHERE user_id = $1 AND slug = $2`,
    [userId, slug],
  );
  return r.rows[0] ? row(r.rows[0]) : null;
}

/** Every chapter this reader has opened, newest first. */
export async function getAllProgress(userId: string): Promise<Progress[]> {
  const r = await db.query(
    `SELECT slug, anchor, ratio, finished, updated_at FROM reading_progress WHERE user_id = $1 ORDER BY updated_at DESC`,
    [userId],
  );
  return r.rows.map(row);
}

function row(r: { slug: string; anchor: string; ratio: number; finished: boolean; updated_at: Date }): Progress {
  return { slug: r.slug, anchor: r.anchor, ratio: r.ratio, finished: r.finished, updatedAt: r.updated_at };
}
