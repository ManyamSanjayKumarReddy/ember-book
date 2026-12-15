import "server-only";

import { db } from "@/lib/db";

export type Progress = { slug: string; anchor: string; ratio: number; finished: boolean; updatedAt: Date };

const SLUG = /^[a-z0-9-]{1,100}$/;
const ANCHOR = /^[a-z0-9-]{0,120}$/;

export async function saveProgress(userId: string, slug: string, anchor: string, ratio: number): Promise<boolean> {
  if (!SLUG.test(slug) || !ANCHOR.test(anchor) || !Number.isFinite(ratio)) return false;
  await db.query(
    `INSERT INTO reading_progress (user_id, slug, anchor, ratio, updated_at) VALUES ($1, $2, $3, $4, now())
     ON CONFLICT (user_id, slug) DO UPDATE SET anchor = $3, ratio = $4, updated_at = now()`,
    [userId, slug, anchor, Math.min(1, Math.max(0, ratio))],
  );
  return true;
}

/** The tick in the contents: set and cleared only by the reader ("Mark as read"), never by scrolling. */
export async function setFinished(userId: string, slug: string, finished: boolean): Promise<boolean> {
  if (!SLUG.test(slug)) return false;
  await db.query(
    `INSERT INTO reading_progress (user_id, slug, finished, updated_at) VALUES ($1, $2, $3, now())
     ON CONFLICT (user_id, slug) DO UPDATE SET finished = $3, updated_at = now()`,
    [userId, slug, finished],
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
