import "server-only";

import { cacheLife } from "next/cache";

export const ENGINE_REPO = "ManyamSanjayKumarReddy/ember";
export const ENGINE_URL = `https://github.com/${ENGINE_REPO}`;

/**
 * The engine repo's star count, from GitHub's public API, refreshed at most once an hour (the landing page stays a
 * static page; the count is rebuilt in the background). null if GitHub doesn't answer or the repo is private.
 */
export async function getStars(): Promise<number | null> {
  "use cache";
  cacheLife("hours");
  try {
    const r = await fetch(`https://api.github.com/repos/${ENGINE_REPO}`, {
      headers: { Accept: "application/vnd.github+json", "User-Agent": "ember-book" },
      signal: AbortSignal.timeout(4000),
    });
    if (!r.ok) return null;
    const { stargazers_count } = (await r.json()) as { stargazers_count?: number };
    return typeof stargazers_count === "number" ? stargazers_count : null;
  } catch {
    return null;
  }
}
