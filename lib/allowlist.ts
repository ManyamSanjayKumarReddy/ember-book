/** GitHub numeric user ids allowed to read the book, from ALLOWED_GITHUB_IDS ("94047241,123"). Empty list = nobody. */
export function allowedGithubIds(): Set<string> {
  return new Set(
    (process.env.ALLOWED_GITHUB_IDS ?? "")
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean),
  );
}

export function isAllowed(githubId: string | null | undefined): boolean {
  return !!githubId && allowedGithubIds().has(githubId);
}
