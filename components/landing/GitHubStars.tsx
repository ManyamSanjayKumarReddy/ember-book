import { ENGINE_URL, getStars } from "@/lib/github";

const Mark = () => (
  <svg viewBox="0 0 16 16" className="h-4 w-4" fill="currentColor" aria-hidden>
    <path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0016 8c0-4.42-3.58-8-8-8z" />
  </svg>
);

/** "★ 138" next to the GitHub mark, linking to the engine repo. Without a count (private repo, GitHub down): no badge. */
export async function GitHubStars({ large = false }: { large?: boolean }) {
  const stars = await getStars();
  if (stars === null) return null;
  return (
    <a
      href={ENGINE_URL}
      target="_blank"
      rel="noreferrer"
      title="Star the engine on GitHub"
      className={`group inline-flex items-center gap-2 rounded-xl border border-line bg-paper/80 font-medium text-ink shadow-xs transition-all duration-200 hover:-translate-y-0.5 hover:border-ink/30 hover:shadow-md active:scale-95 ${
        large ? "px-4 py-2.5 text-sm" : "px-2.5 py-1.5 text-xs"
      }`}
    >
      <Mark />
      {large && <span>Star on GitHub</span>}
      <span className="inline-flex items-center gap-1 text-muted group-hover:text-ink">
        <svg viewBox="0 0 16 16" className="h-3.5 w-3.5 text-amber-500 transition-transform duration-300 ease-[cubic-bezier(0.34,1.56,0.64,1)] group-hover:rotate-[72deg] group-hover:scale-125" fill="currentColor" aria-hidden>
          <path d="M8 .25l2.35 4.76 5.25.77-3.8 3.7.9 5.23L8 12.24 3.3 14.71l.9-5.23-3.8-3.7 5.25-.77z" />
        </svg>
        <span className="tabular-nums">{stars.toLocaleString("en-US")}</span>
      </span>
    </a>
  );
}

export { Mark as GitHubMark };
