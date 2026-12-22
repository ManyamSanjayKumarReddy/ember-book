/**
 * Ember's mark: a coal whose glowing cracks form an E. Size it with a height class; the crack is drawn already cut to
 * the coal's outline, so there is no mask (and no id) to clash when several marks share a page.
 */
export function Mark({ className = "h-6", main = "#E4481A", hot = "#FFD9B0" }: { className?: string; main?: string; hot?: string }) {
  return (
    <svg viewBox="12 7 76 86" className={`w-auto shrink-0 ${className}`} aria-hidden>
      <path d="M50 11L84 30L84 70L50 89L16 70L16 30Z" fill={main} stroke={main} strokeWidth="7" strokeLinejoin="round" />
      <path fill={hot} d="M80.33 23.94L85.71 26.95A3.5 3.5 0 0 1 87.5 30V34.7L46 39L44.5 46L73 47V54H43L41.5 62L87.5 67.15V70A3.5 3.5 0 0 1 85.71 73.05L76.98 77.93L31 71L38 31Z" />
    </svg>
  );
}

/** A section label the way the video shows words: the mark, then the word beside it. */
export function Eyebrow({ children, light = false }: { children: React.ReactNode; light?: boolean }) {
  return (
    <p className="flex items-center gap-2 text-lg font-semibold tracking-[-0.03em]">
      {light ? <Mark className="h-6" main="#fff" hot="#d8420c" /> : <Mark className="h-6" />}
      {children}
    </p>
  );
}
