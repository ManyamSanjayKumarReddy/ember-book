/** The one arrow used on the landing page: a thin stroked arrow, right or up-right. */
export function Arrow({ diagonal = false, className = "h-4 w-4" }: { diagonal?: boolean; className?: string }) {
  return (
    <svg viewBox="0 0 16 16" className={className} fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden>
      {diagonal ? <path d="M5 11L11 5M6 5h5v5" /> : <path d="M3 8h10M9 4l4 4-4 4" />}
    </svg>
  );
}
