import { AccountMenu } from "@/components/AccountMenu";
import type { Reader } from "@/lib/access";
import { getToc, splitTitle } from "@/lib/book";
import { getAllProgress } from "@/lib/progress";
import { resumeAt } from "@/lib/resume";

/** The account menu with this reader's progress. `rows`: their progress, when the page has already asked for it. */
export async function Account({ reader, rows }: { reader: Reader; rows?: ReturnType<typeof getAllProgress> }) {
  const [toc, progress] = await Promise.all([getToc(), rows ?? getAllProgress(reader.userId)]);
  const written = toc.filter((c) => c.written);
  const done = new Set(progress.filter((p) => p.finished).map((p) => p.slug));
  const place = resumeAt(written, progress);
  return (
    <AccountMenu
      name={reader.name}
      image={reader.image}
      read={written.filter((c) => done.has(c.slug)).length}
      total={written.length}
      resume={place && { href: `/read/${place.chapter.slug}`, label: place.upNext ? "Up next" : "Continue reading", title: splitTitle(place.chapter.title)[0] }}
    />
  );
}
