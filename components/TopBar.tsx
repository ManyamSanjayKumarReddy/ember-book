import Link from "next/link";

import { Mark } from "./Mark";
import { Search } from "./Search";
import { ThemeToggle } from "./ThemeToggle";

export function TopBar({ children, account }: { children?: React.ReactNode; account?: React.ReactNode }) {
  return (
    <header className="sticky top-0 z-40 border-b border-line bg-paper">
      <div className="flex h-14 items-center gap-2 px-4 sm:gap-3">
        {children}
        <Link href="/" className="group flex items-center gap-2 text-xl font-semibold tracking-[-0.045em]">
          <Mark className="h-7 transition-transform duration-300 group-hover:-rotate-6" />
          Ember
        </Link>
        <Link href="/read" className="rounded-full px-3 py-2 text-sm font-medium text-muted transition-colors hover:bg-panel hover:text-ink">
          Book
        </Link>
        <div className="ml-auto flex items-center gap-2">
          <Search />
          <ThemeToggle />
          <div className="grid h-9 w-9 place-items-center">{account}</div>
        </div>
      </div>
    </header>
  );
}
