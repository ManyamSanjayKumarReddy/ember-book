import Link from "next/link";

import { Search } from "./Search";
import { ThemeToggle } from "./ThemeToggle";
import { SignOutButton } from "./UserMenu";

export function TopBar({ children }: { children?: React.ReactNode }) {
  return (
    <header className="sticky top-0 z-40 border-b border-line bg-paper/90 backdrop-blur">
      <div className="flex h-14 items-center gap-3 px-4">
        {children}
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <span className="inline-block h-2.5 w-2.5 rounded-full bg-accent" aria-hidden />
          Ember <span className="hidden font-normal text-muted sm:inline">· the book</span>
        </Link>
        <div className="ml-auto flex items-center gap-2">
          <Search />
          <ThemeToggle />
          <SignOutButton />
        </div>
      </div>
    </header>
  );
}
