"use client";

import { useRouter } from "next/navigation";

import { authClient } from "@/lib/auth-client";

export function SignOutButton() {
  const router = useRouter();
  return (
    <button
      className="rounded-md px-2 py-1 text-sm text-muted hover:bg-panel hover:text-ink"
      onClick={async () => {
        await authClient.signOut();
        router.replace("/sign-in");
      }}
    >
      Sign out
    </button>
  );
}
