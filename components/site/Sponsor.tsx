import Image from "next/image";

import logo from "@/assets/instabox.png";
import { SPONSOR } from "@/lib/engine";

/** "Compute sponsored by instabox". The link is instabox's own link for this project, so it is marked as sponsored. */
export function Sponsor({ small = false }: { small?: boolean }) {
  const size = small ? 28 : 44;
  return (
    <a
      href={SPONSOR.url}
      target="_blank"
      rel="sponsored noopener"
      className={`group inline-flex flex-wrap items-center gap-x-4 gap-y-2 ${small ? "text-[15px]" : ""}`}
    >
      <span className="text-muted">Compute sponsored by</span>
      <span className="flex items-center gap-3 transition-opacity group-hover:opacity-75">
        <Image src={logo} alt="" width={size} height={size} className={small ? "rounded-md" : "rounded-[10px]"} />
        <span className={small ? "font-semibold" : "text-[26px] font-semibold tracking-[-0.04em]"}>{SPONSOR.name}</span>
      </span>
    </a>
  );
}
