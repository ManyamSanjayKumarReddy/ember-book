import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { cacheLife } from "next/cache";
import { ImageResponse } from "next/og";

import { BOOK_SUBTITLE, BOOK_TITLE } from "@/content/outline";

export const alt = BOOK_TITLE;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

async function artwork() {
  "use cache";
  cacheLife("max");
  return Promise.all([
    readFile(join(process.cwd(), "assets/og-hills.jpg"), "base64"),
    readFile(join(process.cwd(), "app/icon.svg"), "base64"),
  ]);
}

/** The link preview: the logo, title and subtitle over the video's volcanic hills. */
export default async function OpengraphImage() {
  const [hills, mark] = await artwork();
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", position: "relative", color: "#fff", background: "#0f0e0d" }}>
        <img src={`data:image/jpeg;base64,${hills}`} alt="" width={1200} height={630} style={{ position: "absolute", inset: 0 }} />
        <div style={{ position: "absolute", inset: 0, display: "flex", background: "linear-gradient(90deg, rgba(15,8,5,0.88), rgba(15,8,5,0.45))" }} />
        <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", justifyContent: "space-between", padding: 72 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 22, fontSize: 64, letterSpacing: -3 }}>
                <img src={`data:image/svg+xml;base64,${mark}`} alt="" width={84} height={94} />
            Ember
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 22 }}>
            <div style={{ fontSize: 80, lineHeight: 1.02, letterSpacing: -4 }}>{BOOK_TITLE}</div>
            <div style={{ fontSize: 32, color: "#ffd9b0" }}>{BOOK_SUBTITLE}</div>
          </div>
        </div>
      </div>
    ),
    size,
  );
}
