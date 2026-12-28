/* eslint-disable @next/next/no-img-element -- drawn into a picture on the server, not a page */
import { readFile } from "node:fs/promises";
import { join } from "node:path";

import { cacheLife } from "next/cache";
import { ImageResponse } from "next/og";

export const size = { width: 1200, height: 630 };

async function artwork() {
  "use cache";
  cacheLife("max");
  return Promise.all([
    readFile(join(process.cwd(), "assets/og-hills.jpg"), "base64"),
    readFile(join(process.cwd(), "app/icon.svg"), "base64"),
  ]);
}

/** A link preview: the logo, a title and a line under it over the video's volcanic hills. */
export async function preview(title: string, line: string) {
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
            <div style={{ fontSize: 80, lineHeight: 1.02, letterSpacing: -4, textWrap: "balance" }}>{title}</div>
            <div style={{ fontSize: 32, color: "#ffd9b0" }}>{line}</div>
          </div>
        </div>
      </div>
    ),
    size,
  );
}
