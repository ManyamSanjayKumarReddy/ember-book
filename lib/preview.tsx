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
    readFile(join(process.cwd(), "assets/og-silk.jpg"), "base64"),
    readFile(join(process.cwd(), "app/icon.svg"), "base64"),
  ]);
}

/** A link preview: the logo, a title and a line under it centred over the front page's ember light. */
export async function preview(title: string, line: string) {
  const [silk, mark] = await artwork();
  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", position: "relative", color: "#f5f2ee", background: "#0c0a09" }}>
        <img src={`data:image/jpeg;base64,${silk}`} alt="" width={1200} height={630} style={{ position: "absolute", inset: 0 }} />
        <div style={{ position: "absolute", inset: 0, display: "flex", background: "rgba(12,10,9,0.18)" }} />
        <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", alignItems: "center", padding: "48px 60px", textAlign: "center" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 14, fontSize: 40, letterSpacing: -2 }}>
            <img src={`data:image/svg+xml;base64,${mark}`} alt="" width={46} height={52} />
            Ember
          </div>
          <div style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", justifyContent: "center", gap: 34 }}>
            <div style={{ display: "flex", justifyContent: "center", maxWidth: 1000, fontSize: 108, lineHeight: 0.98, letterSpacing: -6, textWrap: "balance" }}>{title}</div>
            <div style={{ fontSize: 34, color: "#fff" }}>{`${line}.`}</div>
          </div>
        </div>
      </div>
    ),
    size,
  );
}
