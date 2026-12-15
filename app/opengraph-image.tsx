import { ImageResponse } from "next/og";

import { BOOK_SUBTITLE, BOOK_TITLE } from "@/content/outline";

export const alt = BOOK_TITLE;
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

/** The link preview: title and subtitle on warm paper, an ember glow in the corner. */
export default function OpengraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: 80,
          background: "radial-gradient(60% 70% at 85% 100%, #fdba74 0%, #fde7d6 45%, #fbf9f5 80%)",
          color: "#1f1d1a",
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 16, fontSize: 34, fontWeight: 600 }}>
          <div style={{ width: 22, height: 22, borderRadius: 11, background: "#c2410c" }} />
          Ember · a free book
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 24 }}>
          <div style={{ fontSize: 76, lineHeight: 1.05, letterSpacing: -2 }}>{BOOK_TITLE}</div>
          <div style={{ fontSize: 34, color: "#6b655c" }}>{BOOK_SUBTITLE}</div>
        </div>
      </div>
    ),
    size,
  );
}
