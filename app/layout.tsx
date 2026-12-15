import type { Metadata } from "next";
import { Geist, JetBrains_Mono, Source_Serif_4 } from "next/font/google";
import "katex/dist/katex.min.css";
import "./globals.css";

import { BOOK_TITLE } from "@/content/outline";

// Serif for long reading, sans for the interface, mono for code.
const serif = Source_Serif_4({ variable: "--font-source-serif", subsets: ["latin"] });
const sans = Geist({ variable: "--font-geist", subsets: ["latin"] });
const mono = JetBrains_Mono({ variable: "--font-jetbrains", subsets: ["latin"] });

const DESCRIPTION =
  "A free book: building an LLM inference engine from scratch, from a laptop CPU to beating llama.cpp on prompts and onto the GPU. Every step planned, measured and checked.";

export const metadata: Metadata = {
  metadataBase: new URL(process.env.SITE_URL ?? "https://ember.theskilledguru.com"),
  title: { default: `Ember: ${BOOK_TITLE}`, template: `%s · Ember` },
  description: DESCRIPTION,
  openGraph: { type: "book", siteName: "Ember", title: BOOK_TITLE, description: DESCRIPTION },
  twitter: { card: "summary_large_image", title: BOOK_TITLE, description: DESCRIPTION },
};

// Before the first paint: marks that scripts run (the landing page's scroll animations need it) and sets the colour
// theme (no flash of the wrong theme).
const themeScript = `document.documentElement.classList.add("js");try{var t=localStorage.getItem("theme");if(t==="dark"||(!t&&matchMedia("(prefers-color-scheme: dark)").matches))document.documentElement.classList.add("dark")}catch(e){}`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${serif.variable} ${sans.variable} ${mono.variable} h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: themeScript }} />
      </head>
      <body className="min-h-full bg-paper text-ink font-sans">{children}</body>
    </html>
  );
}
