import type { NextConfig } from "next";

/** Where Mintlify serves the guides (mintlify/), like https://NAME.mintlify.site. Unset on this machine: /docs goes to the preview, `npm run docs`. */
const DOCS = process.env.DOCS_ORIGIN;
if (process.env.VERCEL && !DOCS) throw new Error("DOCS_ORIGIN is not set: /docs would lead nowhere");

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  async redirects() {
    return [
      // The book's page is /read, above its chapters.
      { source: "/book", destination: "/read", permanent: false },
      ...(DOCS ? [] : [{ source: "/docs/:path*", destination: "http://localhost:3200/:path*", permanent: false }]),
    ];
  },
  async rewrites() {
    if (!DOCS) return [];
    return [
      { source: "/docs", destination: `${DOCS}/docs` },
      { source: "/docs/:path*", destination: `${DOCS}/docs/:path*` },
      { source: "/_mintlify/:path*", destination: `${DOCS}/_mintlify/:path*` },
      { source: "/mintlify-assets/:path+", destination: `${DOCS}/mintlify-assets/:path+` },
      { source: "/api/request", destination: `${DOCS}/_mintlify/api/request` },
    ];
  },
  // Chapters are read from content/ at request time (after the reader check), so ship them with the server code.
  outputFileTracingIncludes: { "/**": ["./content/**/*"] },
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
