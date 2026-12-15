import type { MetadataRoute } from "next";

export default function robots(): MetadataRoute.Robots {
  return {
    rules: { userAgent: "*", allow: ["/", "/privacy"], disallow: ["/read/", "/api/", "/sign-in"] },
    sitemap: "https://ember.theskilledguru.com/sitemap.xml",
  };
}
