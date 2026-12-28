import type { MetadataRoute } from "next";

const SITE = "https://ember.theskilledguru.com";

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    { url: `${SITE}/`, changeFrequency: "weekly", priority: 1 },
    { url: `${SITE}/read`, changeFrequency: "weekly", priority: 0.9 },
    { url: `${SITE}/benchmarks`, changeFrequency: "monthly", priority: 0.8 },
    { url: `${SITE}/privacy`, changeFrequency: "yearly", priority: 0.2 },
  ];
}
