import type { MetadataRoute } from "next";

export default function sitemap(): MetadataRoute.Sitemap {
  return [
    { url: "https://ember.theskilledguru.com/", changeFrequency: "weekly", priority: 1 },
    { url: "https://ember.theskilledguru.com/privacy", changeFrequency: "yearly", priority: 0.2 },
  ];
}
