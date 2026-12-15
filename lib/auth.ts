import { betterAuth } from "better-auth";
import { nextCookies } from "better-auth/next-js";

import { db } from "@/lib/db";

/**
 * Sign-in for the book: GitHub only, open to anyone with a GitHub account. Users, sessions and accounts live in our
 * own Postgres. lib/access.ts checks on every request that shows book content that the session is valid and belongs
 * to a user with a `github` account row.
 */
export const auth = betterAuth({
  appName: "Ember book",
  database: db,
  socialProviders: {
    github: {
      clientId: process.env.GITHUB_CLIENT_ID!,
      clientSecret: process.env.GITHUB_CLIENT_SECRET!,
    },
  },
  user: {
    validateUserInfo: ({ source }) => {
      if (source.oauth?.providerId !== "github" || source.oauth.profile?.id === undefined) return { error: "not_allowed" };
    },
  },
  session: {
    expiresIn: 60 * 60 * 24 * 30, // a month
    updateAge: 60 * 60 * 24,
    cookieCache: { enabled: true, maxAge: 5 * 60 }, // most page loads skip the database
  },
  onAPIError: { errorURL: "/sign-in" },
  plugins: [nextCookies()], // keep last
});
