import { betterAuth } from "better-auth";
import { nextCookies } from "better-auth/next-js";

import { isAllowed } from "@/lib/allowlist";
import { db } from "@/lib/db";

/**
 * Sign-in for the book: GitHub only, and only for GitHub accounts on the allowlist (ALLOWED_GITHUB_IDS, numeric
 * GitHub user ids, comma separated). Users, sessions and accounts live in our own Postgres.
 *
 * The allowlist is checked twice:
 *  1. here, when someone signs in (validateUserInfo): a GitHub account not on the list never gets a user row or a
 *     session, it is sent back to /sign-in with an error;
 *  2. in lib/access.ts, on every request that shows book content, against the githubId stored on the user. So
 *     removing an id from the list locks that reader out at once, even with a live session.
 */
export const auth = betterAuth({
  appName: "Ember book",
  database: db,
  socialProviders: {
    github: {
      clientId: process.env.GITHUB_CLIENT_ID!,
      clientSecret: process.env.GITHUB_CLIENT_SECRET!,
      mapProfileToUser: (profile) => ({ githubId: String(profile.id), githubLogin: profile.login }),
    },
  },
  user: {
    additionalFields: {
      githubId: { type: "string", required: false, input: false },
      githubLogin: { type: "string", required: false, input: false },
    },
    validateUserInfo: ({ source }) => {
      if (source.oauth?.providerId !== "github") return { error: "not_allowed" };
      const id = source.oauth.profile?.id;
      if (id === undefined || !isAllowed(String(id))) return { error: "not_allowed" };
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
