import "server-only";

import fs from "node:fs/promises";
import path from "node:path";

import { cacheLife } from "next/cache";

import type { Heading } from "@/lib/book";

/** instabox gives Ember its compute. Every link to it goes through here. */
export const SPONSOR = { name: "instabox", url: "https://go.instabox.sh/manyam-sanjay-kumar-reddy" };

export type Page = { html: string; headings: Heading[] };
export type Piece = { file: string; code: string; html: string };

const rendered = async (name: string) => JSON.parse(await fs.readFile(path.join(process.cwd(), "content", ".rendered", "engine", `${name}.json`), "utf8"));

export async function getBenchmarks(): Promise<Page> {
  "use cache";
  cacheLife("max");
  return rendered("benchmarks");
}

export type AgentRun = {
  steps: { tokens: number; read: number; seconds: number }[];
  clock: { time: string; tokens: number; from_cache: number; read_seconds: number; read_again?: string }[];
};

/** A coding agent's run, step by step, and one prompt sent three times: both as Ember reported them. */
export async function getAgentRun(): Promise<AgentRun> {
  "use cache";
  cacheLife("max");
  return JSON.parse(await fs.readFile(path.join(process.cwd(), "content", "engine", "agent.json"), "utf8"));
}

/** The front page's commands and pieces of the engine's code, highlighted. */
export async function getCode(): Promise<Record<"start" | "connect" | "python" | "sampler" | "prefix" | "accept", Piece>> {
  "use cache";
  cacheLife("max");
  return rendered("code");
}
