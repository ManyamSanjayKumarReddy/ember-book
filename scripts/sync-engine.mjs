// Copies what the site shows of the engine into content/engine/: the guides, the results, and the pieces of code on the
// front page. Run by hand after the engine changes, then commit:  node scripts/sync-engine.mjs [../inference-engine]
import fs from "node:fs/promises";
import path from "node:path";

const ROOT = path.join(path.dirname(new URL(import.meta.url).pathname), "..");
const ENGINE = path.resolve(process.argv[2] ?? path.join(ROOT, "..", "inference-engine"));
const OUT = path.join(ROOT, "content", "engine");
const DOCS = path.join(ROOT, "mintlify");
const SITE = "https://ember.theskilledguru.com";
const REPO = "https://github.com/ManyamSanjayKumarReddy/ember/blob/main/";
const GUIDES = ["quickstart", "agents", "apps", "models", "memory", "configuration", "api", "docker", "how-it-works", "troubleshooting"];

const read = (f) => fs.readFile(path.join(ENGINE, f), "utf8");

/** Links between the repo's files become links on this site; what the site does not have goes to GitHub. */
function links(md, from) {
  // (the README writes its links in full, for PyPI; a path from the repo's root is the same thing)
  const up = "../".repeat(from.split("/").length - 1);
  return md.replaceAll(`](${REPO}`, `](${up}`).replace(/\]\((?!https?:|#|mailto:)([^)#\s]+)(#[^)\s]*)?\)/g, (_, file, hash = "") => {
    const p = path.posix.normalize(path.posix.join(path.posix.dirname(from), file));
    const guide = p.match(/^docs\/(.+)\.md$/)?.[1];
    if (GUIDES.includes(guide)) return `](/docs/${guide}${hash})`;
    if (p === "benchmarks/README.md") return `](/benchmarks${hash})`;
    return `](${REPO}${p}${hash})`;
  });
}

/** What the sidebar and a search result say about each guide. */
const ABOUT = {
  quickstart: ["Install Ember, chat with a model, choose another one.", "rocket"],
  agents: ["OpenCode, other agents, and what to do when a step is slow or goes wrong.", "bot"],
  apps: ["Talk to a model in the browser, the terminal, or from your own program.", "message-circle"],
  models: ["What runs today, how it was checked, and what comes next.", "boxes"],
  memory: ["What fits on your GPU, and what Ember keeps for the next message.", "memory-stick"],
  configuration: ["Every setting: flags, one YAML file, environment variables.", "sliders-horizontal"],
  api: ["Endpoints, tool calls, the report for each request, keys and limits.", "plug"],
  docker: ["CPU and GPU images, compose, Open WebUI.", "container"],
  "how-it-works": ["The path of a request through the engine, folder by folder.", "workflow"],
  troubleshooting: ["What Ember's messages mean, and what to do.", "life-buoy"],
};

/** A guide as a Mintlify page: front matter, its own links, and Markdown that MDX would read as code made plain. Code blocks stay as they are. */
function mdx(slug, md) {
  const title = md.match(/^# (.+)\n/);
  const [description, icon] = ABOUT[slug];
  const body = md
    .slice(title[0].length)
    .split(/(^```[\s\S]*?^```$|`[^`\n]+`)/m)
    .map((t, i) =>
      i % 2
        ? t
        : t
            .replace(/<(https?:[^>\s]+)>/g, "[$1]($1)")
            .replaceAll("](/docs/", "](/")
            .replaceAll("](/benchmarks", `](${SITE}/benchmarks`)
            .replace(/[{}]/g, "\\$&")
            .replace(/<(?=[^!])/g, "&lt;"),
    )
    .join("")
    // A name in the bar above each block of code.
    .replace(/^```(bash|python|yaml|json)$/gm, (_, lang) => `\`\`\`${lang} ${{ bash: "Terminal", python: "Python", yaml: slug === "agents" ? "config.yaml" : "ember.yaml", json: slug === "agents" ? "opencode.json" : "JSON" }[lang]}`)
    // GitHub's callouts, as Mintlify's own.
    .replace(/^> \[!(NOTE|TIP|WARNING)\]\n((?:> .*\n?)+)/gm, (_, kind, text) => {
      const tag = kind[0] + kind.slice(1).toLowerCase();
      return `<${tag}>\n${text.replace(/^> /gm, "").trimEnd()}\n</${tag}>\n`;
    });
  return `---\ntitle: ${JSON.stringify(title[1])}\ndescription: ${JSON.stringify(description)}\nicon: ${JSON.stringify(icon)}\n---\n\n{/* Written by scripts/sync-engine.mjs from the engine's docs/${slug}.md. Change it there. */}\n${body}`;
}

function between(text, first, last, what) {
  const a = text.indexOf(first);
  const b = text.indexOf(last, a);
  if (a < 0 || b < 0) throw new Error(`${what}: not found any more; choose the piece again in scripts/sync-engine.mjs`);
  return [a, b];
}

/** A piece of a source file, whole lines, moved to the left edge. */
async function piece(file, first, last) {
  const text = await read(file);
  const [a, b] = between(text, first, last, `${file}: "${first}"`);
  const lines = text.slice(text.lastIndexOf("\n", a) + 1, b + last.length).split("\n");
  const indent = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length));
  return lines.map((l) => l.slice(indent)).join("\n");
}

await fs.rm(OUT, { recursive: true, force: true });
await fs.mkdir(OUT, { recursive: true });
for (const g of GUIDES) await fs.writeFile(path.join(DOCS, `${g}.mdx`), mdx(g, links(await read(`docs/${g}.md`), `docs/${g}.md`)));

// The benchmarks page: the engine's file without its own title and first lines.
const how = await read("benchmarks/README.md");
const results = links(how.slice(between(how, "## A coding agent", "\n", "benchmarks/README.md")[0]), "benchmarks/README.md");
if (results.includes("](/benchmarks")) throw new Error("benchmarks/README.md links to itself; use an anchor");
await fs.writeFile(path.join(OUT, "benchmarks.md"), results);

// The front page's commands: the blocks in the guides, found by how they begin.
async function block(file, lang, first) {
  const found = [...(await read(file)).matchAll(new RegExp("```" + lang + "\\n([\\s\\S]+?)\\n```", "g"))].map((m) => m[1]).find((c) => c.startsWith(first));
  if (!found) throw new Error(`${file}: no ${lang} block that begins with "${first}"`);
  return { file: lang === "python" ? "Python" : "Terminal", lang, code: found };
}
const code = {
  start: await block("docs/agents.md", "bash", "ember serve"),
  connect: await block("docs/agents.md", "bash", "ember connect"),
  python: await block("docs/apps.md", "python", "from openai"),
  sampler: { file: "ember/engine/sampler.py", lang: "python", code: await piece("ember/engine/sampler.py", "if p.top_p < 1.0:", "scatter_(0, order, sorted_probs)") },
  prefix: { file: "ember/kv/prefix_cache.py", lang: "python", code: await piece("ember/kv/prefix_cache.py", "blocks, n, digests = self.pool.match(prompt)", "cache.length = reuse") },
  accept: { file: "ember/speculative/accept.py", lang: "python", code: await piece("ember/speculative/accept.py", "n = 0\n    while n < len(drafts)", "return sampled[:n + 1], n") },
};
// The front page's picture of an agent at work: each step's prompt, and how much of it was new. Requests under 3,000 tokens only make a title.
const result = async (f) => JSON.parse(await read(`gpu/results/step120/${f}`));
const steps = (await result("agent_gptoss_fix.json"))
  .filter((r) => r.prompt.tokens > 3000)
  .map((r) => ({ tokens: r.prompt.tokens, read: r.prompt.read, seconds: r.seconds.read }));
await fs.writeFile(path.join(OUT, "agent.json"), JSON.stringify({ steps, clock: (await result("clock_laptop.json")).requests }, null, 2) + "\n");
// `curl -fsSL https://ember.theskilledguru.com/install.sh | sh`
await fs.mkdir(path.join(ROOT, "public"), { recursive: true });
await fs.copyFile(path.join(ENGINE, "scripts/install.sh"), path.join(ROOT, "public", "install.sh"));
await fs.writeFile(path.join(OUT, "code.json"), JSON.stringify(code, null, 2) + "\n");
console.log(`mintlify: ${GUIDES.length} guides; content/engine: the results, ${Object.keys(code).length} pieces of code, from ${ENGINE}`);
