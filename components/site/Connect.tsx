"use client";

import { useState } from "react";

import { CopyButton } from "@/components/site/CopyButton";
import type { Piece } from "@/lib/engine";

const TABS = [
  ["opencode", "OpenCode", "One command sets it up"],
  ["agent", "Another agent", "Three values to fill in"],
  ["code", "Your own code", "Change one address"],
  ["chat", "Just chat", "In your browser"],
] as const;
type Tab = (typeof TABS)[number][0];

const mono = "font-mono text-[0.93em] text-[#f4f2ee] [overflow-wrap:anywhere]";
const SERVE = "ember serve openai/gpt-oss-20b";

/** One window, four ways to use Ember. Each is two or three short steps with something to copy. */
export function Connect({ code }: { code: Record<"start" | "connect" | "python", Piece> }) {
  const [on, setOn] = useState<Tab>("opencode");
  return (
    <div className="panel-solid grid overflow-hidden lg:grid-cols-[290px_minmax(0,1fr)]">
      <div role="group" aria-label="What do you want to connect?" className="grid grid-cols-2 gap-1 border-b border-white/10 p-2 lg:flex lg:flex-col lg:border-b-0 lg:border-r lg:p-3">
        {TABS.map(([id, label, about]) => (
          <button
            key={id}
            type="button"
            aria-pressed={on === id}
            aria-controls={`connect-${id}`}
            onClick={() => setOn(id)}
            className={`rounded-[14px] px-4 py-3 text-left transition-colors lg:py-4 ${on === id ? "bg-white/10" : "hover:bg-white/5"}`}
          >
            <span className={`block text-[17px] font-medium ${on === id ? "text-white" : "text-[#d9d2c8]"}`}>{label}</span>
            <span className={`mt-0.5 hidden text-[15px] sm:block ${on === id ? "text-[#ff9a66]" : "text-muted"}`}>{about}</span>
          </button>
        ))}
      </div>

      <div className="min-w-0 p-5 sm:p-9 lg:min-h-[500px]">
        <Panel id="opencode" on={on} note={<>The second command writes OpenCode’s settings file, <code className={mono}>opencode.json</code>, and keeps what is already in it. For all your projects at once, add <code className={mono}>--global</code>.</>}>
          <Step n={1} title="Start Ember, with room for long conversations">
            <Line text={code.start.code} />
          </Step>
          <Step n={2} title="In your project, tell OpenCode about it">
            <Line text={code.connect.code} />
          </Step>
          <Step n={3} title="Start working">
            <Line text="opencode" />
          </Step>
        </Panel>

        <Panel id="agent" on={on} note="It works with agents that speak OpenAI’s chat completions. So far we have tested only OpenCode. Agents that need Anthropic’s API or OpenAI’s Responses API don’t work yet.">
          <Step n={1} title="Start Ember, with room for long conversations">
            <Line text={code.start.code} />
          </Step>
          <Step n={2} title="In your agent’s settings, choose “OpenAI-compatible” and fill in">
            <dl className="flex flex-col gap-2">
              {[
                ["Base URL", "http://localhost:8000/v1"],
                ["API key", "none"],
                ["Model", "openai/gpt-oss-20b"],
              ].map(([k, v]) => (
                <div key={k} className="flex items-center gap-4 rounded-[14px] border border-white/10 bg-black/40 py-1.5 pl-5 pr-2">
                  <dt className="w-20 shrink-0 text-[15px] text-muted">{k}</dt>
                  <dd className={`min-w-0 flex-1 text-[15px] ${mono}`}>{v}</dd>
                  <CopyButton text={v} what={k} />
                </div>
              ))}
            </dl>
          </Step>
        </Panel>

        <Panel id="code" on={on} note="With one model running, any model name will do. Every language that can send a web request can use the same address.">
          <Step n={1} title="Start Ember">
            <Line text={SERVE} />
          </Step>
          <Step n={2} title="Use OpenAI’s package with Ember’s address">
            <div className="rounded-[14px] border border-white/10 bg-black/40">
              <div className="flex items-center justify-between border-b border-white/10 py-1 pl-5 pr-2 text-[15px] text-muted">
                Python <CopyButton text={code.python.code} what="Python" />
              </div>
              <div tabIndex={0} role="region" aria-label="Python" className="engine-code on-dark overflow-x-auto bg-transparent! p-5 text-[15px] leading-[1.75]" dangerouslySetInnerHTML={{ __html: code.python.html }} />
            </div>
          </Step>
        </Panel>

        <Panel id="chat" on={on} note={<>The chat page is part of Ember: nothing else to install, and no account. In the terminal, <code className={mono}>ember chat Qwen/Qwen2.5-0.5B-Instruct</code> does the same without a server.</>}>
          <Step n={1} title="Start Ember">
            <Line text={SERVE} />
          </Step>
          <Step n={2} title="No GPU? Start a small model instead">
            <Line text="ember serve Qwen/Qwen2.5-0.5B-Instruct" />
          </Step>
          <Step n={3} title="Open the chat page">
            <Line text="http://localhost:8000" prompt="" />
          </Step>
        </Panel>
      </div>
    </div>
  );
}

/** Every panel is in the page; one is shown. */
function Panel({ id, on, note, children }: { id: Tab; on: Tab; note: React.ReactNode; children: React.ReactNode }) {
  return (
    <div id={`connect-${id}`} hidden={on !== id}>
      <ol className="flex flex-col gap-7">{children}</ol>
      <p className="mt-8 max-w-[66ch] border-t border-white/10 pt-6 text-[17px] leading-relaxed text-muted">{note}</p>
    </div>
  );
}

function Step({ n, title, children }: { n: number; title: string; children: React.ReactNode }) {
  return (
    <li>
      <h3 className="mb-3 flex items-baseline gap-3 text-lg font-medium">
        <span className="text-[#ff7434] tabular-nums">{n}</span>
        {title}
      </h3>
      {children}
    </li>
  );
}

/** One command, on one or more lines. */
function Line({ text, prompt = "$" }: { text: string; prompt?: string }) {
  return (
    <div className="flex items-center gap-3 rounded-[14px] border border-white/10 bg-black/40 py-2 pl-5 pr-2">
      {prompt && <span aria-hidden className="select-none self-start pt-[7px] font-mono text-[15px] text-[#ff7434]">{prompt}</span>}
      <code className="min-w-0 flex-1 whitespace-pre-wrap py-1.5 font-mono text-[15px] leading-[1.75] [overflow-wrap:anywhere]">{text}</code>
      <CopyButton text={text} what={text.split("\n")[0]} />
    </div>
  );
}
