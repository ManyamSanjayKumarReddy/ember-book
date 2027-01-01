import { Reveal } from "@/components/landing/Reveal";

const POINTS: [string, string][] = [
  ["Idle models sleep", "A model nobody uses gives its GPU memory back."],
  ["A request wakes them", "The caller waits for the model to wake, and then gets the answer."],
  ["One address for all", "Your programs use one URL and one key, and name the model they want."],
];

/** An example, not a measurement: the chat model has the GPU, the others wait for a request. */
const MODELS: [name: string, state: "Awake" | "Asleep", note: string][] = [
  ["Chat", "Awake", "Answering now"],
  ["Coding", "Asleep", "Wakes on the next request"],
  ["Summaries", "Asleep", "Wakes on the next request"],
];

const HUB_URL = "https://ember-hub.theskilledguru.com";

/** Ember Hub, the dashboard for several models. It is in beta; only its owner can make accounts. */
export function Hub() {
  return (
    <section id="hub" className="px-4 py-24 sm:px-6 sm:py-32">
      <Reveal className="panel mx-auto grid w-full max-w-6xl gap-12 p-7 sm:p-10 lg:grid-cols-2 lg:gap-16 lg:p-14">
        <div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-3">
            <h2 className="text-[clamp(32px,3.6vw,48px)] font-medium leading-none tracking-[-0.045em]">Ember Hub</h2>
            <span className="rounded-full border border-[#ff7434]/50 bg-[#ff7434]/10 px-3 py-1 text-[15px] font-medium text-[#ff9a66]">Beta</span>
          </div>
          <p className="mt-6 max-w-[44ch] text-[clamp(18px,1.5vw,20px)] leading-relaxed text-[#d9d2c8] text-pretty">
            Several models that share one GPU, with a dashboard to look after them.
          </p>
          <dl className="mt-9 flex flex-col gap-6">
            {POINTS.map(([title, text]) => (
              <div key={title}>
                <dt className="text-lg font-medium">{title}</dt>
                <dd className="mt-1 max-w-[48ch] text-[17px] leading-relaxed text-muted text-pretty">{text}</dd>
              </div>
            ))}
          </dl>
          <a
            href={HUB_URL}
            className="mt-10 inline-flex items-center rounded-full bg-white px-7 py-4 font-medium text-[#1b1917] transition-transform duration-150 hover:-translate-y-0.5"
          >
            See Ember Hub
          </a>
        </div>
        <div className="flex flex-col justify-center">
          <figure>
            <figcaption className="mb-4 text-[15px] text-muted">For example: three models, one GPU</figcaption>
            <ul className="flex flex-col gap-3">
              {MODELS.map(([name, state, note]) => {
                const awake = state === "Awake";
                return (
                  <li
                    key={name}
                    className={`flex items-center gap-4 rounded-[14px] border px-5 py-5 ${awake ? "border-[#ff7434]/45 bg-[#ff7434]/10 shadow-[0_0_60px_-20px_#ff7434]" : "border-white/10 bg-black/40"}`}
                  >
                    <span aria-hidden className={`h-2.5 w-2.5 shrink-0 rounded-full ${awake ? "bg-[#ff7434] shadow-[0_0_14px_#ff7434]" : "bg-white/25"}`} />
                    <span className="min-w-0 flex-1">
                      <span className={`block text-lg font-medium ${awake ? "text-white" : "text-[#d9d2c8]"}`}>{name}</span>
                      <span className="block text-[15px] text-muted">{note}</span>
                    </span>
                    <span className={`text-[15px] font-medium ${awake ? "text-[#ff9a66]" : "text-muted"}`}>{state}</span>
                  </li>
                );
              })}
            </ul>
          </figure>
          <p className="mt-7 text-[15px] leading-relaxed text-muted text-pretty">
            The Hub is in beta. Accounts are by invitation for now. It runs models on Ember, with vLLM as an option.
          </p>
        </div>
      </Reveal>
    </section>
  );
}
