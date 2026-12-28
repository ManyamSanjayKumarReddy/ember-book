// The whole book, in reading order. A chapter's text lives in content/chapters/<slug>.md;
// entries without a file yet are shown in the table of contents as "not written yet".

export type OutlineChapter = {
  slug: string;
  title: string;
  /** "1", "2", ... for numbered chapters; "A", "B" for appendices; undefined for front matter. */
  label?: string;
};

export type OutlinePart = { title: string; chapters: OutlineChapter[] };

export const BOOK_TITLE = "Building an LLM Inference Engine from Scratch";
export const BOOK_SUBTITLE = "The making of Ember, from a laptop CPU to beating llama.cpp";

export const OUTLINE: OutlinePart[] = [
  {
    title: "Front matter",
    chapters: [{ slug: "preface", title: "Preface" }],
  },
  {
    title: "Part I: A working engine",
    chapters: [
      { slug: "what-an-inference-engine-does", title: "What an inference engine does", label: "1" },
      { slug: "the-transformer-from-scratch", title: "The transformer from scratch", label: "2" },
      { slug: "tokenizer-sampling-chat", title: "Tokenizer, sampling and chat templates", label: "3" },
      { slug: "openai-compatible-server", title: "An OpenAI-compatible server", label: "4" },
    ],
  },
  {
    title: "Part II: Measuring",
    chapters: [{ slug: "benchmarks", title: "Benchmarks and where time goes", label: "5" }],
  },
  {
    title: "Part III: Fitting and speeding up",
    chapters: [
      { slug: "int8-weights", title: "Int8 weights", label: "6" },
      { slug: "prefix-caching", title: "Prefix caching", label: "7" },
      { slug: "continuous-batching", title: "Continuous batching", label: "8" },
      { slug: "speculative-decoding", title: "Speculative decoding", label: "9" },
    ],
  },
  {
    title: "Part IV: Down to the hardware",
    chapters: [
      { slug: "rust-and-simd", title: "A Rust core and SIMD", label: "10" },
      { slug: "int8-prompts-vnni", title: "Int8 prompts with AVX-VNNI", label: "11" },
      { slug: "gguf-format", title: "The GGUF format", label: "12" },
      { slug: "four-bit-kernels", title: "4-bit kernels", label: "13" },
      { slug: "matching-llama-cpp", title: "Matching llama.cpp: threads, clocks and heat", label: "14" },
      { slug: "beating-llama-cpp-prompts", title: "Beating llama.cpp on prompts: the interleaved layout", label: "15" },
      { slug: "shipping-docker", title: "Shipping it: Docker", label: "16" },
    ],
  },
  {
    title: "Part V: Serving many users",
    chapters: [
      {
        slug: "many-users-paged-kv",
        title: "Many users at once: batched decode, a paged KV cache and a block prefix cache",
        label: "17",
      },
    ],
  },
  {
    title: "Part VI: Onto the GPU",
    chapters: [
      {
        slug: "onto-the-gpu",
        title: "Onto the GPU: a reference path and one attention kernel for all users",
        label: "18",
      },
      {
        slug: "faster-gpu-decode",
        title: "Faster decode steps: CUDA graphs, a profile, fused kernels and our own matrix-vector kernel",
        label: "19",
      },
      { slug: "four-bit-on-the-gpu", title: "4-bit weights on the GPU", label: "20" },
      {
        slug: "serving-against-vllm",
        title: "Many users on the GPU: a scoreboard against vLLM",
        label: "21",
      },
      {
        slug: "closing-the-gap",
        title: "Closing the gap: small batches, async scheduling, and real code",
        label: "22",
      },
      {
        slug: "our-own-cuda-kernel",
        title: "Our own CUDA kernel, and long contexts",
        label: "23",
      },
      {
        slug: "level-with-vllm",
        title: "Level with vLLM: the rest of the decode step",
        label: "24",
      },
    ],
  },
  {
    title: "Part VII: Many models",
    chapters: [
      {
        slug: "models-that-sleep",
        title: "Models that sleep: wake in a fraction of a second, and share one GPU",
        label: "25",
      },
      {
        slug: "one-layout-overnight",
        title: "One copy of the weights: a night of repairs by an agent",
        label: "26",
      },
    ],
  },
  {
    title: "Part VIII: Mixture of experts",
    chapters: [
      {
        slug: "mixture-of-experts",
        title: "Mixture of experts: OpenAI's gpt-oss-20b on one GPU",
        label: "27",
      },
    ],
  },
  {
    title: "Part IX: Guesses, strangers and agents",
    chapters: [
      {
        slug: "guessing-on-the-gpu",
        title: "Guessing on the GPU: checks for many users, and a drafter that reads the big model's thoughts",
        label: "28",
      },
      {
        slug: "strangers-and-agents",
        title: "For strangers and for agents: one wheel, tool calls, and an engine that says why",
        label: "29",
      },
      {
        slug: "running-states",
        title: "Models with a running state: Qwen3.5, saved states, and a 27B on one card",
        label: "30",
      },
    ],
  },
  {
    title: "Part X: Where Ember goes next",
    chapters: [{ slug: "vision-and-roadmap", title: "Vision and roadmap", label: "31" }],
  },
  {
    title: "Appendices",
    chapters: [
      { slug: "glossary", title: "Glossary", label: "A" },
      { slug: "every-test", title: "Every test", label: "B" },
      { slug: "every-experiment", title: "Every experiment and its results", label: "C" },
      { slug: "how-we-benchmark", title: "How we benchmark", label: "D" },
    ],
  },
];
