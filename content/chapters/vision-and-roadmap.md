---
title: Vision and roadmap
summary: What Ember is for and where it goes next - why build your own engine, the scoreboard every "faster" claim is measured on, where Ember stands against llama.cpp, vLLM and Ollama, the plan for GPUs, the design of sleep and several models on one GPU, and the stage plan to a first release.
---

> **What you'll learn in this chapter**
>
> - Why Ember exists, given vLLM, SGLang, llama.cpp and Ollama
> - The scoreboard: seven scenarios that define "faster", and the rules for measuring them
> - Where Ember stands today, on CPU and on GPU
> - The GPU plan: what an engine needs on a GPU that it didn't need on a CPU
> - Sleep and wake that keeps conversations, and the physics that sets its targets
> - Ember's own methods, and the prior work they build on
> - The stage plan, and what is deliberately out of scope

> **Key concepts**
>
> - **TTFT (time to first token):** how long from sending a request until the first token of the reply appears.
> - **VRAM:** the GPU's own memory. Fast but small (16–80 GB), and everything the GPU computes on must be in it.
> - **PCIe:** the link between the CPU's RAM and the GPU. PCIe 4.0 ×16 moves about **25 GB/s** in practice, PCIe 5.0
>   ×16 about 50.
> - **Pinned memory:** RAM the operating system promises never to move or swap out, so the GPU can copy from it at full
>   PCIe speed. Normal ("pageable") RAM copies 2–3× slower.
> - **Sleep / wake:** moving an idle model off the GPU into RAM, and back when a request arrives, without restarting
>   the server.
> - **Hot swap:** several models take turns on one GPU, each moved in when a request for it arrives.
> - **Paged KV cache:** the KV cache stored in small fixed-size pages handed out as a conversation grows, instead of
>   one big block per user (vLLM's "PagedAttention").
> - **CUDA graph:** a recording of a sequence of GPU kernel launches, replayed with one call.

This chapter is different from the others. Chapters 1–30 report what was built and measured. This one is a **plan**:
the project's vision document (`docs/VISION.md`), locked on 2026-12-13, with a change list for anything that moves
later. Nothing here is a result until a later chapter measures it.

> **Changed on 28 December 2026: the focus is coding agents on one NVIDIA GPU.**
>
> *Run coding agents on your own GPU. Know why when something goes wrong.*
>
> **Why.** A look at the titles of 21,197 issues opened in 2026 for Ollama, llama.cpp, vLLM, LM Studio and oMLX, and at 1,628 comments on Hacker News, showed where developers
> struggle: agents read the whole prompt again at every step, tool calls disappear without a message, and memory is guesswork. The counts are rough, and Reddit is missing. Being as fast as vLLM gives nobody
> a reason to switch.
>
> **Done since (Chapters 29 and 30):** tool calls that never vanish, a report for each request ("why was this slow?"), a memory plan at the start, and the Qwen3.5 to 3.8 models.
>
> **What comes next:** the same coding tasks with Ollama and llama.cpp beside Ember, a first user from outside, then version 0.1.0. After it, agents that sleep and wake one by one (0.2.0), and tool calls that are always well formed (0.3.0).
> **What is paused:** the last 1–2% against vLLM, and new speed work for CPUs. Ember still runs on them.
>
> **How we will know:** agents finish real tasks without a silent failure, the benchmark shows something Ember clearly does better, and ten people outside use it. If not, Ember stays a teaching project.
>
> The rest of this chapter is the plan as it was until then. Where the two disagree, this box counts.

## 31.1 Why build your own engine

The project started as a way to learn how inference works (Chapter 1). By the end of Chapter 15 it had become
something more: a CPU engine that matches llama.cpp at decode and beats it on prompts. That raised the question of
what Ember is *for*. The vision gives three reasons, in order:

1. **Control.** Every line is understood and can be changed: memory layout, scheduling, defaults, file formats.
   Nothing is a black box, and Ember picks its own trade-offs. For example, sleep mode is on by default, where vLLM
   leaves it off.
2. **Performance equal to or better than the competition** (vLLM, SGLang, llama.cpp, Ollama, TGI). It has to be
   *measured*, not claimed: same hardware, same model file, same prompts, interleaved runs (Chapter 13's lesson), and
   the scripts published in `experiments/`. **Losses get published too.**
3. **Learning.** Still the way the work is done: every step logged before it's done, every term explained. This book
   is part of that.

**How to win, honestly.** vLLM and SGLang are built by large teams. Ember can match them on the basics by using the
same proven techniques, measured scenario by scenario. It aims to **clearly beat** them only where they are weak or
don't prioritise:

- switching between several models on one GPU;
- sleeping without losing conversations;
- one engine that runs well on **both CPU and GPU**. vLLM's CPU support is an afterthought, and llama.cpp is weak at
  serving many users at once.

**CPU and GPU are both first-class.** Ember is not a GPU engine with a CPU fallback. Every stage has a CPU part, and
every scenario is run on CPU too, wherever it applies.

## 31.2 The scoreboard

Every claim of "faster" refers to one of these scenarios, measured against named competitors on the same machine. On
CPU the competitors are llama.cpp, Ollama and vLLM's CPU backend. On GPU they are vLLM, SGLang, llama.cpp with CUDA,
and Ollama. A scenario is **won** when Ember's median is at least as good over interleaved runs.

| # | Scenario | Measure |
|---|---|---|
| S1 | One user, long reply | decode tok/s |
| S2 | One user, long prompt | prompt tok/s, TTFT |
| S3 | Many users at once (1, 8, 32, 128) | total tok/s while each user's p95 time per token stays under a limit |
| S4 | Request for a **sleeping** model | time from request to first token (wake + TTFT) |
| S5 | Next turn of a conversation **after its model slept** | TTFT of the new turn |
| S6 | Several models, mixed traffic, one GPU | p95 TTFT and tok/s across models |
| S7 | Memory | users served per GB of GPU memory; RAM per sleeping model |

**Where Ember stands today** (CPU only, the i5-1334U laptop, Q4_K_M files, against llama.cpp, Chapter 15's
interleaved run on AC):

| Model | Decode, Ember / llama.cpp | Prompt 1,024, Ember / llama.cpp | Same top token as llama.cpp |
|---|---|---|---|
| Qwen2.5-1.5B | 16.4 / 17.0 tok/s | **89.4 / 73.5** | ✓ |
| Qwen2.5-3B | 9.4 / 9.0 tok/s | **46.0 / 37.0** | 95.5% |
| Qwen2.5-7B | 3.9 / 4.2 tok/s | **20.7 / 15.7** | 98.6% |

**S1 is even on CPU** (within ±5%, which is run-to-run noise on this laptop). **S2 is won on CPU**: prompts are
1.2–1.4× faster than llama.cpp.

**On GPU** (Chapter 24's scoreboard: an NVIDIA L4, Qwen2.5-1.5B-Instruct, against vLLM 0.35 on the same machine, through
the HTTP API, medians of interleaved runs):

| Ember / vLLM | bf16 | 4-bit (ours / AWQ) |
|---|---|---|
| S1 decode, tok/s | 80.7 / 75.5 (**won**) | 207.7 / 172.1 (**won**) |
| S2 1,024-token prompt, TTFT | 65 / 70 ms (**won**) | 74 / 67 ms |
| S2 4,096-token prompt, TTFT | 261 / 278 ms (**won**) | 274 / 271 ms (level) |
| S3 8 users, total tok/s | 589 / 537 (**won**) | 1,476 / 1,234 (**won**) |
| S3 32 users | 1,895 / 1,829 (**won**) | 3,621 / 3,408 (**won**) |
| S3 128 users | 4,379 / 4,226 (**won**) | 5,115 / 5,216 (98%) |
| Real code: 32 users, 4 shared ~6,000-token contexts | 1,093 / 1,013 tok/s (**won**) | 1,534 / 1,346 (**won**) |
| Real code, median first token | 2.13 / 1.94 s | 2.23 / 1.89 s |

The real-code test (Chapter 22) is not one of S1–S7; it was added after a reader asked how Ember holds up on real
multi-file code. SGLang was last measured in Chapter 22, on another provider's L4, so it is not in this table: in bf16 it
gave 563 / 1,832 / 2,656 tok/s at 8 / 32 / 128 users and 1,060 on real code.

The table was measured before Chapter 26 gave 4-bit models one weight layout. With it, one user of this model gets about 5% fewer tokens per
second (191 against 202 on one machine) and 32 users about 1% fewer; the other 4-bit rows were not measured again.

**Mixture of experts** (Chapter 27: gpt-oss-20b in its published 4-bit weights, same kind of L4, both servers in turns, two rounds):

| | Ember | vLLM |
|---|---|---|
| S1, one user | **62.6 tok/s** (**won**) | 60.0 |
| S2, 1,024 / 4,096-token prompt, TTFT | 191 / **723 ms** (level / **won**) | 191 / 767 ms |
| S3, 8 / 32 users | 241 / 680 tok/s (level) | 238 / 665 |
| 32 users arriving together, TTFT p95 | 810 ms | **763 ms** |

**Sleeping models and several models** (Chapters 25 and 26: the same kind of L4; seconds to the first token. S4, S5 and S7 are from
Chapter 25, on a machine with 36 GB of RAM. The S6 rows are from Chapter 26, where Ollama did not run again; its numbers are Chapter 25's):

| | Ember | vLLM | Ollama |
|---|---|---|---|
| S4, sleeping 1.5B / 7B, 4-bit | **0.15 / 0.54** (**won**) | 0.23 / 0.73 | 3.4 / 4.5 |
| S5, next turn of an 8,000-token chat, 1.5B / 7B | 0.18 / 0.61 (open) | 0.86 / 3.27, without its setting that keeps conversations (`reset_connector=False`); to be measured again | 4.1 / 7.1 |
| S6, three models that fit on the GPU together, busy, p95 | 0.44 | **0.28** | 1.40 |
| S6, three models larger than the GPU, busy, p95 (72 GB of RAM) | **3.2** (**won**) | 16.9 | 102.8 |
| S7, RAM held by three sleeping models | **12.7 GB** | 17.6 GB | none kept |

S6 is split. When the models fit, both engines keep them all awake and vLLM's slowest answers are quicker. When they don't, Ember
waits less. Of S7, "users per GB" is still to be measured.

## 31.3 What's built, and what's next on CPU

**Built (Chapters 1–30):**

| Feature | Chapter |
|---|---|
| Hand-written transformer, tested against Hugging Face (logits to ~3e-5) | 2 |
| OpenAI-compatible HTTP server (chat, completions, streaming) | 4 |
| Int8 weights; GGUF files including split files; packed 4-bit (Q4_K, Q6_K, Q8_0) | 6, 12, 13 |
| Prefix caching (simple version) | 7 |
| Continuous batching, chunked prompts | 8 |
| Speculative decoding, lossless and adaptive (n-gram or draft model) | 9 |
| Rust core with AVX2 / AVX-VNNI kernels and a spinning worker pool | 10, 11, 13–15 |
| CPU Docker image | 16 |
| Several users through all layers in Rust in one pass over the weights (speed still to be measured) | 17 |
| Paged KV cache on CPU: a pool of 16-position blocks, copy-on-write sharing, admission control | 17 |
| Prefix caching by fingerprinted blocks, shared by running and later requests | 17 |
| The engine on a GPU (PyTorch on CUDA) as the reference for GPU kernels; attention scores kept in float32 for bf16 | 18 |
| One decode-attention kernel (Triton) for all users, reading the paged KV pool on the GPU | 18 |
| CUDA graphs for decode steps; fused small ops; our own matrix-vector kernel (one user, bf16: 33 → 76 tok/s) | 19 |
| 4-bit weights on the GPU: calibrated quantizer (+5.3% perplexity), kernels for one user and for many, a saved file and `--quant q4` (one user 174 tok/s, 2.3× bf16; faster than bf16 for 1–64 users) | 20 |
| Prompts through the fused, graph-recorded step as rows; attention split for long conversations; tiled prompt attention | 21 |
| `ember:cuda` Docker image; batched sampling on the GPU; warm-up; the first GPU scoreboard against vLLM (bf16 at 80–98%) | 21 |
| Split-K 4-bit kernel and a thin bf16 matmul for small batches; tuned settings shipped per GPU (4-bit first start 50 s) | 22 |
| Async scheduling (+9–10%); tinygemm pre-shuffled 4-bit for 2–16 rows; holding a request until a shared prefix is computed (real code 2.3×); SGLang on the scoreboard | 22 |
| Our own Marlin-style 4-bit kernel in CUDA (4-bit 32 users +40%, 128 users +14%); decode attention split for long shared contexts (real code +30%, ahead of vLLM) | 23 |
| The CUDA kernel prebuilt in the image (4-bit start 119 → 34 s); kernel choices timed inside the real step; repetition penalty and greedy choice in one kernel; a FlashAttention-2-style prompt kernel; 4-bit scales folded into the weights (bf16 ahead of vLLM from 1 to 128 users, 4-bit at 98% at 128) | 24 |
| Sleep on by default, weights back at the same addresses, conversations kept in RAM; several models on one GPU; deep sleep in a file; the same on a CPU; a management API and `/metrics` | 25 |
| One 4-bit weight layout on the GPU instead of three (awake 7B 18.5 → 9.6 GB, one user 39 → 51.5 tok/s); nothing left behind after an unload | 26 |
| Mixture of experts: Granite MoE and Qwen3-MoE (tested on a CPU), and gpt-oss-20b on the GPU with MXFP4 weights, sliding-window attention, attention sinks, YaRN and harmony; routing inside a CUDA graph; our own CUDA kernel for the experts | 27 |
| Speculative decoding on the GPU for up to 64 users: copying from the text by default, draft models, EAGLE-3 heads | 28 |
| One wheel for every Python and PyTorch version; models by name; one settings file; keys and limits; a chat page; CPU and GPU images | 29 |
| For agents: tool calls that never vanish, a report for each request, a memory plan, `ember connect` | 29 |
| Qwen3.5 to 3.8 (text): running states, saved states in the prefix cache, a 27B in 4 bits on 24 GB | 30 |

**CPU speed is a main goal, not a fallback.** The target is at least llama.cpp's speed on every CPU scenario, and
clearly ahead when serving many users:

| Feature | Status |
|---|---|
| Single-user decode ≥ llama.cpp for 1.5B–7B | partly: 1.5B −4%, 3B +4%, 7B −7%, within run-to-run noise |
| Prompt kernel with weights repacked for the tile | done (Chapter 15), Q6_K still in the old layout |
| **Batched 4-bit decode:** one pass over the weights serves every user in the batch, so total tok/s grows with users | built (Chapter 17); speed to be measured |
| Kernels for server CPUs: AVX-512 and Intel AMX (matrix units on Xeon Sapphire Rapids and later) | later, needs a rented server CPU |
| NUMA-aware threads for servers with several sockets or memory regions | later |
| ARM kernels (NEON/SVE: Graviton, Ampere, Apple) | later |
| Sleep and model pool on CPU too: idle models fall back to their memory-mapped file, conversations' KV caches stay in RAM or go to disk | done (Chapter 25) |
| Mixture-of-experts on CPU: gpt-oss-20b on machines with ≥ 24 GB RAM (each token reads only ~3.6B weights, so it decodes at about 3B-model speed) | the code runs on a CPU (Chapter 27), but in plain PyTorch and not measured for speed; fast kernels are planned |

Batched decode follows from everything in this book. Decode is memory-bound (Chapter 10), so reading each weight once
for *several* users costs almost the same as reading it for one. Chapter 8 showed that with int8. Chapter 17 moved
4-bit batches off the slower PyTorch path into the all-Rust layers; its measurement is the next result to report.

## 31.4 The GPU plan

The laptop has no GPU, so the GPU stages need a rented GPU server. The rule for that is the same as for any spending:
**the hourly price is shown first, and nothing is rented until the go-ahead.** Since Chapter 18 that is an NVIDIA L4,
billed per second under a monthly cap, with no machine left running between sessions: on Modal through Chapter 23, on
instabox since.

The GPU work starts with foundations:

| Feature | Why |
|---|---|
| GPU 4-bit matmul kernels (Q4_K/Q6_K, later MXFP4) reading packed weights directly | the same idea as Chapter 13, for a very different memory system. **Partly built (Chapter 20):** our own 4-bit format, 2.3× bf16 for one user and faster for every batch size; MXFP4 since (Chapter 27); GGUF formats on the GPU still to do |
| Fused kernels: norm + matmul, RoPE + attention, SiLU·mul | each launch and each trip to VRAM costs time. **Built (Chapters 19, 21):** add + norm, RoPE + KV write, SiLU·mul, for decode steps and (since Chapter 21) prompts |
| **CUDA graphs:** record one decode step once and replay it | launching ~300 small kernels per token costs microseconds instead of milliseconds; Chapter 18 measured plain PyTorch decode at 26 tok/s, a quarter of the L4's ~97. **Built (Chapter 19):** one graph per batch size, 1.3–1.9× faster decode |
| Decode attention that reads a paged KV cache directly (FlashAttention / FlashDecoding style) | needed for many users and for sleep. **Built (Chapters 18, 21):** one kernel for all users, 81–85% of the memory's speed with 16–64 users, split over positions for one long conversation (8,192 positions: 3.3× faster in 4-bit), and a tiled kernel for prompts |
| Paged KV cache | needed by decode attention, by sleep (copy only used pages), and by many users; built on CPU (Chapter 17), and the same pool runs on the GPU (Chapter 18) |
| Prefix caching by blocks of tokens on the paged cache, shared across users | built on CPU (Chapter 17), vLLM-style, and the same code runs on the GPU (Chapter 18) |
| Speculative decoding **on by default** wherever measured to pay off, with stronger drafters later | Chapter 9 showed it pays off only in some cases; on a GPU the balance shifts |
| Quantized (8-bit) KV cache | fit more users; smaller sleep copies |
| `ember:cuda` Docker image | the GPU twin of Chapter 16. **Built (Chapter 21):** 5.89 GB, checked on an L4 |
| Async scheduling: launch the next decode step before handling this one's tokens | the host's work per step hides behind the GPU's. **Built (Chapter 22):** +9–10% at every load |
| A Marlin-class 4-bit kernel for many rows, compiled as a CUDA extension | 4-bit at many users was the largest gap (60–64% of vLLM). **Built (Chapters 23–24):** our own, ahead of vLLM up to 32 users and at 98% at 128, prebuilt in the Docker image |
| Decode attention tuned for long contexts; a faster prompt kernel for long contexts | the two gaps the real-code test found (Chapter 22). **Built (Chapters 23–24):** decode 2.8× faster for shared long contexts, prompt attention about 35% less time. The first token on real code is still 0.2–0.3 s behind vLLM |

Several of these are GPU versions of things this book did on CPU. CUDA graphs solve the GPU version of Chapter 14's
problem, where 36 calls per token cost more than they should.

## 31.5 Sleep and wake that keeps conversations

This is the feature the project is named after: embers stay warm and relight instantly. Models that aren't being used
*sleep*, keeping their weights and conversations warm in RAM, and wake in a fraction of a second.

**Built in Chapter 25.** This section is the design as it was planned; where the result differs, it says so.

**What vLLM does today:** sleep mode is opt-in (`enable_sleep_mode`).

- **Level 1** copies the weights to CPU RAM and **throws the KV cache away**.
- **Level 2** throws both away.

So a conversation in progress when its model slept must be **read again from the start** after waking.

**Ember's design** moves one model through four states:

| State | Weights | KV cache | Wake cost |
|---|---|---|---|
| **Active** | GPU | GPU | none |
| **Asleep** (default after idling) | pinned CPU RAM | used pages in pinned CPU RAM | weights copied back on wake; each conversation's KV copied back when it resumes |
| **Deep sleep** | file on disk (memory-mapped) | written to disk, or dropped if RAM is short | read from disk, then copy |
| **Unloaded** | nowhere | dropped | full load |

Key decisions:

- **On by default, and it can be switched off.** A model idle for `--sleep-after` seconds (default 300) goes to sleep.
  A request for it wakes it automatically, with no restart and no manual call. `--sleep-after off` (whole server) or a
  per-model setting keeps models always on the GPU.
- **KV-preserving sleep.** When a model sleeps, the KV pages *actually in use* move to pinned CPU RAM and the GPU
  memory is freed. They are copied back **only when needed, per conversation**, when that conversation's next request
  arrives. Waking a model moves only its weights, and conversations nobody resumes never cost a copy.
- **Why vLLM drops the KV cache, and why Ember doesn't have to.** vLLM's KV pool fills ~90% of GPU memory, which is too
  much to copy. But the *used* part is usually small. Qwen2.5-7B stores 56 KB per token (2 × 28 layers × 4 KV heads ×
  128 values × 2 bytes), so an 8,000-token conversation is about 0.46 GB: **under 20 ms** over PCIe 4.0.
- **The same tiering while awake:** when GPU memory is short, idle conversations' KV pages move to CPU RAM instead of
  being dropped and re-read.
- **Manual control too:** `POST /v1/models/{id}/sleep`, `/wake`, `/unload`, and per-model keep-alive settings.
- **Measured in production:** wake time goes into metrics and response headers, so S4 and S5 are measured in real use,
  not only in benchmarks.

**Targets from physics.** A wake is a copy over PCIe (~25 GB/s for 4.0 ×16, from pinned memory):

| Model (file size) | Copy time | Ember target, asleep → first token |
|---|---|---|
| Qwen2.5-7B Q4_K_M (4.7 GB) | 0.19 s | **≤ 0.3 s** |
| gpt-oss-20b MXFP4 (~13 GB) | 0.52 s | **≤ 0.7 s** |
| Qwen2.5-7B in 16-bit (15.2 GB) | 0.61 s | ≤ 0.8 s |

**What was measured:** the L4 of this book sits on PCIe 3.0, at 12.3 GB/s, so every copy takes twice as long as in this table. There the 7B in
our own 4-bit format wakes to its first token in 0.54 s, against 0.73 for vLLM.

PCIe 5.0 halves these. This is the same reasoning as the roofline in Chapter 10: work out the physical floor first,
then set the target a little above it.

## 31.6 Several models on one GPU

**Built in Chapter 25**, all four points:

- **Model pool:** one Ember process serves many models (`--model a --model b …` or a config file). They all stay
  ready in pinned RAM or as memory-mapped files; the GPU holds as many as fit.
- **Requests name a model** (the OpenAI `model` field). Ember wakes it if needed, and moves the least-recently-used
  model to RAM when GPU memory is short.
- **Fair scheduling across models**, so one busy model can't starve the others, with per-model limits.
- `/v1/models` lists every model with its state (active, asleep, deep sleep), memory use and last-use time.

## 31.7 Ember's own methods

The ideas aren't new on their own. Ember builds on **vLLM's sleep mode, Ollama's `keep_alive`** (which unloads idle
models but keeps no KV cache), **LMCache and SGLang's HiCache** (KV cache offload to CPU and disk) and
**ServerlessLLM** (fast model loading). What's new is combining them into one design that is on by default, and
measuring it against the competitors.

| | Method | Why it helps |
|---|---|---|
| M1 | **Pipelined wake:** copy the weights layer by layer and start computing layer 0 as soon as it arrives | first token ≈ copy time + one layer's compute, not copy + whole prompt. **Not built:** the 7B met its target without it |
| M2 | **Warm process:** one long-lived process keeps the GPU context, compiled kernels and recorded CUDA graphs for every model, so waking is *only* a memory copy | switching models is usually slow because of process start-up, compiling and graph capture (tens of seconds), not the copy |
| M3 | **Packed on the wire:** keep 4-bit weights packed in RAM and copy them packed | 3–4× less data over PCIe than 16-bit weights |
| M4 | **Partial residency:** when memory allows, keep a sleeping model's first few layers on the GPU | with M1, waking starts with a head start |
| M5 | **KV-preserving sleep** (31.5) | resumed conversations skip re-reading (S5) |
| M6 | **Wake on arrival:** start waking as soon as the HTTP request names the model, before tokenizing or queueing | hides tens of milliseconds |
| M7 | **One shared GPU memory pool** for all models' weights and KV pages, reserved once at start-up | no allocation calls or fragmentation when waking |
| M8 | **CPU + GPU in one engine** *(experimental)*: while a big model wakes on the GPU, or when the GPU is full, the CPU path serves small models or starts a reply, then hands the KV cache to the GPU | possible only because Ember writes both paths and controls the KV format |

M8 is the one that depends most directly on this book. An engine with a strong CPU path and a GPU path that share a KV
layout is unusual, and it exists here only because Part IV built the CPU side to llama.cpp's level.

## 31.8 Models, packaging, hardware

**Models:**

- Hugging Face safetensors and GGUF (single or split) are supported today, for Llama, Mistral, Qwen2/2.5 and Qwen3.
- Qwen3.5 to 3.8 since Chapter 30, text only, from safetensors.
- Mixture-of-experts since Chapter 27, from safetensors: gpt-oss-20b on the GPU, Granite MoE and Qwen3-MoE so far only tested on a CPU.
- More families (Gemma, Phi, DeepSeek-style) on demand.

**Serving:**

- Prometheus `/metrics` (tok/s, TTFT, queue length, memory, wake times): done (Chapter 25);
- tool calling: done, tested with a coding agent (Chapters 29 and 30); structured output (JSON schema) later;
- API keys and request limits for a shared server: done.

**Packaging, like vLLM:**

- `ember:cpu`: done (Chapter 16).
- `ember:cuda`: `docker run --gpus all -p 8000:8000 -v ~/models:/models ember:cuda serve --model /models/…`.
- Done (Chapter 29): `pip install ember-llm`, with prebuilt Rust wheels and an `ember` command (`ember serve`, `ember chat`).
- A `docker compose` example with a chat web UI.
- Later: a Helm chart, an AMD (ROCm) image, an ARM CPU image.

**Hardware:**

- Now: x86 CPUs with AVX2, with the fast path on AVX-VNNI.
- Server CPUs (AVX-512, AMX, several sockets) need a rented server: same rule, price first.
- NVIDIA GPUs from the GPU stage on.
- Later: AMD GPUs, Apple Silicon, ARM servers.

**Out of scope for now:** training and fine-tuning, serving one model across several machines, image and audio
generation, and supporting hundreds of architectures.

## 31.9 The stage plan

| Stage | GPU part | CPU part |
|---|---|---|
| 8 ✅ | none | 7B with split GGUF, CPU Docker image (Chapters 12–16) |
| 9 ✅ (GPU) | **GPU foundations:** a PyTorch-on-CUDA reference path ✅ → own 4-bit matmul ✅ (Chapter 20) and decode-attention kernels ✅ (Chapters 18, 21) → paged KV cache ✅ (the CPU pool, on the GPU) → CUDA graphs ✅ and fused decode ops ✅ (Chapter 19) → faster prompts ✅ → CUDA Docker image ✅. First scoreboard against vLLM (S1–S3) ✅ (Chapter 21); async scheduling, a real-code test and SGLang ✅ (Chapter 22); our own CUDA 4-bit kernel and long-context decode ✅ (Chapter 23); level with vLLM ✅ (Chapter 24) | close the prompt gap ✅ (Chapter 15), batched 4-bit decode for many users ✅ built, paged KV on CPU ✅ built, block prefix cache ✅ built (Chapter 17; speed to be measured); scoreboard S1–S3 against llama.cpp and vLLM-CPU |
| 10 ✅ | **Sleep/wake and model pool, on by default** (switchable off): KV kept in CPU RAM while asleep and copied back per conversation, shared memory pool, management API, metrics. Scoreboard S4–S7 (Chapter 25), and its losses repaired (Chapter 26) | the same model pool and sleep on CPU ✅ (Chapter 25) |
| 11 ✅ (GPU) | **Mixture-of-experts and gpt-oss-20b** ✅ (Chapter 27); stronger speculative decoding ✅ (Chapter 28) | *paused:* gpt-oss-20b on CPU (≥ 24 GB RAM); AVX-512 / AMX kernels for server CPUs |
| 12 (now) | **Release v0.1:** rename the Python package `engine` → `ember`, the `ember` command, pip wheels, compose example, API keys, docs; all ✅ (Chapter 29); for agents: tool calling ✅, the report for each request ✅, the memory plan ✅, Qwen3.5 to 3.8 ✅ (Chapter 30); still open: a small benchmark with Ollama and llama.cpp, a first user from outside, the images on a real GPU | *later:* NUMA-aware threads for multi-socket servers |
| 13 | **Listen:** the first ten users and their agents; every failure becomes a test and a fix | none |
| 14 | **Grow:** agents that sleep and wake (0.2.0), tool calls that are always well formed and structured output (0.3.0), the full agent benchmark | none |

Two ordering decisions:

- **Sleep/wake (Stage 10) came before MoE (Stage 11)** because it is one of the three main goals.
- **The paged KV cache comes in Stage 9**, because both sleep (copy only used pages) and serving many users depend on
  it.

Chapter 8 deliberately skipped a paged KV cache on CPU: no measurement there demanded it. Chapter 17 built it anyway,
as foundation work for sharing among users, sleep and the GPU, and lists its speed cost as still to be measured.

## 31.10 How the vision is kept honest

The vision is a locked document with a **change list**. Every change gets a date and a reason, so it's always clear
what was promised and what moved. The first change came the same day, from the project's owner:

- sleep can be switched off;
- a sleeping model's KV cache stays in CPU RAM and is copied to the GPU per conversation, only when that conversation
  resumes;
- CPU speed became a main goal with its own feature list, a CPU part in every stage, and CPU competitors on the
  scoreboard.

The rules that run through this whole book carry into the plan unchanged:

- **log before doing**;
- **measure against a reference, interleaved**;
- **set the bar before measuring**;
- **publish losses too**.

The next chapters of this book will be written the same way, as the stages happen.

## Summary

- Ember exists for control, measured performance and learning. It aims to match the big engines on the basics and
  beat them on multi-model serving, sleep that keeps conversations, and CPU + GPU in one engine.
- Seven scenarios (S1–S7) define "faster". Today on CPU: S1 even with llama.cpp, S2 won (prompts 1.2–1.4× faster).
- Built on CPU since: batched 4-bit decode, a paged KV cache and a block prefix cache (Chapter 17, speed to be
  measured), and sleep (Chapter 25). Next: server CPUs, and fast kernels for mixture-of-experts.
- On GPU (Chapters 18–30), on a rented L4, price first: a reference path, one paged attention kernel for all users,
  CUDA graphs, fused ops, 4-bit weights, long-conversation attention, a CUDA image, async scheduling, and a scoreboard
  against vLLM and SGLang, and our own CUDA 4-bit kernel. bf16 has won S1–S3 against vLLM; 4-bit is ahead up to 32 users
  and at 98% of vLLM at 128. Still behind: the first token on real code, and 4-bit on short prompts.
- Sleep and wake are built (Chapter 25): S4 and S5 are won against vLLM and Ollama. S6 is lost to vLLM when all models fit
  on the GPU, and won when they don't (Chapter 26).
- Mixture-of-experts runs (Chapter 27): gpt-oss-20b is ahead of vLLM for one user and level with many. Stronger speculative
  decoding followed (Chapter 28).
- Ember can be installed with one command, and coding agents work with it (Chapter 29), also with Qwen3.5 to 3.8 (Chapter 30). There llama.cpp still
  writes faster.
- Since 28 December 2026 the focus is coding agents on one GPU; new CPU speed work is paused.
- A stage plan through Release v0.1 and the two stages after it, with a locked vision and a dated change list.

**Next:** the appendices collect the glossary, every test, every experiment and the benchmarking method in one place.
