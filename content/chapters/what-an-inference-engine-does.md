---
title: What an inference engine does
summary: The job of an inference engine, what a model looks like on disk, the two numbers that limit its speed, and the plan for building one from scratch on a laptop.
---

> **What you'll learn in this chapter**
>
> - What "inference" means, and what an inference engine has to do between a question arriving and an answer streaming back
> - What a language model actually is on disk: a shape, a pile of named numbers, and a tokenizer
> - The two phases of every request, **prefill** and **decode**, and why one is limited by arithmetic and the other by memory
> - A back-of-the-envelope formula that predicts generation speed before writing any code
> - How this book is organised, and the rule that every optimisation must be checked against a known-correct reference

## 1.1 The problem

A language model is a function. Text goes in, and out comes a score for every word the model knows, saying how
likely that word is to come next. That's all. Everything that makes a model look like it's having a conversation is
built *around* that function by a program that calls it again and again: pick the next word, append it, ask again.

That program is the **inference engine**. *Training* is the expensive process that set the model's numbers;
*inference* is running the model with those numbers fixed, to get answers. The engine is what you install when you
run a model yourself: llama.cpp, Ollama, vLLM, SGLang and TGI are all inference engines. This book builds one from
scratch, called **Ember**, and explains every piece along the way.

An engine's job, from the moment a request arrives:

1. **Load** the model's numbers (the *weights*) into memory, once, at startup.
2. **Tokenize** the request: turn text into the integer IDs the model reads.
3. **Format** it the way the model was trained to see conversations (the *chat template*).
4. **Run the model** on all those tokens to get the scores for the next token.
5. **Sample** a token from those scores.
6. **Repeat** steps 4–5, one token at a time, until the model says it's done or a length limit is hit.
7. **Detokenize** and **stream** the text back as it is produced.
8. Do all of this for **many users at once**, as fast as the hardware allows, without ever giving a wrong answer.

Steps 1–7 make an engine *work*. Step 8 is where almost all the engineering in this book goes.

## 1.2 Starting point: one laptop, no GPU

Every number in this book was measured on one machine, chosen because it is ordinary:

| Part | What it is | Why it matters |
|---|---|---|
| CPU | Intel Core i5-1334U: 2 performance cores (hyper-threaded) + 8 efficiency cores, 12 threads | Everything runs here. It has AVX2, FMA and **AVX-VNNI** (fast int8 dot products), which later chapters use heavily |
| RAM | 14 GB, about 20 GB/s in practice | Holds the model; its speed sets the ceiling for generation |
| GPU | Intel integrated graphics only | No NVIDIA GPU, so no CUDA. The GPU chapters come later, on a rented server |
| Software | Python 3.12, PyTorch, Rust | Python first, Rust for the hot loops |

That constraint shaped everything. With no GPU to hide inefficiency, every wasted byte and every wasted instruction
shows up directly as lost speed. That makes a laptop CPU an unusually honest teacher.

The very first measurement wasn't about models at all. Only 3.1 GB of RAM was free: Chrome, VS Code and PyCharm were
holding 9 GB between them. Closing them freed **8.3 GB**. It sounds trivial, but it's the first lesson of inference:
**a model's weights must sit in RAM the whole time it runs**, so memory decides which models you can run at all.

## 1.3 What a model is, on disk

Download a model from Hugging Face and you get a folder like this:

| File | What it holds |
|---|---|
| `config.json` | The architecture's *shape*: how wide the vectors are (`hidden_size`), how many layers, how many attention heads |
| `model.safetensors` | Named arrays of numbers, e.g. `model.layers.0.self_attn.q_proj.weight` with shape `[576, 576]` |
| `tokenizer.json` | The vocabulary and the rules for turning text into token IDs and back |
| `tokenizer_config.json` | Among other things, the **chat template**: how a conversation becomes one string |
| `generation_config.json` | Default sampling settings and the *stop* tokens |

The first two models used in this book were tiny on purpose:

- **SmolLM2-135M-Instruct** (269 MB): 135 million parameters. Too small to be smart, but small enough that a full
  test takes seconds, so it is the model the engine was developed against.
- **Qwen2.5-0.5B-Instruct** (about 1 GB): small, but actually useful for chatting.

Both are "Llama-family" *decoder-only transformers*, the design almost every open model uses today. Qwen2 differs
from Llama in one detail (a bias added to three of its projections), so one engine runs both. Later chapters move up
to Qwen2.5 at 1.5B, 3B and 7B parameters.

> **Key concept: weights and parameters.** A *parameter* is one learned number. A *weight matrix* is a grid of them.
> A "7B model" has about 7 billion parameters. Inference never changes them; it only reads them, over and over.

## 1.4 The memory equation

How much RAM does a model need? Almost exactly:

$$
\text{memory} \approx \text{parameters} \times \text{bytes per parameter}
$$

and the bytes per parameter is a choice the engine makes:

| Model | Parameters | float32 (4 bytes) | bfloat16 (2 bytes) | int8 (1 byte) | 4-bit (~0.6 bytes) |
|---|---|---|---|---|---|
| SmolLM2-135M | 0.135 B | 0.54 GB | 0.27 GB | 0.14 GB | 0.08 GB |
| Qwen2.5-0.5B | 0.5 B | 2.0 GB | 1.0 GB | 0.5 GB | 0.3 GB |
| A 3B model | 3 B | 12 GB | 6 GB | 3 GB | 1.8 GB |
| A 7B model | 7.6 B | 30 GB | 15 GB | 7.6 GB | 4.7 GB |

On a 14 GB laptop, a 7B model is impossible in float32, barely possible in int8, and comfortable in 4-bit. That's
why **quantization**, storing each weight in fewer bits, gets several chapters of its own (Chapters 6, 12 and 13). By
the end of the book this laptop runs the 7B model in 4.9 GB.

## 1.5 Prefill and decode: the two halves of every request

Every request has two very different phases.

**Prefill** reads the prompt. All the prompt's tokens are known in advance, so they go through the model *together*,
in one pass (or a few big chunks). Each weight is loaded from memory once and then used for every token in the
prompt.

**Decode** writes the answer, one token at a time. Token 11 can't be computed until token 10 has been chosen, so
each step pushes a *single* token through the whole model.

The first measurement of the finished generation loop (Chapter 3) shows the difference starkly:

| Model | Weights | Prefill | Decode | Time to first token |
|---|---|---|---|---|
| SmolLM2-135M | 0.54 GB | 363 tok/s | 19.8 tok/s | 94 ms |
| Qwen2.5-0.5B | 1.98 GB | 149 tok/s | 6.7 tok/s | 269 ms |

Prefill is about **20× faster per token** than decode: same model, same weights, same math. The reason is the
single most important idea in inference performance:

- In **decode**, every weight is read from RAM to be used **once** (for one token). The processor spends its time
  *waiting for memory*. Decode is **memory-bound**.
- In **prefill**, every weight read from RAM is used for **hundreds of tokens**. Now memory has plenty of time, and
  the processor's arithmetic is the limit. Prefill is **compute-bound**.

> **Key concept: memory-bound vs compute-bound.** A computation is *memory-bound* when it finishes as soon as its
> data arrives: faster arithmetic wouldn't help, only fewer bytes or faster memory would. It is *compute-bound* when
> the data is already there and the arithmetic units are the bottleneck. Decode is the first kind, prefill the second.
> Almost every optimisation in this book is aimed at one of the two, and knowing which is half the work.

## 1.6 Predicting speed before writing code

Because decode reads every weight once per token, its speed has a hard ceiling you can calculate on paper:

$$
\text{decode tokens/s} \;\le\; \frac{\text{memory bandwidth (bytes/s)}}{\text{bytes read per token}}
\;\approx\; \frac{\text{RAM bandwidth}}{\text{model size}}
$$

On this laptop, with about 20 GB/s of RAM bandwidth:

| Model | Size in memory | Ceiling | Measured at the end of Part IV |
|---|---|---|---|
| Qwen2.5-0.5B, float32 | 1.98 GB | ~10 tok/s | |
| Qwen2.5-1.5B, 4-bit | 1.11 GB | ~18 tok/s | 16.4 tok/s |
| Qwen2.5-7B, 4-bit | 4.68 GB | ~4.3 tok/s | 3.9–4.1 tok/s |

This formula is worth memorising. It says that for generating text on a CPU, **making the model smaller is the
same as making it faster**, which is why 4-bit weights help speed as much as they help memory. It also says when to
stop optimising code: once you're near the ceiling, only fewer bytes can help. Chapter 5 turns this into a tool that
reports "effective bandwidth" for every benchmark, so every run says how close it got.

Prefill has a different ceiling, set by how many multiply-adds per second the CPU can do. That's the subject of
Chapters 10, 11 and 15, where hand-written kernels take prompt processing on the 7B model from about 13 to 21 tokens
per second, past llama.cpp on the same machine.

## 1.7 Why build one at all?

llama.cpp, Ollama and vLLM already exist and work well. There are three reasons to build Ember anyway, and they run
through the whole book:

1. **Control.** In an engine you wrote, nothing is a black box. You choose the memory layout, the scheduling and the
   defaults.
2. **Performance, measured.** The goal is to equal or beat the established engines, *measured* on the same hardware,
   the same model file and the same prompts, with the losses published as well as the wins. Chapters 14 and 15
   compare Ember with llama.cpp this way.
3. **Understanding.** Reading an engine's source tells you what it does. Building one, and measuring each decision,
   tells you *why*.

## 1.8 The rule that holds the book together

A hand-written transformer can be subtly wrong and still produce fluent text. A sign flip in a rotation, or the
wrong grouping of attention heads, gives answers that are plausible but slightly worse, and nothing crashes. So before
the engine was allowed to be fast, it had to be **provably right**:

- The engine's outputs are compared **number by number** with a *reference implementation* (Hugging Face
  `transformers`) on the same prompt. For SmolLM2-135M the largest difference across every position and every
  vocabulary entry was **3.1 × 10⁻⁵**, float rounding noise, and the top predicted token matched at **100%** of
  positions.
- Every later speed-up (int8, batching, Rust kernels, 4-bit, the interleaved layout) is checked against that same
  reference, or against a measure of accuracy when it is deliberately approximate.

The rule is: **build the reference check before optimising, and run it after every optimisation.** You'll see it
applied in every chapter, and you'll see it catch real bugs.

## 1.9 Python first, then Rust

The engine started in Python, which raised the obvious question: isn't Python too slow?

Measured on SmolLM2-135M, one decode step took **41.5 ms**. Reading 538 MB of weights at ~40 GB/s (the theoretical
peak of this RAM) would take about 13.5 ms, so a lot of time was going somewhere other than reading weights. The
culprit was **2,682 small PyTorch calls per token**, each with a few microseconds of Python and dispatch overhead.
Python wasn't doing the math (PyTorch's C++ kernels were), but for a tiny model the per-call overhead was a large
share of the time.

The decision was to **build the whole engine in Python first**, fast to write and easy to verify, and then move the
hot per-token loop into **Rust** with hand-written kernels (Part IV). The Python version became the known-correct
reference the Rust version is tested against. That pattern, a simple correct version first and a fast version checked
against it, is how the whole book proceeds.

## 1.10 How this book is organised

The chapters follow the order in which Ember was actually built. Each one starts with what you'll learn and the key
concepts, explains the idea, shows the code and the tests, gives the measurements (with the conditions they were
taken under), and doesn't hide the dead ends.

- **Part I: A working engine.** The transformer, the tokenizer and sampler, and an OpenAI-compatible server.
- **Part II: Measuring.** Benchmarks, and finding where the time actually goes.
- **Part III: Fitting and speeding up.** Int8 weights, prefix caching, continuous batching, speculative decoding.
- **Part IV: Down to the hardware.** Rust and SIMD, int8 kernels, the GGUF file format, 4-bit kernels, matching
  and then beating llama.cpp, and shipping it in Docker.
- **Part V: Serving many users.** Several users in one pass over the weights, a paged KV cache, and a prefix cache of
  blocks shared by everyone.
- **Part VI: Onto the GPU.** The engine on a rented GPU as a reference, a first GPU kernel of our own (attention for
  every user at once), CUDA graphs and fused kernels, 4-bit weights that make one user's decode 2.3× faster
  than bf16, async scheduling, a 4-bit kernel of our own in CUDA, and a scoreboard against vLLM and SGLang on the
  same GPU, on synthetic requests and on real code (in bf16 ahead of vLLM from 1 to 128 users).
- **Part VII: Many models.** Models that sleep when idle and wake in a fraction of a second with their conversations
  intact, several models sharing one GPU, and a scoreboard against vLLM and Ollama. Then a night of repairs by an agent working
  alone.
- **Part VIII: Mixture of experts.** OpenAI's gpt-oss-20b on one GPU: routing, 4-bit floating-point weights, and a kernel
  that brings it level with vLLM.
- **Part IX: Where Ember goes next.** The vision, what is won and lost so far, and the plan to a first release.

## Summary

- An inference engine runs a fixed model again and again, one token at a time, and wraps it in tokenizing,
  sampling, streaming and scheduling.
- A model on disk is a shape (`config.json`), named weight arrays, and a tokenizer with a chat template.
- Memory needed ≈ parameters × bytes per parameter, so quantization decides which models fit.
- **Prefill** (reading the prompt) is compute-bound; **decode** (writing the answer) is memory-bound and about 20×
  slower per token.
- Decode speed ≤ memory bandwidth ÷ model size: smaller models are faster models.
- Ember is built correct first, checked against a reference at every step, and only then made fast.

**Next:** Chapter 2 builds the transformer itself, from the embedding table to the final scores, and proves it right
to five decimal places.
