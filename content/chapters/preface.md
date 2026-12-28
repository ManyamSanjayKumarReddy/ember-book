---
title: Preface
summary: What this book is, who it's for, how it was written, and how to read it.
---

This book tells how to build a large-language-model inference engine from scratch, on a laptop, and make it as fast as
the best open-source engine for that machine. It follows one real project, **Ember**, from a first hand-written
transformer in Python to Rust kernels that process prompts 1.2–1.4× faster than llama.cpp on the same model files.

It is not a survey of inference techniques. Every technique in it was built, tested and measured here, on one
14 GB laptop with no GPU and, from Part VI on, on a rented one, and the book reports what happened, including what didn't work.

## Who it's for

- **Engineers who use inference engines** (vLLM, llama.cpp, Ollama) and want to know what they actually do: why
  generation is limited by memory, what a KV cache is, why batching helps, what "Q4_K_M" means down to the bit.
- **Engineers who want to write fast code** and see the whole path: a number on a page, a prediction from first
  principles, a kernel, a measurement that disagrees, and the reason why.
- **Anyone learning by building.** The project started as exactly that.

You'll need to read Python comfortably. Some chapters show Rust, explained as it appears; you don't need to know Rust
beforehand. The mathematics is matrix multiplication, softmax and a little probability, each introduced when needed.
You don't need a GPU for Parts I to V: they run on an ordinary x86 laptop. The later parts rented one by the hour.

## What you'll have built by the end

- A transformer written by hand and checked number by number against Hugging Face (Part I).
- An OpenAI-compatible server with streaming, prefix caching, continuous batching and lossless speculative decoding
  (Parts I and III).
- Int8 and 4-bit quantized models, read directly from llama.cpp's GGUF files (Parts III and IV).
- A Rust core with AVX2 and AVX-VNNI kernels, a spin-waiting thread pool and an interleaved weight layout (Part IV).
- On this laptop, against llama.cpp on the same files: decode level, prompts 1.2–1.4× faster, the same predictions
  (Chapters 14 and 15).
- A Docker image that runs it anywhere with one command (Chapter 16).
- Many users at once: all of them in one pass over the weights, a paged KV cache, and a prefix cache of shared blocks
  (Chapter 17).
- On a rented GPU: our own kernels, a speed close to vLLM's and often above it, models that sleep, and a mixture of experts (Chapters 18–28).
- A package that installs with one command and works with a real coding agent (Chapters 29 and 30).

## How this book was written

Ember was built one step at a time, and every step was **written down before it was done**: the plan, the reason, the
prediction. The result was written down after, whether it matched or not. That record, the project's build log, runs
to more than 120 steps. A companion file explains every term before the step that needs it.

This book is that log, rewritten for readers. Each chapter covers a group of steps. Its measurements, thresholds and
quoted code come from the log and the repository, and were checked against them before publishing. Where a chapter
says something was "measured", there is a script and a table behind it (Appendix C).

The engine was built in pair-programming sessions with an AI assistant (Claude), and the chapters were drafted from the
log the same way. That's part of the story too: an assistant can write a kernel quickly, but it can't tell whether the
kernel is right or fast. Only the reference checks and the benchmarks can, which is why the book spends so much time on
both.

## How to read it

**In order, the first time.** The chapters follow the order in which Ember was built, and later chapters lean on
earlier ones: the roofline in Chapter 10 explains why Chapter 13 exists, and the benchmark problems of Chapter 9 explain
the method of every chapter after it.

Every chapter has the same shape:

- **What you'll learn** and **Key concepts** boxes at the start. Every term is also in the glossary (Appendix A).
- The idea, the code, the **tests** (Appendix B lists all of them) and the **measurements**, with the conditions they
  were taken under.
- The **dead ends** and **mistakes**, kept in. Several of the most useful lessons in the book come from a number that
  was wrong.
- A **Summary** and a **Next** line.

## Conventions

- **tok/s** is tokens per second: **prompt** (prefill) and **decode** speeds are always reported separately, because
  they are limited by different things.
- **GB** is 10⁹ bytes. **GB/s** is memory bandwidth, the number that limits decode.
- **Perplexity**, **KL divergence** and **top-1 agreement** measure quality (Appendix D). Perplexities are only
  compared within one table, since different texts give different numbers.
- **Interleaved** means the arms of a comparison were run alternately in one process, so heat and background load hit
  them alike. Unless a chapter says otherwise, every comparison from Chapter 9 on was measured this way.
- Timings come from one laptop (an Intel i5-1334U, described in Appendix D). Your absolute numbers will differ; the
  ratios and the reasons should not.

## A living book

The book is updated as the project continues. Parts V and VI are written this way, as the work happened: each
chapter of Part VI on the day its GPU kernels ran. Part VII adds
models that sleep and wake without losing their conversations, and several models on one GPU, and tells of a night in which an AI agent
repaired what that had left open. Part VIII runs a mixture-of-experts model, gpt-oss-20b. Part IX describes what comes next, and its chapters will be written the same way, step by step.
