---
title: "Shipping it: Docker"
summary: Packaging Ember as a CPU Docker image that runs with one command on any x86 machine - a multi-stage build, compiling for a portable baseline while keeping the fast kernels, what makes up 1.43 GB, a check that the portable build costs no speed, and the summary of the whole 4-bit stage.
---

> **What you'll learn in this chapter**
>
> - Docker images and containers, and why an inference engine wants one
> - Multi-stage builds: compile in one image, ship from another
> - Compiling for a CPU *baseline* without losing the hand-written fast paths
> - Choosing what goes into an image, and what it costs in size
> - Checking that portability costs no speed, interleaved, against a native build
> - The state of Ember at the end of the 4-bit stage, and the lessons from it

> **Key concepts**
>
> - **Docker image / container:** a packaged program with everything it needs. `docker run` starts a *container* (a
>   running copy) from an image, the same way on any Linux, Mac or Windows machine with Docker.
> - **Multi-stage build:** the image is built in two steps. A "builder" image with the Rust compiler compiles the
>   kernels, and only the result is copied into a small "runtime" image.
> - **Target CPU / baseline (`x86-64-v3`):** which instructions the compiler may use everywhere. `native` means "this
>   exact CPU" and can crash elsewhere ("illegal instruction"). `x86-64-v3` means any x86 CPU from about 2015 on (AVX2,
>   FMA).
> - **Runtime feature detection:** code asks the CPU at run time which instructions it has
>   (`is_x86_feature_detected!`) and picks a kernel accordingly.

## 16.1 Why a Docker image

The vision for Ember (Chapter 31) has a simple test for "usable by other people": **one `docker run` on any x86
machine**, the way vLLM ships an image. Until now Ember needed a Python environment, a Rust toolchain to build
`engine_rs`, and a C++ compiler for the int8 kernel. That's fine on the laptop it was built on, and a wall for anyone
else.

The image has to do four things:

- run on CPUs other than this i5-1334U, without "illegal instruction" crashes;
- still use AVX-VNNI where the CPU has it, because that is where the speed comes from;
- stay reasonably small;
- keep models outside the image: they are gigabytes, and users bring their own.

## 16.2 The build

The `Dockerfile` has two stages.

**Builder: compile the Rust kernels into a wheel.**

```dockerfile
FROM python:3.12-slim-bookworm AS builder
RUN apt-get update && apt-get install -y --no-install-recommends curl build-essential ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable
ENV PATH=/root/.cargo/bin:$PATH
RUN pip install --no-cache-dir "maturin>=1.5,<2"
COPY rust /src/rust
WORKDIR /src/rust
# The repo builds for "this exact CPU" (target-cpu=native in rust/.cargo/config.toml). An image must run on other
# machines, so build for the x86-64-v3 baseline (AVX2, FMA); RUSTFLAGS overrides the config file. The AVX-VNNI kernels
# are selected at runtime, so they still run where the CPU has VNNI.
ENV RUSTFLAGS="-C target-cpu=x86-64-v3"
RUN maturin build --release --locked --out /wheels
```

The comment carries the key decision. The repository builds with `target-cpu=native` (Chapter 10): the compiler may use
every instruction this CPU has, anywhere. In an image that's a trap. A user with an older CPU would get "illegal
instruction" the first time the compiler happened to use AVX-VNNI in some ordinary loop.

`x86-64-v3` is the safe baseline: AVX2 and FMA, which any x86 CPU from about 2015 has. Does that lose the VNNI kernels?
No, because they never depended on the compiler flag. Every hand-written SIMD kernel is a function marked with the
instructions it needs, such as `#[target_feature(enable = "avx2,fma,avxvnni")]`, and called only after a run-time
check:

```rust
pub fn has_avx_vnni() -> bool {
    is_x86_feature_detected!("avxvnni") && is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
}

// caller (simplified)
if has_avx_vnni() { /* the VNNI kernel */ } else { /* the plain-Rust fallback */ }
```

So the baseline build should lose little speed. That's a prediction, and 16.4 tests it.

**Runtime: only what's needed to run.**

```dockerfile
FROM python:3.12-slim-bookworm
# g++ and ninja: the int8 C++ kernel (Hugging Face models with --quant int8) is compiled for the user's own CPU on
# first use (~30 s), then cached in /home/ember/.cache (mount a volume there to keep it across containers).
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*
# CPU-only PyTorch: ~200 MB instead of the ~2.5 GB CUDA build.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy safetensors tokenizers jinja2 fastapi uvicorn ninja
COPY --from=builder /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels

RUN useradd --create-home ember
WORKDIR /app
COPY engine /app/engine
COPY tests /app/tests
USER ember
ENV PYTHONUNBUFFERED=1 ENGINE_MODEL=/models/model.gguf
EXPOSE 8000
ENTRYPOINT ["python", "-m", "engine"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
```

Choices worth noting:

- **CPU-only PyTorch.** The default PyTorch wheel bundles CUDA libraries. This image has no GPU use, so it installs
  the CPU wheel from PyTorch's own index.
- **`g++` stays.** The int8 C++ kernel from Chapter 6 is compiled on first use for *the user's* CPU, so it gets
  `native` optimisations safely. That's only needed for int8 Hugging Face models; GGUF models run entirely on the Rust
  kernels.
- **A non-root user** (`ember`), so a container compromise doesn't start as root.
- **Models are mounted** at `/models`, read-only. A `.dockerignore` keeps models, data, git history, Rust build output
  and experiments out of the build context.
- **Publishing the image to a registry** (Docker Hub, GitHub's registry) is not part of this step. It's outward-facing,
  so it waits for an explicit decision (and the release stage).

Using it:

```bash
docker build -t ember:cpu .
docker run --rm -p 8000:8000 -v $PWD/models/gguf:/models:ro ember:cpu \
    serve --host 0.0.0.0 --model /models/qwen2.5-1.5b-instruct-q4_k_m.gguf
```

Then any OpenAI client works with `base_url="http://localhost:8000/v1"` (Chapter 4).

## 16.3 The checks

1. **It builds** in 2 min 39 s (`docker build -t ember:cpu .`), with no changes to the code. `RUSTFLAGS` overrides
   the repository's `target-cpu=native`, as planned.
2. **Inside the container**, `engine_rs` loads, reports AVX-VNNI (detected at run time), and uses 10 threads: the
   physical-core count it reads from `/sys`, which containers see as well.
3. **It works.** `run` answers ("The capital of France is Paris.", 14.9 tok/s). `serve` answers `/v1/models` and
   `/v1/chat/completions` over the published port. `tests/test_rust_kernels.py` passes *inside* the container,
   including the int8 C++ kernel, which compiled itself for this CPU with the image's `g++` on first use.
4. **Size: 1.43 GB.**

| Part | Size |
|---|---|
| CPU-only PyTorch | 924 MB |
| g++ and OpenMP | 255 MB |
| other Python packages | 120 MB |
| Debian and Python | ~120 MB |
| Ember's Rust wheel | ~1 MB |

Ember's own kernels are the smallest part by far. The CUDA build of PyTorch alone would have added ~2.5 GB. Later trims,
noted but not done: move `g++` (only needed for int8 Hugging Face models) into a `-full` variant, or stop using PyTorch
on the GGUF path, which now does almost all its work in Rust anyway.

## 16.4 Does portability cost speed?

The check that matters: the container (built for `x86-64-v3`) against the native build on the host (`target-cpu=native`),
same model, same machine. By now the rule for comparisons was fixed (Chapter 13): **alternate the two, round by round**,
so heat hits both alike. Qwen2.5-1.5B Q4_K_M, a 256-token prompt plus 64 generated tokens, 4 rounds each, on AC:

| | Prompt 256 (tok/s) | Decode (tok/s) |
|---|---|---|
| host, `target-cpu=native` | 85.4 | 17.2 |
| `ember:cpu`, `x86-64-v3` | 84.3 | 17.5 |

**The same, within noise.** Both fell from ~100 to ~55 tok/s on prompts over the rounds as the laptop heated up, which
is exactly why they were interleaved. The hot loops are the hand-written `#[target_feature]` kernels, identical in both
builds, so the baseline costs nothing measurable. The container adds no overhead either: its processes are plain Linux
processes, and the model file is mounted read-only and shared through the operating system's page cache.

**Decision:** ship `ember:cpu` built for `x86-64-v3`.

One note on timing: this image was built at the end of the 4-bit stage, *before* Chapter 15's interleaved layout.
Rebuilding it so the image gets the faster prompt kernel is a one-command job, and it's on the list.

## 16.5 Where the 4-bit stage ended

This chapter closed Stage 8 of the build log (Chapters 12–14 and this one), so it is a natural place to take stock,
as recorded at that point, before Chapter 15.

**What was built:**

- a GGUF reader written from scratch, identical to llama.cpp's reader, split files included;
- llama.cpp's block formats unpacked bit for bit;
- 4-bit weights kept packed in RAM, with Rust kernels that unpack on the fly: integer dot products with AVX-VNNI
  (W4A8), a register-tiled prompt kernel, and a lean decode kernel;
- whole layers in Rust for prompts and decode, with one Rust call per token;
- a spinning worker pool that keeps the CPU's clock up;
- Qwen2.5 1.5B, 3B and 7B from the official GGUF downloads;
- a portable CPU Docker image.

**Where it stood** (i5-1334U laptop, Q4_K_M files, against llama.cpp on the same files and machine, interleaved):

| Model | File | Decode Ember / llama.cpp | Prompt 1,024 Ember / llama.cpp | Same top token | Perplexity* |
|---|---|---|---|---|---|
| Qwen2.5-1.5B | 1.11 GB | ~14–17 tok/s (3.7 at the start of Chapter 13's Rust layers) | 62.0 / 85 | ✓ (Chapter 12) | 13.70 |
| Qwen2.5-3B | 2.10 GB | 7.4 / 7.2 (battery), 7.6 / 8.2 (AC) | 28.7 / 36.8 | 95.5% | 10.45 |
| Qwen2.5-7B | 4.68 GB (2 files) | 3.8 / 4.2 (battery) | 14.5 / 21.4 | 99.2% | 7.01 |

\*512-token windows over the whole evaluation text.

Decode was about even with llama.cpp: ahead or behind by up to 10% depending on model, heat and power, since both hit
the same memory wall. Prompts were 1.3–1.7× slower. That gap is what Chapter 15 then closed and reversed (1.2–1.4×
*faster* at every size).

**The stage's lessons**, as written in the log:

1. **Check against a reference byte for byte** (reader and formats identical to llama.cpp), then judge the approximate
   parts by accuracy (KL, top-token agreement, perplexity), never by equality: rounding is chaotic (Chapters 12–13).
2. **On a laptop, heat and the CPU's clock control can matter more than the code.** Benchmark interleaved, look at
   tokens per GHz, and keep cores busy-waiting so the clock stays up (Chapters 13–14).
3. **Set the decision rule before measuring.** Group-128 input scales gave 1.11–1.17×, under the 1.3× bar, so they
   were dropped (Chapter 13).
4. **Overheads add up.** 36 Python → Rust calls per token cost ~5 ms; one call per token removed it (Chapter 14).

**Open items** carried forward: 7B decode (~10% behind llama.cpp in that run), batched GGUF decode for many users at
once, trimming the image, and (after Chapter 15) the interleaved layout for Q6_K and a rebuilt image.

## Summary

- `ember:cpu` is a two-stage image: a builder compiles the Rust kernels into a wheel, and a slim runtime holds CPU-only
  PyTorch, Ember and that wheel.
- Build for the `x86-64-v3` baseline so it runs anywhere with AVX2. The VNNI kernels are chosen at run time, so they
  aren't lost.
- 1.43 GB, mostly PyTorch. Models are mounted read-only, not built in. Runs as a non-root user.
- Interleaved against a native build: 84.3 against 85.4 tok/s on prompts, 17.5 against 17.2 on decode. Portability
  costs nothing measurable.
- Publishing to a registry waits for an explicit decision.

**Next:** Chapter 17 serves many users at once: batched 4-bit decode, a paged KV cache and a prefix cache of shared
blocks. Chapters 18–24 take it onto a GPU, Chapters 25 and 26 let models sleep and share one, Chapter 27 runs a mixture-of-experts model, Chapters 28–30 guess, serve agents and run Qwen3.5, and Chapter 31 looks forward: what Ember is for, what's still missing,
and the rest of the plan.
