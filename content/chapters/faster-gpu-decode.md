---
title: "Faster decode steps: CUDA graphs, a profile, fused kernels and our own matrix-vector kernel"
summary: One user's decode on the L4 from 33 to 76 tokens per second in bf16. A whole step recorded once and replayed with one launch, a profile that adds up to the microsecond, 1,078 small kernels fused into 113, a matrix-vector kernel that loses to cuBLAS alone and wins inside the step, and the measurement that says only fewer bytes can help now.
---

> **What you'll learn in this chapter**
>
> - What a CUDA graph is, and what has to change in an engine to use one (static buffers, fixed batch sizes, padding)
> - How to profile a GPU step so the numbers add up: kernel time, idle time and wall time
> - Why 1,078 tiny kernels cost almost 2 ms, and how fusing them into three kernels works
> - How to time a kernel fairly: from memory not from the cache, and launched the way it will really run
> - Why a kernel that is slower alone can be faster in the real step, and which measurement decides
> - How to tell when only fewer bytes can make decode faster

> **Key concepts**
>
> - **CUDA graph:** a recording of a sequence of kernel launches, replayed with one call. Same kernels, same memory
>   addresses, same sizes every time.
> - **Static buffers:** tensors at fixed addresses that a graph reads and writes; new inputs are copied *into* them
>   before each replay.
> - **Profiler (kernel time vs gaps):** a record of every kernel's start and end. The sum of kernel times is the GPU
>   working; the step's time minus that sum is the GPU idle.
> - **Achieved bandwidth:** bytes a kernel must read ÷ its time, compared with the GPU's peak (L4: 300 GB/s).
> - **Matrix-vector product (GEMV):** one row times a matrix. Each weight is used once, so memory bandwidth sets the
>   speed.
> - **Kernel fusion:** several small operations in one kernel, which reads its input once and writes its output once.
> - **L2 cache (GPU):** a 48 MB memory on the L4's chip, shared by all SMs and much faster than its main memory.
> - **Autotuning:** trying several block sizes on the real shapes and keeping the fastest.

This chapter covers engine Steps 57–60. Chapter 18 ended with one user decoding at 33 tokens per second, a third of
what the L4's memory allows. Four steps later it is at **75.9**, and the decode step is 96% matrix-vector products
running at about 87% of the memory's speed. Each step began with a prediction, and three of the four missed in some
way. The misses taught the most. The GPU time for all four cost about **$0.25**.

## 19.1 Where Chapter 18 left one user

The model is Qwen2.5-1.5B-Instruct in bf16: 3.09 GB of weights. A decode step reads every weight once, so at the L4's
300 GB/s the step can't be faster than **10.3 ms** (~97 tokens per second). Chapter 18's step took ~30 ms for one user
and ~34 ms for 16. Sixteen users do far more work, yet the step was barely slower. So the step time wasn't set by the
GPU's work. It was set by the CPU launching the work: about 15 small kernels per layer × 28 layers, each launched
from Python, each costing 5–10 µs of CPU time. The GPU finished each kernel and waited for the next.

That is what *launch-bound* means, and Chapter 14 had met the CPU version of it: 36 calls from Python into Rust per
token cost more than the work they started. The fix there was one call per token. On a GPU the fix has a name.

## 19.2 CUDA graphs: record one step, replay it

A **CUDA graph** records every launch of a piece of code once, and replays the whole recording with one call. The
recording keeps the exact kernels, sizes and memory addresses. That is what makes it fast, and it is also what makes
it hard to use:

- **Addresses are baked in.** Every input must live in a tensor that stays at the same address, and new values are
  copied into it before each replay. The outputs appear in the same tensors every time.
- **Sizes are baked in.** A graph recorded for 4 users can only run 4 users.
- **No questions to the GPU inside.** Anything that waits for a GPU value (`.item()`, a Python `if` on a GPU number)
  can't be recorded.

**The design** (`Transformer._decode_step` and `DecodeGraphs` in `engine/model.py`):

1. **One decode function on static buffers.** Everything a step needs arrives in one int32 buffer on the GPU: the
   tokens, their positions, the block and slot each user writes its new key and value to, each user's length, and the
   block tables. The function runs embedding → 28 layers (attention with Chapter 18's kernel) → final norm → lm_head,
   and leaves the logits in an output tensor. The eager path and the graph run *the same function*, so they can't
   drift apart.
2. **Batch sizes 1, 2, 4, 8, 16, 32 and 64**, each recorded the first time it's needed. A batch of 5 runs the graph
   for 8. The 3 padding rows have to write their keys and values somewhere, so they all use one **spare KV block**
   reserved from the pool, and nothing a real user owns is touched. Block tables are padded to the model's maximum
   length (256 blocks for 4,096 positions). The attention kernel reads only as many blocks as each user's length, so
   the padding costs nothing.
3. **One copy in, one copy out.** The host fills a pinned buffer and copies it to the GPU in one transfer; the logits
   come back in one transfer.
4. **What stays eager:** prompts, batches that mix prompt chunks with decode rows, and speculative checks (more than
   one token per user). Their shapes change every time.

**The checks came first, and the first ones were free.** On the laptop, with no GPU, the same static-buffer function
runs eagerly, and the attention kernel runs in Triton's interpreter. That tests everything except the recording
itself: the padding, the spare block, users crossing a block boundary. SmolLM2-135M in float32, 1, 3 and 5 users
(padded to 1, 4 and 8), against the eager kernel path and against per-user PyTorch: the same tokens, max logit
difference ≤ 5.5e-5, bar 1e-3.

On the L4, graph against eager from the same caches, 16 steps:

| users | float32 max \|logit diff\| | bf16 max \|logit diff\| | same tokens |
|---|---|---|---|
| 1 | 0.0 | 0.0 | 16/16 |
| 4 | 0.0 | 0.0 | 64/64 |
| 16 | 0.0 | 0.0 | 256/256 |
| 64 | 0.0 | 0.0 | 1,024/1,024 |

Bit-identical in both precisions, as expected: the same kernels on the same data give the same bits. Any difference
would have meant some input wasn't being refreshed between replays. These batch sizes are all recorded sizes, so
padding was checked on the GPU only in the next step (3 → 4 and 5 → 8 users: same tokens, ≤ 4.4e-5).

**Speed** (bf16, 128-token prompt, 64 steps, best of 3):

| users | Chapter 18 (no graphs) | with graphs | gain | prediction |
|---|---|---|---|---|
| 1 | 33.6 | **65.3** | 1.94× | 70–90: missed (just) |
| 4 | 128.8 | **243.0** | 1.89× | |
| 16 | 473.6 | **826.7** | 1.75× | ≥ 900: missed |
| 64 | 1,343.7 | **1,786.8** | 1.33× | first measurement |

Almost 2× for one user. The prediction assumed that once launches were gone, the GPU's own work would be close to the
10.3 ms floor. It isn't. One user's step now takes 15.02 ms, and **14.82 ms of that is the replay itself**, pure GPU
work; the copies and Python take 0.21 ms. The CPU is no longer the limit. The step runs at 69% of the bandwidth
floor, and the question became where the other ~4.5 ms go.

## 19.3 A profile: where 15 ms go

There were two possible next steps, and they were different work:
- **fuse the small kernels** (norms, RoPE, KV writes, additions);
- **write faster matrix-vector products** than cuBLAS's.

Choosing by guess would have been easy. Chapter 13's lesson was to measure first.

`gpu/profile_step.py` runs one user's step under PyTorch's profiler, groups every kernel into *matmuls*, *attention*
or *small ops*, and compares the sum of kernel times with the step's time. The difference is the GPU sitting idle.

**Prediction:** ~1,100 kernels per step; matmuls 11–12.5 ms (75–85%); small ops 2–3.5 ms; attention < 0.5 ms; idle
< 0.5 ms. So: fuse first (2–3 ms to win), matmuls second (1–2 ms).

**Result,** one step of 14.68 ms:

| kind | kernels per step | ms per step | share | prediction |
|---|---|---|---|---|
| matmuls (cuBLAS matrix-vector) | 113 (4 per layer × 28 + lm_head) | **12.37** | 84% | 11–12.5 ✓ |
| small ops | 1,078 | **1.94** | 13% | 2–3.5 (a bit lower) |
| attention kernel | 28 | **0.24** | 2% | < 0.5 ✓ |
| GPU idle inside the graph | – | **0.13** | 1% | < 0.5 ✓ |

The kernels add up to 14.55 ms; with 0.13 ms idle that is the replay time. The profile **adds up**, which was the one
bar set for it (within 5%). The same step without a graph took 31.1 ms, so launching alone had cost 16 ms.

**The small ops**, largest first: 224 float multiplies (0.58 ms, from RoPE and rms_norm), 174 copies and casts to and
from float32 (0.28), 225 additions (0.27), 56 KV writes (0.16), 57 means inside rms_norm (0.16), 56 concatenations in
RoPE (0.10), and rsqrt, pow and SiLU. On average **1.8 µs per kernel**. None of them is slow; there are just a
thousand of them.

**The matmuls** read 3.087 GB, which takes 10.29 ms at 300 GB/s. They take 12.37 ms, so cuBLAS runs at **83% of
peak** and loses about 2.1 ms.

So the prediction was right about matmuls and idle time, and the profile changed the plan anyway: the two fixes are
worth about the same. Matmuls are ~2.1 ms above the floor, and small ops cost 1.9 ms in all. Fusing is the safer
choice: the same Triton setup as Chapter 18, and an exact reference to test against. A matrix-vector kernel has to
beat cuBLAS's 83%, and a very good one reaches about 90%.

One measurement didn't hold up: each matrix timed alone. `w_down` with 16 rows "reached" **435 GB/s**, above the
memory's 300. A matrix smaller than the L4's 48 MB **L2 cache**, timed in a loop, is read from the cache after the
first pass. In the real step it can't be: 3 GB pass through per step, 60 times the cache. Section 19.5 had to fix that
before it could compare anything.

> **Lesson:** a profile should add up. Kernel time plus idle time should equal the step's time; if it doesn't, you
> don't know where the time goes yet.

## 19.4 Fusing the small ops

There are ~38 small kernels per layer because every PyTorch operation is its own kernel: `rms_norm` alone is about 7
(cast, pow, mean, add, rsqrt, multiply, cast, multiply), RoPE about 8 per tensor. Three Triton kernels
(`engine/gpu_fused.py`) replace them in the graph's decode step:

1. **`add_rms_norm`:** the residual addition, then rms_norm × weight, one program per row. The addition after
   attention is fused into the MLP's norm, and the addition after the MLP into the next layer's attention norm (or the
   final norm).
2. **`rope_kv_write`:** reads the q/k/v projection output, rotates the query heads (written out for attention) and the
   key heads, and writes the rotated keys and the values straight into their KV-pool slots. One program per (row,
   head). It replaces ~16 RoPE kernels and the 2 indexed writes.
3. **`silu_mul`:** SiLU(gate) × up from the gate+up output.

The kernels round where PyTorch rounds: to bf16 after the normalisation and again after × weight, as the unfused
code did. That was the point of the bar: float32 within ~1e-6, bf16 at most one bf16 step on under 1% of values.

**Each kernel against its PyTorch ops:** float32 ≤ 7.6e-6, and **bf16 bit-identical** for all three, 0% of values
different. KV writes land in exactly the right block and slot, and nothing else in the pool changes.

**The whole model** is a different story:

| users | float32 max \|logit diff\| | float32 tokens | bf16 max \|logit diff\| | bf16 tokens |
|---|---|---|---|---|
| 1 | 1.1e-5 | 16/16 | 0.22 | 16/16 |
| 4 | 1.4e-5 | 64/64 | 0.19 | 64/64 |
| 16 | 4.1e-5 | 256/256 | 0.28 | 253/256 |
| 64 | 7.8e-5 | 1,024/1,024 | 0.34 | 1,021/1,024 |

float32 is far inside the bar. bf16 is not bit-identical over the whole model, although each kernel is on its own.
The norm's sum is added up in a different order, which gives a ~1e-7 difference. Now and then that tips a bf16 rounding
the other way, and 28 layers carry it to the logits. That is the size of bf16's own noise: Chapter 18 measured 0.375
between a batched and a single run of the *same* bf16 code. The 6 tokens that differed were near-ties.

**The profile after fusing:** kernels per step 1,220 → **261**. Small ops 1.94 → **0.18 ms**; one `add_rms_norm`
takes 1.6 µs. The step went from 14.68 to **12.92 ms**, and the unchanged matmuls are now **96%** of it.

**Speed** (bf16, both measured in the same run):

| users | before fusing | fused | gain | prediction |
|---|---|---|---|---|
| 1 | 65.9 | **73.4** | 1.11× | 74–76: missed (just) |
| 4 | 244.6 | **274.9** | 1.12× | |
| 16 | 830.2 | **940.1** | 1.13× | 880–920: beaten |
| 64 | 1,587.8 | **1,660.9** | 1.05× | 1,850–1,950: missed |

The kernel count, the small-op time and the step's GPU time all came out *better* than predicted. Two speed numbers
still missed, and each taught something:

- **One user, 73.4 instead of 74–76.** The timed loop also pays ~0.7 ms per step on the host: filling and copying the
  inputs, the logits back to the CPU, an argmax in Python. 12.92 ms of GPU work shows up as 13.6 ms.
- **64 users.** The prediction was built on the previous step's 1,787 tok/s. In this run the same code measured
  1,588, 11% less, on a different L4 or at different clocks. The gain over the baseline measured *in the same run*
  (+4.6%) was inside the predicted range.

> **Lesson:** a rented GPU isn't the same GPU twice. Measure the baseline in the same run, every time, and predict a
> gain, not an absolute number.

## 19.5 Our own matrix-vector kernel

After fusing, 12.37 of the 12.92 ms are the 113 matrix-vector products from cuBLAS, at 83% of the bandwidth. There
was a second reason to write our own: cuBLAS has no 4-bit matrix-vector product, and Chapter 20's 4-bit kernel would
be this kernel with unpacking added.

**Measure fairly first.** Section 19.3's per-matrix times were inflated by the L2 cache. The fair version cycles
through enough copies of each weight to overflow the 48 MB cache several times, so every read comes from memory, as
in the real step.

**The kernel** (`engine/gpu_gemv.py`): one Triton program per block of output rows. It walks the row in chunks,
multiplies by x in float32 and adds up. For q/k/v the bias is added in the same kernel. Weights are loaded with an
"evict first" hint, because nothing reads them again in this step. Block sizes and the number of warps are
**autotuned** per shape (16 configurations, timed by Triton with the L2 flushed) during the graph's warm-up, never
inside a recording.

**Exactness** (`tests/test_gemv.py`, 9 shapes including lm_head and odd sizes): in bf16 our error equals cuBLAS's to
the digit on every shape, because both are dominated by the final rounding to bf16. In float32 ours is 2.7e-7 to
7.1e-7, all under the 1e-5 bar.

**Speed per shape** (bf16, one row, weights from memory):

| matrix | MB | cuBLAS in a graph | ours in a graph | ours, launched one by one from Python |
|---|---|---|---|---|
| q/k/v + bias | 6.3 | 26.7 µs (78.7%) | **25.7 µs (81.6%)** | 78.5 µs |
| o | 4.7 | 20.5 µs (76.8%) | **19.8 µs (79.6%)** | 78.3 µs |
| gate+up | 55.1 | **203 µs (90.2%)** | 212 µs (86.8%) | 198 µs |
| down | 27.5 | **101 µs (91.3%)** | 109 µs (84.5%) | 101 µs |
| lm_head | 466.7 | **1,769 µs (87.9%)** | 1,778 µs (87.5%) | 1,717 µs |

The last column is a **measuring mistake, found and fixed.** The first run timed each call launched from Python, and
ours "lost" badly on the small matrices: 27% of the bandwidth against cuBLAS's 77% on q/k/v. Triton's Python launcher
costs ~70 µs per call, more than the whole kernel takes on a small matrix. Inside a CUDA graph, which is how the
decode step runs, that launcher doesn't exist. Timed in a graph, ours wins on the small matrices and cuBLAS wins on
the three big ones.

**Then the step itself** (bf16, one user, the same run):

| variant | tok/s | step (graph replay) | matmuls in the step |
|---|---|---|---|
| cuBLAS everywhere | 73.4 | 12.93 ms | 12.36 ms |
| **ours everywhere** | **75.9** (+3.4%) | **12.44 ms** | **12.00 ms** |
| ours only where it won alone (q/k/v, o) | 73.9 | – | – |

This was the surprise. Alone, cuBLAS is faster on the three big matrices. In the step, **ours everywhere** is the
fastest variant, and the obvious "best of both" mix is barely better than all-cuBLAS. Ours takes the same 12.0 ms in
the step as the sum of its times alone. cuBLAS takes 12.36 ms in the step but only 11.60 ms alone. Why cuBLAS loses
0.77 ms between other kernels isn't explained yet. A likely cause is that its kernels overlap when run back to back
and lose that overlap when other kernels sit between them. The decision went by the measurement that matters, the
step: our kernel for every matrix of a one-user step. Several users keep cuBLAS, whose matrix-matrix kernels are
already near the bandwidth.

**Against the prediction:** missed. 88–92% predicted on the big matrices, 85–87% achieved. 77–80 tok/s predicted,
75.9 achieved. The prediction assumed cuBLAS at the 83% it showed inside the step; alone it reaches 90–91%.

> **Lesson:** time a kernel the way it will run (in a graph, reading from memory), and let the whole step decide.
> A kernel that is faster alone can be slower in context.

## 19.6 Where one user stands

| | one user, bf16 | step |
|---|---|---|
| Chapter 18 (no graphs) | 33.6 tok/s | ~30 ms |
| CUDA graphs | 65.3 | 15.02 ms |
| fused small ops | 73.4 | 12.92 ms |
| our matrix-vector kernel | **75.9** | **12.44 ms** |

The step is now 12.44 ms against a 10.29 ms floor. Matmuls are 12.0 ms of it, at ~87% of the bandwidth; everything
else together is under 0.6 ms. A better matrix-vector kernel could save at most ~1 ms more. The weights are the step,
and the only big lever left is **fewer bytes per weight**: 4-bit weights read a quarter of what bf16 reads.

**Cost** (Modal's figures; each session ended with `gpu/end_session.sh`):

| | GPU runs | cost | month so far |
|---|---|---|---|
| Step 57: CUDA graphs | 1 run, 132 s | ≤ $0.04 | $0.20 |
| Step 58: profile, padding checks | 1 run, 78 s | ≤ $0.023 | ~$0.20 |
| Step 59: fused ops | 1 run, 156 s | ≤ $0.046 | $0.30 |
| Step 60: matrix-vector kernel | 2 runs, 226 + 96 s | ≤ $0.094 | $0.38 |

## Summary

- One user's decode was launch-bound at 33 tok/s. A CUDA graph records the whole step once and replays it with one
  launch: 65.3 tok/s, bit-identical to the eager path, with padding to the recorded batch sizes and a spare KV block
  for padding rows.
- A profile that adds up (kernel time + idle = step time) showed matmuls at 84% of the step and 1,078 small kernels
  at 13%, each only 1.8 µs. Both fixes were worth about the same.
- Three fused Triton kernels (add + rms_norm, RoPE + KV writes, SiLU × up) cut the kernels per step from 1,220 to 261
  and the small ops from 1.94 to 0.18 ms: 73.4 tok/s. Each kernel is bit-identical to PyTorch in bf16; the whole
  model is not, because the order of additions changes, which is bf16's normal noise.
- Our matrix-vector kernel loses to cuBLAS on big matrices alone but wins in the real step: 75.9 tok/s. A first
  measurement was wrong because it included Triton's Python launcher; inside a graph that launcher isn't there.
- Rented GPUs vary between runs (−11% once), so every comparison is measured within one run.
- The step is now 96% reading weights at ~87% of the bandwidth. Only fewer bytes help from here.

**Next:** Chapter 20 puts the weights in 4 bits, which takes a quantizer good enough to pass a quality bar, a kernel
for one user, and one for many.
