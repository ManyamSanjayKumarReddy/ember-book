---
title: "Our own CUDA kernel, and long contexts"
summary: Engine Steps 81–83. A Marlin-style 4-bit matrix kernel written by hand in CUDA (tensor core instructions, weights pre-shuffled into the order the hardware wants, scales applied in float32), checked against a NumPy model of the hardware's register map before it ever ran. Two bugs the tests caught, one in the test and one in the kernel. 4-bit at 32 users +40%, at 128 users +14%. Then the real-code test's two gaps, measured before anything was changed. Decode attention became 2.8× faster for shared long contexts, while a pipelined prompt loop turned out slower. After two failed scoreboard runs, Ember was ahead of vLLM on real code in both precisions.
---

> **What you'll learn in this chapter**
>
> - Why a 4-bit matrix kernel for many rows had to be written in CUDA rather than Triton
> - How tensor core instructions are used by hand: `mma.sync`, `ldmatrix`, `cp.async`, and register fragments
> - Rearranging weights once at load time, so each thread loads its piece of the matrix with one wide load
> - Turning 4-bit integers into bf16 with two bit operations, and applying scales after the dot in float32
> - Checking a GPU kernel's data layout on a laptop with no GPU
> - Why adding partial sums with atomics makes results change between runs, and the fixed-order alternative
> - Measuring a gap before deciding what to change, and dropping a change the numbers did not support
> - Why a benchmark can fail for reasons that have nothing to do with the engine being measured

> **Key concepts**
>
> - **`mma.sync.m16n8k16`:** one warp (32 threads) multiplies a 16×16 tile by a 16×8 tile on the tensor cores and adds
>   the result into a 16×8 tile of float32 sums.
> - **Fragment:** the fixed piece of a tile that each thread of the warp holds in its registers. The PTX manual gives
>   the map; a mistake in it gives wrong numbers, not an error.
> - **`ldmatrix`:** loads 8×8 tiles from shared memory straight into fragment order.
> - **`cp.async` and pipeline stages:** copies from global to shared memory that the thread does not wait for, so the
>   copy of chunk c+2 runs while chunk c is computed.
> - **Pre-shuffled weight layout:** weights rearranged once, at load time, into fragment order (Chapter 22's tinygemm
>   used PyTorch's; this chapter writes its own).
> - **Scale after the dot:** multiply by the raw 4-bit integers, then apply each group's scale and offset to the
>   partial sum.
> - **Split-K:** one output tile's sum split over several programs along K, then the parts added.
> - **Deterministic reduction:** adding partial sums in a fixed order, so the same input always gives the same bits.
> - **FlashDecoding (split over positions):** one user's attention over a long context split into shares that run in
>   parallel, then merged.

This chapter covers engine Steps 81–83, one day on the L4. Chapter 22 ended with the two largest gaps against vLLM:
- 4-bit at many users (32 users 2,246 against vLLM's 3,496 tok/s, 128 users 3,258 against 5,388);
- the real-code test (797 against 985 tok/s in bf16), with both a slower step and a slower first token.

The work list was set the evening before:
1. the small loose ends;
2. a real Marlin-style kernel;
3. the real-code test's gaps.

The laptop run Chapter 17 still owes waited, because the laptop was busy. GPU time for these steps cost **\$1.74**;
the month so far is **\$10.22** of the \$20 cap, all paid by Modal credits.

## 23.1 Loose ends first (Step 81)

Four small things, each found during Chapter 22 and each worth fixing before new work piles on top:

- **Ship the tinygemm choices.** Chapter 22's last scoreboard timed tinygemm against our kernels for every 4-bit
  matrix and row count (40 choices). Those were not in the shipped settings file, so every fresh 4-bit server timed
  them again. Exporting them found a bug in the exporter. It replaced a GPU's whole section, which dropped one table
  that the source run had never met (3 entries). Now it merges table by table, and exporting the same run twice
  changes nothing.
- **Remove a knob that does nothing.** `EMBER_SWITCH_MS` was added to test whether Python's GIL caused the async
  slowdown (Chapter 22). It didn't; a hidden sync did. A setting that has no effect is still code to maintain, and it
  misleads the next reader.
- **Rename "S4 code" to "code".** In the vision (Chapter 26), S4 is a sleeping model waking up. One name for two
  things would confuse every later result. Old result files keep their names.
- **A compiler in the test image** (`g++`, `ninja`), which this chapter's CUDA kernel needs anyway.

Prediction: no speed change, and none was seen.

## 23.2 Why write a kernel in CUDA (Step 82)

Chapter 22's per-matrix table showed where 4-bit loses at many users. At 128 rows, Ember's best 4-bit path was
"unpack the whole matrix to bf16, then cuBLAS". That was *slower* than plain bf16, although 4-bit reads about 3.2×
fewer bytes:

| matrix, 128 rows | bf16 cuBLAS | best 4-bit path | lower bound (bytes) | lower bound (math) |
|---|---|---|---|---|
| gate+up (17,920 × 1,536) | 270 µs | 303 µs | ~50 µs | ~60 µs |
| lm_head (151,936 × 1,536) | 2,249 µs | 2,780 µs | ~490 µs | ~500 µs |

The bounds come from the L4's memory speed (300 GB/s) and its tensor core speed (~121 TFLOPS in bf16). Both paths
were several times slower than both bounds.

vLLM uses **Marlin**, a CUDA kernel built around one idea: the weights are stored in exactly the order in which the
tensor cores consume them, so each thread fetches its piece with one wide load and unpacks it in registers with a
few bit operations. Chapter 22 tried this idea through PyTorch's tinygemm and found it only paid off at 2–16 rows.
Triton could not do it: Triton chooses the register layout of a tile itself, so a kernel cannot say "this thread's
16 bytes are exactly its fragment".

There were two options: build vLLM's Marlin, or write our own with the same ideas. Every kernel Ember uses so far is
its own, and learning how these kernels work is the point of the project, so this step writes one: about 300 lines
of CUDA with inline PTX, the GPU's assembly-like instruction set (`engine/kernels/q4_marlin.cu`).

## 23.3 The design: tensor core instructions by hand

The product is y = x · Wᵀ, with W in Ember's 4-bit format: groups of 32 values along K, each value q·s + m with an
fp16 scale s and offset m per group.

**One instruction, one warp.** `mma.sync.m16n8k16` multiplies a 16×16 tile of x by a 16×8 tile of W and adds into a
16×8 tile of float32 sums. All 32 threads of the warp execute it together, and no thread holds a whole tile. Each
holds a *fragment*. For W's tile, thread t holds 4 values: column t/4, at rows 2·(t%4), +1, +8 and +9. The PTX manual
gives this map. Getting it wrong gives no error, just wrong numbers.

**The weights, rearranged once at load time.** For every slice of 32 output columns and every group of 32 k values,
the 32 threads of a warp each get 16 bytes (4 words). Word j is the thread's piece of column tile j. Its 8 nibbles are
the thread's values for both 16-row halves of the group, in an order chosen so that one expression unpacks them:

```
((w >> 4i) & 0x000F000F) | 0x43004300   →   two bf16 values, 128 + q, ready for fragment register i
```

`0x4300` is the bf16 number 128. Its last mantissa bits are zero, so ORing a nibble q into them gives exactly
128 + q. One subtraction of 128 (exact in bf16) leaves q itself. So the tensor cores multiply x by the raw integers q,
with no int-to-float instruction at all. Chapter 22 tried the same trick in Triton and lost the gain in layout
conversions. Here each thread already holds the right values.

**Scales after the dot, in float32.** A group of 32 is two `mma` instructions. Their result goes into a temporary
fragment, and then:

```
acc += s · tmp + m · Σx        (Σx: each row's sum of x over the group)
```

with s and m the original fp16 values, applied in float32. The products x·q are exact, so this should be *more*
precise than either earlier path: tinygemm stores its scales in bf16, and our unpack path builds bf16 weights. Σx is
computed once per call, as one small PyTorch operation.

**Tiling and the pipeline.** A block of 4 warps covers 64 or 128 output columns and 16–128 rows. It walks K in chunks
of 64 or 128. `cp.async` copies each chunk to shared memory: activations, shuffled weights, scales and row sums. The
copies run 2–4 chunks ahead of the arithmetic, and `cp.async.wait_group` waits only for the oldest one. `ldmatrix`
moves the activations into registers. Each row in shared memory is padded by 16 bytes, so the 32 threads never hit
the same memory bank.

**Split-K for narrow matrices.** w_down and wo have only 1,536 output columns: 12 blocks of 128, on a GPU with 58
SMs. Split-K gives each block a share of K instead, and the parts are added afterwards.

**Which configuration, and when.** Eight configurations (rows per block, columns per warp, pipeline stages, chunk
size) and two split counts are timed against whatever Ember chose before (tinygemm, our Triton kernel, or unpack +
cuBLAS). This happens once per matrix shape and row bucket, as Chapter 21's choices are, and the result is kept on
disk. Our kernel is used only where it wins.

**Building it.** PyTorch's extension loader compiles the `.cu` file with `nvcc` the first time it's needed, for the
GPU it runs on. Ember's PyTorch is built for CUDA 12.6, so the image gets nvcc 12.6 next to the CUDA 13.0 that
SGLang uses. Ember picks its own version and leaves SGLang's alone.

## 23.4 Checking the layout before any GPU runs

A layout bug in this kernel gives plausible-looking wrong numbers. GPU time costs money. So the first check ran on
the laptop, which has no GPU:

- `unshuffle_q` decodes the shuffled words back to nibbles. It is written from the PTX manual's fragment table, *not*
  by inverting the shuffle code. If both were written from the same misunderstanding, they would agree with each
  other and both be wrong.
- A **NumPy model of the kernel** does what each thread does: unpack its words with the bit trick, multiply as
  `mma` would, and scale after the dot. It covers every configuration with and without split-K, against a plain
  matrix product.
- A bug planted on purpose (the two halves of a fragment register swapped) is caught. A test that cannot fail checks
  nothing.

Getting the kernel onto the GPU took two fixes, neither of them in the kernel:
- **Modal's default base image had moved to Debian 13.** Its package manager rejects NVIDIA's repository key, which
  is signed with SHA1 ("not considered secure since 2026-02-01"). The build failed before any GPU started, so it cost
  nothing. The test image is now NVIDIA's own CUDA 12.6 development image.
- **The score image was rebuilding with vLLM and SGLang unpinned.** That would have pulled newer versions and
  quietly changed the baseline every earlier result was measured against. They are now pinned to vLLM 0.35.0 and
  SGLang 1.0.0.

## 23.5 Two bugs the tests found

On the L4 the kernel was right on its first run: every Qwen matrix shape, odd row counts (1, 17, 100, 257), with and
without bias, every configuration and split. The worst error was 2.6–3.5e-3 of the largest output, at or below the
unpack path's 2.8e-3 to 9.7e-3. That is as designed: exact products, scales in float32.

Two other checks failed, and both failures were useful.

**A test that never ran the kernel.** The model test compares logits with our kernel on and off. It reported a
difference of exactly **0.000**, which is too good to be true for two different bf16 paths. A call counter showed the
kernel had run 0 times. Prompt steps of up to 512 rows run as a recorded CUDA graph (Chapter 21). The "off" pass
recorded the graph, and the "on" pass only replayed it, so neither Python nor the choice of kernel ever ran again.
Fixed: each mode records its own graph, and the test fails if the kernel's counter stays at zero. Chapter 22's
tinygemm test had the same pattern and got the same fix.

> **Lesson:** a result of exactly zero difference between two things that should differ a little is a reason to ask
> "did it run at all?" before celebrating.

**A kernel whose answer changed between runs.** The next check compares a 256-row step run eagerly with the same step
replayed from a graph. With the kernel off, they matched exactly. With it on, the logits differed by up to **0.38**.
The cause was split-K. Each split added its partial sums into the output with float32 *atomic* adds, and the order in
which the splits arrive differs from run to run. Float addition is not associative, so the rounding changed. The
error is tiny per number, but large enough after 28 layers to move a logit by 0.38.

Fixed the way Marlin does it: each split writes to its own slice of a buffer, and the slices are added in a fixed
order (`out.sum(0)`). Graph and eager now agree to **0.000**, and the result no longer depends on timing.

**A better bar for the model.** The first model bar compared "on" with "off", which mostly measures the noise
between two bf16 paths. "On" missed it (1.047 against a bar of 1.0). The bar was replaced with a comparison against
the truth: a float32 run of the same 4-bit weights, mean |logit difference| over 128 sequences.

| path | mean \|logit diff\| vs float32 | same top token |
|---|---|---|
| before Step 82 | 0.1312 | 96.1% |
| **our kernel** | **0.1289** | 96.1% |

Slightly closer to float32, as the per-matrix errors predicted.

## 23.6 How fast it is

**Per matrix** (µs, from CUDA graph replays; "before" is Ember's timed choice before this step; the best of the 8
configurations):

| matrix | rows | bf16 | before | ours |
|---|---|---|---|---|
| gate+up 17,920 × 1,536 | 16 | 208 | 56 | **47** |
| | 32 | 243 | 120 | **56** |
| | 64 | 250 | 195 | **89** |
| | 128 | 270 | 304 | **165** |
| | 256 | 302 | 578 | **296** |
| lm_head 151,936 × 1,536 | 32 | 2,118 | 1,026 | **619** |
| | 64 | 2,151 | 2,060 | **794** |
| | 128 | 2,242 | 2,869 | **2,206** |
| | 256 | 3,120 | 5,819 | 4,321 |
| down 1,536 × 8,960 | 16 | 47 | 43 | **29** (split 16) |
| | 128 | 55 | 91 | 103 |

- **The big matrices are 1.7–2.6× faster at 32–64 rows** (gate+up at 32 rows: 120 → 56 µs; lm_head at 64 rows:
  2,060 → 794 µs), and 1.3–1.8× at 128.
- The speed bars were missed at 128 rows: gate+up 165 µs against a bar of 150, lm_head 2,206 µs against 1,400.
- The small matrices lose from 64–128 rows, and everything loses at 256 rows. The timed choice keeps the faster path
  for each matrix and row count, so nothing gets slower.

**Why lm_head stalls at 128 rows.** 2.2 ms for 60 GFLOP is about 27 TFLOPS, a quarter of the tensor cores' peak, and
the same per row as at 64 rows. Blocks of 64 rows read lm_head twice at 128 rows. The one configuration with 128 rows
per block gives each warp only 2 column tiles, so it reloads activations twice as often per `mma`. The fix is larger
tiles per warp, which need either fewer registers per tile or more warps per block. That is the kernel's next
version.

**End to end**, 4-bit S3 (Ember alone, 2 runs each):

| 4-bit, tok/s | 8 users | 32 users | 128 users |
|---|---|---|---|
| before | 1,390 | 2,272 | 3,241 |
| **with our kernel** | 1,370 | **3,265** (+44%) | **3,782** (+17%) |
| vLLM (Marlin) | 1,223 | 3,496 | 5,388 |

- 32 users: from 65% of vLLM to 93%, past the bar (≥ 2,800).
- 128 users: from 60% to 70%. The bar (≥ 4,000) was missed, for the reason the per-matrix table shows.
- 8 users unchanged: tinygemm still serves 2–16 rows.
- A bar from Chapter 22, "4-bit at least as fast as bf16 at 128 users", is finally met: 3,782 against 3,781.

The first start took 167 s: nvcc compiles the kernel and every 4-bit matrix is timed. The 27 timing choices are now
shipped with the engine. The compiled kernel is not yet in the Docker image, so a fresh container still compiles it
(§23.9).

## 23.7 The real-code test: measure the gaps first (Step 83)

On the real-code test (32 users, 4 repositories of ~6,000 tokens each, 8 users per repository) Ember in bf16 was
behind vLLM on both counts:
- the time per token was 31 ms against 26 ms;
- the first token came after 2.6 s against 2.1 s.

Chapter 22 had a guess for the first token: the shared contexts were prefilled in order. But since the wait at
admission, the 4 contexts' first requests share the same prompt steps, and their followers only prefill their own
few tokens. So this step measured before changing anything.

**Decode attention**, one layer, every combination of splits (1–16), blocks per loop step (1/2/4) and warps (2/4/8),
µs per call:

| case | before | best found | new rule |
|---|---|---|---|
| 32 users × 6,200 positions, 4 shared contexts (the real-code test) | 352 | 118 | **128** |
| 32 users × 6,200, each their own context | 778 | 767 | 778 |
| 8 users × 6,200, 4 shared | 89 | 36 | **36** |
| 128 users × 128 positions (S3) | 19.3 | 13.0 | **13.0** |
| 128 users × 2,048 | 1,097 | 1,025 | **1,025** |

- **The real-code shape: 352 → 128 µs per layer.** Chapter 21's kernel split long contexts into shares only for 1–16
  users. At 32 users it ran 64 programs (32 users × 2 KV heads), each walking ~390 blocks alone. With 4 shares per
  user there are 256 programs.
- The shared contexts make this work. 8 users of a repository read the same KV blocks. Split into shares, they read
  them *at the same time*, so most reads come from the L2 cache. The kernel's apparent speed, 1,719 GB/s, is above
  the L4's 300 GB/s of memory.
- **Unshared** long contexts are already at the memory's speed (~262 GB/s). No setting helps them.
- 2 warps instead of 4 helps short contexts at many rows (128 users: 19.3 → 13.0 µs).

The new rule aims for ~256 programs: 16 shares up to 8 rows, 4 at 32, 1 at 128, and 2 warps from 8 rows. It is
chosen from the batch size alone, because a CUDA graph records one choice per batch size. For every measured case it
is the best or within 3% of it, with one exception (32 users × 128 positions: 9.4 µs, where 6.8 was possible).

Prediction was "≥ 2× on the real-code shape": met (2.8×).

## 23.8 The first token: a hypothesis that was wrong

The real-code test's prompt steps, profiled (4 × 2,048 rows per step):

| step (positions) | time | matrix products | attention | small ops |
|---|---|---|---|---|
| 0 (0–2,048) | 545 ms | 341 | 68 | 82 |
| 1 (2,048–4,096) | 590 ms | 316 | 177 | 82 |
| 2 (4,096–6,144) | 701 ms | 313 | **287** | 81 |

The matrix products cost the same every step and run at ~79 TFLOPS, near cuBLAS's best on the L4. Attention grows
with the position, to 41% of the last step (prediction: ~40%). The three steps take 1.84 s, most of the 2.6 s
first-token wait.

**The hypothesis.** The prompt attention kernel walks positions in a `while` loop, and Triton does not *pipeline*
`while` loops: it doesn't load step b+1 while computing step b. It does pipeline a `for` loop. The `while` was only
there because Triton's interpreter, which runs the tests on the laptop, cannot run the `for` form. So the loop body
became one function, called from a `for` loop on the GPU and from the `while` in the interpreter, and every tile
shape was swept:

| setting (tile rows, positions per step, warps, loop) | from position 0 | from 4,096 |
|---|---|---|
| **16, 64, 8, while (the existing one)** | **1.74 ms** | **8.32 ms** |
| 32, 64, 8, for (2 stages) | 1.98 | 8.89 |
| 16, 128, 8, while | 2.00 | 9.45 |
| 16, 64, 8, for (2 stages) | 2.23 | 10.37 |

**The pipelined loop was slower in every setting.** In float32 it also needed more shared memory than the L4 has
(114,944 bytes against 101,376), which the attention test found. The hypothesis was wrong, and the `for` option was
removed again. The function stayed, since it makes the code shorter.

The existing kernel runs at about 31 TFLOPS, a quarter of the tensor cores' peak. Getting more takes a different
design (FlashAttention-2's: each program keeps a K/V tile in shared memory for more query rows), and that is a step
of its own, not a setting. So the first-token gap stays for now.

## 23.9 The scoreboard: two failures, then the result

The full scoreboard (vLLM and Ember, bf16 and 4-bit, S1–S3 and the real-code test) failed twice before it produced a
number. Neither failure was in what was being measured.

**First try: vLLM would not start.** Its log ended with `curand.h: No such file or directory`. FlashInfer, a library
under vLLM, compiles its sampling kernel at start-up. The score image had been rebuilt today (for nvcc), so its
packages were downloaded again, and this build now needed a CUDA header that wasn't installed. Ember never ran,
because vLLM goes first in each round. Fixed by installing the header. Each run also records FlashInfer's version now,
so a silent change shows up in the results.

**Second try: Ember ran out of memory in 4-bit.** The bf16 round finished, then Ember's 4-bit warm-up crashed. Before
our kernel can use lm_head, its weights are rearranged into fragment order. That step made a 64-bit working copy of
the whole matrix, 151,936 × 1,536 values, or **1.74 GiB**. It happened after the KV pool had claimed the GPU's
memory, and only 0.9 GiB was free. The earlier 4-bit runs (§23.6) had got through with a slightly different memory margin, by luck.
Fixed: the rearranging now works 2,048 rows at a time. The output is the same, checked on the laptop, and the extra
memory is a few megabytes.

> **Lesson:** a one-time step at start-up needs a memory budget too. The KV pool is sized from what's free, so
> anything allocated after it has only the leftovers.

**The result**, against Chapter 22's scoreboard (real-code test: 32 users, 4 shared ~6,000-token contexts):

| bf16 | Ember before | **Ember now** | vLLM |
|---|---|---|---|
| real code, tok/s | 797 | **1,036** (+30%) | 996 |
| real code, p95 time per token | 30.7 ms | **21.7 ms** | 26.0 ms |
| real code, median first token | 2.59 s | 2.53 s | **2.04 s** |
| S3 1 / 8 / 32 / 128 users, tok/s | 80 / 582 / 1,823 / 3,781 | 80 / 584 / 1,819 / 3,829 | 74 / 565 / 1,852 / 4,414 |

| 4-bit | Ember before | **Ember now** | vLLM |
|---|---|---|---|
| real code, tok/s | 876 | **1,315** (+50%) | 1,299 |
| real code, p95 time per token | 27.0 ms | **14.9 ms** | 18.7 ms |
| real code, median first token | 2.64 s | 2.62 s | **2.04 s** |
| S3 1 / 8 users | 199 / 1,391 | 197 / 1,366 | 164 / 1,214 |
| S3 32 users | 2,246 | **3,155** (+40%) | 3,431 |
| S3 128 users | 3,258 | **3,711** (+14%) | 5,297 |

- **On real code Ember is now ahead of vLLM in both precisions**, in tokens per second and in time per token.
- The first token is still ~0.5 s behind, as §23.8 explained.
- S3 in bf16 did not move (within ±1%), so the new attention rule costs short contexts nothing.
- 4-bit at 32 users is at 92% of vLLM (was 64%). 128 users is at 70%, the largest gap left.
- The scoreboard agrees with Step 82's own measurement (+44% / +17% there, +40% / +14% here).
- Ember's 4-bit start took 128 s against 36 s in bf16, because nvcc compiles the kernel in every fresh container.
  Building it into the Docker image is next.

**Cost** (Modal's figures; the session ended with `gpu/end_session.sh`, no volumes, every app stopped):

| | cost | month so far |
|---|---|---|
| Steps 81–83 (kernel tests and sweeps, attention sweeps, three scoreboard runs) | \$1.74 | **\$10.22** |

## Summary

- Small loose ends first: the tinygemm choices shipped (and an exporter bug fixed), a knob that did nothing removed,
  "S4 code" renamed so S4 means one thing.
- Our own Marlin-style kernel in CUDA: weights rearranged once into the tensor cores' fragment order, nibbles turned
  into bf16 with two bit operations, scales applied after the dot in float32, a `cp.async` pipeline, split-K for
  narrow matrices.
- The layout was checked on the laptop with a NumPy model written from the PTX manual. On the L4 the kernel was right
  on its first run, and slightly more precise than before.
- The tests found a test that never ran the kernel (a replayed CUDA graph) and a kernel whose answer changed between
  runs (atomic adds). The fix was a fixed-order sum.
- Big matrices 1.7–2.6× faster at 32–64 rows, 1.3–1.8× at 128. 4-bit S3: 32 users +40%, 128 users +14%.
- The real-code test's gaps were measured before changing anything. Splitting decode attention for many users made
  shared long contexts 2.8× faster. A pipelined prompt loop was slower and was removed.
- After two scoreboard failures (a missing header in vLLM's image, a 1.74 GiB start-up copy), Ember beats vLLM on
  real code in bf16 (1,036 vs 996 tok/s) and in 4-bit (1,315 vs 1,299). The first token is still 0.5 s behind.

**Next:** Chapter 24 takes on the first three of these; Chapter 26 is the plan they all belong to:
- the compiled kernel built into the Docker image;
- 4-bit at 128 users: larger tiles per warp;
- a FlashAttention-2-style prompt kernel for the first token on long contexts;
- then Stage 10: sleep and wake.
