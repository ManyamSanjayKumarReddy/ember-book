---
title: "4-bit weights on the GPU"
summary: A quarter of the bytes for twice the speed. A 4-bit format and kernel that worked the first time and a quality bar that failed at +11.8%, a better quantizer that passed at +4.7% while GPTQ overfit, a tensor-core kernel slower than bf16 until a profile found the unpacking, matrices that unpack for free when they fit in the cache, the output layer in 4 bits, and a file that loads in a second. One user 174 tokens per second, 2.3× bf16, and faster than bf16 for every number of users.
---

> **What you'll learn in this chapter**
>
> - A simple 4-bit format for the GPU (groups, a scale and a minimum) and the kernel that reads it
> - Why the quantizer (how the 4-bit numbers are chosen) matters as much as the number of bits
> - Calibration text, weighting errors by the inputs, and how GPTQ can overfit
> - When a 4-bit matmul is limited by unpacking, not by memory or by math
> - Unpacking once into a scratch buffer and calling the library, and why the L2 cache decides when that pays
> - Tied embeddings, and quantizing the output layer
> - Saving quantized weights to a file so the work is done once

> **Key concepts**
>
> - **Group-wise quantization (scale and minimum):** each group of 32 weights stores 4-bit integers q from 0 to 15,
>   plus its own scale s and minimum m: w ≈ q·s + m.
> - **Perplexity:** how surprised the model is by real text (Chapter 6). The quality bar for every format in this book.
> - **Calibration data:** a few thousand tokens run through the model to measure the inputs of every matrix. Never the
>   evaluation text.
> - **Activation-aware rounding:** weights that multiply large inputs are rounded more carefully.
> - **GPTQ:** quantizes a matrix column by column, pushing each column's rounding error onto the columns not yet done.
> - **Tensor cores, `tl.dot`:** units in each SM that multiply small matrices in one instruction. Several rows of input
>   can use them; one row can't.
> - **Unpack once, then a library matmul:** for many rows, rebuild the matrix in bf16 once and let cuBLAS do the math.
> - **Tied embeddings:** one matrix used both as the embedding and as the output layer (lm_head).
> - **Quantized checkpoint file:** quantized weights saved once, with a note of how and for which model they were made.

This chapter covers engine Steps 61–66 and 64c. Chapter 19 ended with one user's step at 12.44 ms, 96% of it reading
3.09 GB of bf16 weights. At 4 bits plus scales, the same weights are about a third of the bytes. Getting there took
two failed bars, one wrong prediction about which quantizer would win, and a kernel that was slower than bf16 for
several users until a profile showed why. GPU time for these seven steps cost about **$1.76**; the whole GPU part so
far, **$2.14** of the $20 cap.

## 20.1 The format and the kernel for one user

The format (`engine/gpu_q4.py`) is made from the original weights when the model loads:

- each row of a weight matrix is cut into **groups of 32 weights**;
- each weight becomes a 4-bit integer q from 0 to 15, and each group stores an fp16 **scale** s and an fp16
  **minimum** m, so w ≈ q·s + m;
- two q per byte: the even position in the low 4 bits (nibble), the odd one in the high nibble.

That is 4 bits per weight plus 32 bits per 32 weights for s and m: **5 bits per weight**, about llama.cpp's Q4_1. The
attention and MLP matrices are converted. The embedding stays bf16, because a lookup reads only one row per token. The
output layer (lm_head) also stays bf16 for now (Section 20.7).

The kernel is Chapter 19's matrix-vector loop reading packed bytes. Per tile it unpacks both nibbles, multiplies by
the even and odd elements of x, sums each group, and adds per group

$$s \cdot \sum_i q_i x_i \;+\; m \cdot \sum_i x_i,$$

which is exactly the dot product with the dequantized weights, with two multiply-adds per weight instead of four. It
never rebuilds a weight.

**Kernel results,** per shape, in a CUDA graph, weights from memory, bf16 activations:

| matrix | bf16 kernel | 4-bit kernel | speed-up | of 300 GB/s |
|---|---|---|---|---|
| q/k/v | 25.7 µs | 8.4 µs | 3.1× | 78% |
| o | 19.8 µs | 6.7 µs | 2.9× | 73% |
| gate+up | 215.6 µs | 58.2 µs | 3.7× | 98.5% |
| down | 108.6 µs | 34.4 µs | 3.2× | 83% |
| lm_head (test only) | 1,921 µs | 582 µs | 3.3× | 84% |

The prediction was 65–80% of the bandwidth, on the assumption that unpacking would cost arithmetic. It came out at
73–98%, better than the bf16 kernel. Exactness passed: float32 within 1.1e-6 relative, bf16 below cuBLAS's own error
on the same dequantized weights.

**One user went from 76.1 to 146.9 tokens per second** (1.93×), inside the predicted 130–165. The step is 6.13 ms:
4-bit matmuls 3.69 ms, and the bf16 lm_head 1.77 ms, now 29% of the step. Several users were 10× *slower* than bf16
(4 users: 23.6 against 277), as expected at this stage: with more than one row, the code rebuilt every matrix in bf16
and called cuBLAS. That was a placeholder for Sections 20.4–20.6.

## 20.2 A quality bar that failed

Speed means nothing if the model gets worse, so the first check was perplexity. It used the same eval text and
method as Chapter 12: 8,191 tokens, float32 activations. The bar was set before the run: **≤ +8%**. For reference, the
official GGUF Q4_K_M file had cost +5.9% (Chapter 12).

| weights | perplexity | vs original | prediction |
|---|---|---|---|
| original | 11.720 | — (Chapter 12's number exactly) | |
| 4-bit, groups of 32, lm_head bf16 | 13.105 | **+11.8%** | +6–8% |
| groups of 64 | 13.405 | +14.4% | +8–10% |
| groups of 128 | 13.737 | +17.2% | +10–14% |
| groups of 32, lm_head 4-bit too | 13.677 | +16.7% | |

**Failed**, and by a lot: twice Q4_K_M's loss at about the same size. Q4_K_M differs in three ways. It searches for
each group's best scale and minimum instead of taking max − min. It keeps the most sensitive matrices in 6 bits. And
Chapter 12 had found the file's weights rescaled AWQ-style: the rounding error that matters is the one measured after
the norm in front of the matrix, which scales some input columns far more than others.

So 4-bit stayed **opt-in**: a method you could call, not the default. The kernel didn't need to change, only *how q, s
and m are chosen*. That happens once, when the weights are converted.

> **Lesson:** the quantizer matters as much as the bits. The same 5 bits per weight can cost +11.8% or +4.7%.

## 20.3 A better quantizer, and GPTQ overfitting

Four ways to choose q, s and m, each adding one idea, all measured in one run (`engine/quantize4.py`):

1. **Search:** for each group, try a few ranges narrower than max − min (clipping the extremes). For each range,
   alternate between rounding q and fitting the best s and m for those q (a closed-form least-squares fit). Keep the
   lowest error. llama.cpp's Q4_K does a search like this.
2. **Weighted search:** the error that matters is in x·W, not in W. A weight that multiplies large inputs must be
   rounded more carefully, so each column's error is weighted by the mean square of its input. Those inputs are
   measured once on **calibration text**: the project's own docs, ~16,000 tokens, never the eval text.
3. **GPTQ** (Frantar et al., 2022, what "GPTQ" files on Hugging Face use): quantize a matrix column by column, and push
   each column's rounding error onto the columns not yet quantized, in the way that best cancels it for the
   calibration inputs. It needs each matrix's full input statistics xᵀx and their inverse.
4. **GPTQ with the weighted search** for each group's s and m.

**First prediction:** GPTQ wins at +5.5–7.5%, the weighted search third.

**The laptop changed that before any GPU time was spent.** On SmolLM2-135M, free on the CPU: weighted search +4.0%,
GPTQ **+33%**. That isn't a bug. Matrix by matrix, GPTQ had the *lowest* output error on the calibration inputs, up to
8× below plain rounding, and a 3–10× *higher* error on held-out text, often worse than plain rounding. It
**overfits** the calibration text. With more text and stronger damping it improved but never beat the weighted
search, which scores the same on both texts. The weighted search uses only the size of each input, which is hard to
overfit. GPTQ needs calibration text like what the model will read, and technical Markdown isn't like the eval prose.
The prediction was revised **before** the GPU run: the weighted search wins, at +6–8%.

**On the L4** (every variant 0.82 GB of layer weights, 5 bits per weight):

| quantizer | perplexity | vs original | conversion time |
|---|---|---|---|
| plain rounding (20.2) | 13.105 | +11.8% | 0.3 s |
| search | 12.660 | +8.0% | 17 s |
| **weighted search** | **12.268** | **+4.7%** | 15 s |
| GPTQ | 12.699 | +8.4% | 83 s |
| GPTQ + weighted search | 12.295 | +4.9% | 287 s |
| *GGUF Q4_K_M (Chapter 12), ~4.8 bits* | *12.406* | *+5.9%* | |

**Pass: the weighted search, +4.7%,** better than the official Q4_K_M file at about the same size, and it became the
default. Qwen's inputs explain why it wins: some columns are ~1,000× larger than the median (outlier features, and
rms_norm weights). Rounding *those* columns' weights carefully is most of the gain. It also keeps only one number per
input column (the mean square), not the full xᵀx.

One run failed first: GPTQ's full statistics (9.8 GB) plus a copy made while averaging didn't fit next to the model.
Averaging now happens in place. That cost about $0.02.

> **Lesson:** test a method on held-out data before trusting it. GPTQ was the best by its own measure and the worst
> where it counted.

## 20.4 Several users: the tensor cores, and a bad miss

A decode step for B users must read the 4-bit weights **once** for all B rows. `q4_matmul` is one Triton kernel for
x [M, K] × W4 → [M, N]:
- a program owns a tile of rows of x and a tile of rows of W;
- for each slice of K it loads the packed bytes, unpacks both nibbles and **interleaves** them back into k order,
  applies each group's s and m, rounds to bf16, and multiplies with **`tl.dot`**, which runs on the tensor cores;
- block sizes are autotuned per shape and per number of rows (rounded up to a power of two).

**Prediction:** a step for up to 16 users still reads ~1.29 GB, so it should cost about one user's 6.1 ms plus a
little: 4 users 450–600 tok/s, 16 users 1,500–2,100, both well above bf16.

| weights | 1 user | 4 users | 16 users | 64 users | 512-token prompt |
|---|---|---|---|---|---|
| bf16 | 75.4 | 270.7 | 907.8 | 1,618.6 | 55.4 ms |
| 4-bit, rebuild + cuBLAS (20.1) | 144.6 | 23.5 | 92.4 | – | 214.7 ms |
| **4-bit, `q4_matmul`** | **146.7** | **208.4** | **727.3** | **1,304.6** | **121.1 ms** |
| prediction | | 450–600 | 1,500–2,100 | ≥ 1,619 | ≤ 1.5× bf16 |

**Missed, badly.** It was 8–9× faster than the placeholder, but still **~20% slower than bf16** for several users, and a
prompt was 2.2× slower. Two timings pointed at the cause. One step for 4 users took 19.2 ms against one user's 6.8 ms,
and 16 users took only 22 ms. The tensor-core work grows 4× from 4 to 16 users, yet the time barely moved, so the time
was in something that doesn't depend on the number of users: the **unpacking of each tile**. Two suspects were the
re-interleaving (which shuffles registers) and loading a scale and minimum for *every weight* instead of once per
group. The bytes were not the problem: ~0.8 GB in 17 ms is 16% of the bandwidth.

Quality as served (bf16 activations): bf16 weights 11.727, 4-bit 12.297 (**+4.9%**).

One run hit Modal's 20-minute limit after its tests had passed. The tests autotuned every shape, group size, batch
size and precision, about 400 compilations. Tests now run with one fixed configuration (`EMBER_AUTOTUNE=0`), and only
speed measurements autotune. That timeout cost ~$0.38, the most expensive mistake of the GPU part so far.

## 20.5 A profile, then unpacking without the shuffle

This time the profile came first, on one 16-user step:

| | step | 4-bit matmuls | lm_head (bf16) | attention | small ops |
|---|---|---|---|---|---|
| bf16 weights | 13.71 ms | (bf16 matmuls 11.02) | 1.90 | 0.40 | 0.23 |
| 4-bit, `q4_matmul` v1 | 19.77 ms | **15.35** (78%) | 1.90 | 0.39 | 0.21 |
| **4-bit, v2** | **10.83 ms** | **7.50** | 1.90 | 0.38 | 0.21 |

The 4-bit matmuls were 78% of the step (predicted ≥ 80%), so the suspicion was right. **v2** removes the shuffle
altogether. Byte j of a row holds k = 2j in its low nibble and k = 2j + 1 in its high nibble. So the low nibbles
multiply x's *even* columns and the high nibbles x's *odd* columns: **two `tl.dot`s of half the depth**, each on a tile
that is already in order. Scales and minimums are loaded once per group and broadcast, as the one-user kernel does.
Same format, same results up to the order of additions; the kernel and model tests pass unchanged.

| weights | 1 user | 4 users | 16 users | 64 users | 512-token prompt |
|---|---|---|---|---|---|
| bf16 | 74.3 | 271.5 | 939.5 | 1,681.4 | 56.0 ms |
| 4-bit v1 | 141.6 | 198.1 | 703.8 | 1,311.1 | 130.2 ms |
| **4-bit v2** | **139.1** | **379.6** (1.40×) | **1,097.2** (1.17×) | 1,518.9 (0.90×) | 132.9 ms (2.4× slower) |
| prediction | | ≥ 400 | ≥ 1,300 | ≥ 1,681 | ≤ 1.3× bf16 |

Every speed bar missed again, though by less. 4-bit now **beat bf16 up to 16 users**. It still lost at 64 users and on
prompts. v2 reads its 0.82 GB at only ~110 GB/s, 36% of the bandwidth: unpacking arithmetic is still the limit. With
many rows the tensor cores are so fast that unpacking each tile costs more than reading bf16 would.

## 20.6 Unpack once, then cuBLAS, if the copy fits in the cache

For prompts and big batches there's a simpler idea. **Unpack each matrix once per call** into a bf16 scratch buffer
with a small Triton kernel (`q4_unpack`), then let cuBLAS do the matmul at bf16 speed. Each weight is unpacked once,
instead of once per tile of rows. The scratch buffers, one per matrix shape (~93 MB for the model), are made once and
never freed, so CUDA graphs that use them stay valid. `q4_unpack` is bit-identical to the reference dequantization.

The crossover was measured per matrix (ms per call, in a graph, copies cycled past the L2):

| rows | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| one layer, bf16 | 0.369 | 0.393 | 0.412 | 0.427 | 0.500 | 0.694 |
| one layer, v2 | **0.198** | 0.492 | 0.542 | 0.826 | 1.373 | 2.715 |
| one layer, unpack + cuBLAS | 0.614 | 0.631 | 0.629 | 0.689 | 0.804 | 1.034 |
| `w_down` (27.5 MB in bf16): bf16 / v2 / unpack | .114 / .092 / .100 | .115 / .280 / **.097** | .125 / .242 / **.086** | .125 / .301 / .114 | .138 / .457 / .165 | .201 / .944 / .247 |
| `w_gate_up` (55 MB): bf16 / v2 / unpack | .227 / **.069** / .480 | .248 / .125 / .496 | .254 / .203 / .504 | .269 / .391 / .533 | .308 / .713 / .577 | .401 / 1.41 / .688 |

Two surprises:
- **v2 already loses to bf16 at 32 rows.** Its time doubles from 16 to 32 rows, because it repeats the unpacking for
  every tile of 16 rows.
- **Unpack + cuBLAS depends on the matrix's size, not only on the number of rows.** q/k/v, o and down are 5–28 MB in
  bf16 and fit in the L4's 48 MB L2 cache. Their unpacked copy is written to the cache and read straight back from it,
  almost for free. For `w_down` at 64 rows it even **beats bf16** (0.086 against 0.125 ms), because it reads 8.6 MB
  from memory instead of 27.5. `w_gate_up` (55 MB) and lm_head (467 MB) don't fit, so there unpacking costs a full write
  and read of the bf16 matrix.

A first run used one threshold for all matrices (unpack from 128 rows): 64 users stayed at 0.91× bf16 and a 512-token
prompt 1.36× slower. The final rule (Step 64c) decides **per matrix**:

- 1 row: the one-user kernel;
- up to 16 rows: v2;
- a matrix whose bf16 copy fits in the L2 (≤ 32 MB): unpack + cuBLAS from **32 rows**;
- a bigger one: v2 up to 255 rows, unpack + cuBLAS from **256**.

At 64 rows one layer then costs 0.33 ms, against 0.41 for bf16 and 0.54 for v2.

> **Lesson:** "which kernel is fastest" can depend on whether the data fits in a cache, so measure per matrix, not
> per model.

## 20.7 The output layer in 4 bits

With the layers in 4 bits, lm_head (151,936 × 1,536, 467 MB in bf16) became the single biggest read of a step: 1.90 of
10.83 ms for 16 users. Qwen2.5-1.5B **ties** it to the embedding, so the embedding stays bf16 (one row per token is
read) and lm_head becomes a separate 4-bit copy: 146 MB more memory, 321 MB less read per step. Its inputs (the final
norm's output) are calibrated like every other matrix.

The bar was **≤ +5.9%** in total, Q4_K_M's loss. Q4_K_M keeps its output layer in 6 bits for a reason, so the
prediction was +5.5–6.5%, a possible miss.

| | perplexity | vs original |
|---|---|---|
| 4-bit layers | 12.272 | +4.71% |
| **+ lm_head, weighted search** | **12.342** | **+5.31%** |
| + lm_head, unweighted search | 12.797 | +9.19% |

**Pass,** better than predicted. Calibration matters far more for lm_head than for the layers: without weighting by
its inputs, lm_head alone costs +4.5%; with it, +0.6%.

| weights | 1 user | 4 users | 16 users | 64 users | in GPU memory |
|---|---|---|---|---|---|
| bf16 | 74.8 | 270.3 | 906.3 | 1,646.1 | 3.09 GB |
| 4-bit layers | 143.5 | 385.5 | 1,134.3 | 1,504.8 | 1.29 GB |
| **+ 4-bit lm_head** | **173.5** | **442.5** | **1,246.9** | 1,532.1 | 1.43 GB |

(These were measured before the per-matrix rule of Section 20.6; Section 20.9 has the final numbers.) The 4-bit lm_head
is the default when quantizing; `--no-lm-head` keeps it in bf16.

## 20.8 Do it once: a file, and `--quant q4`

Up to here, 4-bit weights existed only in memory. Every start read the bf16 model, ran 16,384 calibration tokens and
searched every group: ~30 s on the L4, minutes on a CPU. The server couldn't use them at all.

- **`python -m engine quantize --model DIR --device cuda`** calibrates, searches and saves one safetensors file next
  to the model, `ember-q4.safetensors`: each 4-bit matrix's q, scale and minimum, plus metadata (format version, group
  size, method, calibration tokens, which matrices are 4-bit, and a hash of the model's config).
- **`--quant q4`** in `chat`, `run`, `serve` and `ppl` (and, since today, `bench`) loads it. Those matrices are never
  loaded in bf16, so peak memory is the 4-bit model's. A file made for a different model is refused.

| | result |
|---|---|
| quantize on the L4 (load, calibrate, search, save) | 35 s; file 965 MB |
| load with `--quant q4` | **1.15 s** (27.3 s to load in float32 and quantize) |
| GPU memory after loading | **1.45 GB** (bf16: 3.10 GB) |
| loaded against quantized in memory | **bit-identical** q, scales, minimums and logits |
| "What is the capital of France?" | "Paris." |

On the laptop the same file works through the CPU's reference path (dequantize, then matmul): slow, but it lets the
tests run without a GPU.

## 20.9 Where it stands

The final numbers, with the per-matrix rule (L4, Qwen2.5-1.5B-Instruct, bf16 activations, total tokens per second,
both measured in the same run):

| weights | 1 user | 4 users | 16 users | 32 users | 64 users | 256-token prompt | 512-token prompt |
|---|---|---|---|---|---|---|---|
| bf16 | 75.4 | 270.0 | 930.4 | 1,468.0 | 1,649.1 | 46.2 ms | 55.3 ms |
| **4-bit (layers + lm_head)** | **174.3** (2.31×) | **440.3** (1.63×) | **1,233.1** (1.33×) | **1,606.7** (1.09×) | **1,685.8** (1.02×) | 72.8 ms | 80.3 ms |

4-bit is now **faster than bf16 for every number of users**, so with `--quant q4` it's the GPU default for decoding.
Quality: +5.3% perplexity, against Q4_K_M's +5.9%. One user's step is 5.07 ms, and the 4-bit matmuls are 84% of it.

Prompts are still **1.45× slower** than bf16. A profile of the 512-token prompt says why:

| | kernels | GPU kernel time | wall time | GPU idle |
|---|---|---|---|---|
| bf16 | 1,950 | 39.3 ms | 55.3 ms | 16.0 ms |
| 4-bit | 2,055 | 50.9 ms | 80.3 ms | **29.5 ms** |

Prompts don't run in a CUDA graph, and each Triton kernel launched from Python costs ~0.13 ms against ~0.01 ms for a
PyTorch one. Even bf16 prompts sit idle 30% of the time and spend 12.8 ms in small ops that are fused only in decode
steps (Chapter 19). Prompts are the next target: Chapter 19's methods applied to prefill.

**Cost** (Modal's figures; every session ended with `gpu/end_session.sh`):

| | GPU runs | cost | month so far |
|---|---|---|---|
| Step 61: format, kernel, quality | 1 run, 546 s | ≤ $0.16 | $0.58 |
| Step 62: quantizers | 2 runs (one out of memory) | ≤ $0.25 | $0.95 |
| Step 63: tensor-core kernel | 2 runs (one timed out at 20 min) | ~$0.58 | $1.49 |
| Step 64: profile, v2 | 1 run, 1,180 s | ≤ $0.35 | $1.83 |
| Steps 64b–66 and 64c: unpack, lm_head, file, per-matrix rule | 2 runs | ~$0.31 | **$2.14** |

## Summary

- A 5-bit-per-weight format (groups of 32, fp16 scale and minimum) and a matrix-vector kernel that reads it at 73–98%
  of the bandwidth: one user 76 → 147 tok/s on the first try.
- Plain rounding failed the quality bar (+11.8%). The quantizer, not the kernel, was the problem.
- Weighting each column's rounding error by its input's size passed at +4.7%, better than llama.cpp's Q4_K_M. GPTQ
  overfit the calibration text: found on the laptop, for free, before the GPU run.
- The tensor-core kernel for several users was ~20% slower than bf16. A profile showed unpacking was the cost; splitting
  the dot product into even and odd halves removed the shuffle and made 4-bit faster than bf16 up to 16 users.
- For many rows, unpacking once and calling cuBLAS wins, and it is nearly free for matrices whose bf16 copy fits in the
  48 MB L2. The rule is chosen per matrix.
- lm_head in 4 bits: +0.6% with calibration, +4.5% without. Total +5.3%.
- A file made once loads in 1.15 s with 1.45 GB of GPU memory, bit-identical to quantizing in memory.
- Result: 4-bit is 2.31× bf16 for one user and faster for every batch size up to 64. Prompts are still 1.45× slower,
  mostly from launching kernels outside a graph.

**Next:** Chapter 21 is the plan these steps belong to. The rest of Stage 9 is faster prompts on the GPU, the split
over positions for long conversations, an `ember:cuda` image, and the first scoreboard against vLLM on the same GPU.
