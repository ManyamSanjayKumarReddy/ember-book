---
title: 4-bit kernels
summary: Keeping the weights in 4 bits in memory - a float kernel that was correct but slower than int8, integer dot products that made decode memory-bound again, a rounding bug that cost 13× in accuracy, whole layers in Rust, a prompt kernel, a faster variant dropped by a rule set before measuring, and a 3B model that ran with no code changes.
---

> **What you'll learn in this chapter**
>
> - Why reading 37% fewer bytes made decode *slower* at first
> - W4A8: multiplying 4-bit weights by 8-bit inputs with the same VNNI instruction as Chapter 11
> - How to split a quantized dot product into terms, and why the terms must be approximated *consistently*
> - Why the whole decode step had to move into Rust once the matmuls got fast
> - Two thread pools fighting over the same cores
> - A prompt kernel built around unpacking each weight block once
> - Deciding *before* measuring what result would justify a change, and keeping to it
> - What a 3B model costs and gives on a 14 GB laptop

> **Key concepts**
>
> - **Unpack on the fly:** keep weights packed in memory and decode each block into registers just before using it.
> - **Memory-bound vs compute-bound:** whether the time goes to reading bytes or to the instructions done per byte.
>   Unpacking can move a kernel from one to the other.
> - **W4A8:** 4-bit weights, 8-bit activations; the dot product runs in integers.
> - **Input scale group:** how many input values share one int8 scale (32, 128 or 256 here). Smaller is more accurate
>   but costs a conversion more often.
> - **Offset term:** the part of a quantized dot product that comes from a block's minimum or zero point
>   (`− dmin · min · Σx`), computed separately from the integer products.
> - **Register tile:** a small block of outputs (here 2 weight rows × 4 input rows) kept in registers while the
>   kernel walks along k.
> - **`vpmaddubsw` / `vpdpwssd`:** AVX2 and VNNI instructions that multiply bytes into 16-bit pair sums, then multiply
>   those by 16-bit values into 32-bit sums.

## 13.1 A correct kernel that made things worse

Chapter 12 proved the reading and unpacking were right by turning every weight into float32: 7 GB in RAM, useless for
real work. Step 40's goal: keep the weights as they are in the file (zero-copy views of the memory map, so RAM use
equals the file size) and unpack each block only when it's needed.

The arithmetic was encouraging. Q4_K_M averages 5.0 bits per weight against int8's 8 plus scales: 1.11 GB per token
instead of 1.78 GB for the 1.5B model. At the same ~19 GB/s, decode should go from ~10 tok/s to **~16–17**.

The first kernel (`rust/src/kquants.rs`) was the direct approach: for each weight row and each 256-weight super-block,
unpack the block to floats in a small buffer, then do a float dot product with each input row. Inputs stayed float32,
so the result should match "unpack everything, then matmul" to float precision, and it did:

- Rust's unpacking is bit-identical to the Python decoder (and so to llama.cpp) on random blocks *and* on all 198
  quantized tensors of the file.
- float16 → float32 conversion is exact for all **65,536** bit patterns.
- `quant_linear` matches a float64 matmul of the unpacked weights.

Then the speed, for one decode token (all 197 weight matrices × one input row, `experiments/q4_decode_kernel.py`,
CPU at 96–98 °C):

| Kernel | ms per token | GB/s read |
|---|---|---|
| C++ int8 (1.55 GB), 2 threads | 86 | 18.0 |
| Rust 4-bit (0.98 GB), 2 threads | 224 | 4.4 |
| Rust 4-bit, 10 threads | 106 | 9.3 |

Reading 37% fewer bytes doesn't help when unpacking can't keep up. Turning each weight into a float, storing it in a
buffer and reading it back costs about two CPU cycles per weight, and there are 1.8 billion weights per token. Even ten
cores reach only 9 GB/s. **Decode had stopped being memory-bound; it was compute-bound again.**

The lesson is the flip side of Chapter 10's roofline: fewer bytes only help if the work per byte stays below what the
cores can do while memory streams.

## 13.2 Integer dot products: W4A8

The fix is the one llama.cpp uses: **never convert the weights to floats.** Round the *input row* to int8 once per
token instead. That is cheap: one row of 1,536–8,960 values, not 1.8 billion weights. Then multiply integers with
`vpdpbusd` (Chapter 11). It wants one unsigned and one signed byte operand, and an unpacked 4-bit weight (0–15) *is* an
unsigned byte. That makes 32 multiply-adds per instruction, with the block scales applied once per 32 weights.

For a Q4_K sub-block $j$ (32 weights $q_l$, scale $\text{sc}_j$, minimum $m_j$) and inputs $x_l \approx s_x \cdot
\hat{x}_l$ (rounded to int8 $\hat{x}_l$ with scale $s_x$):

$$
\sum_l (d\,\text{sc}_j\, q_l - d_{\min} m_j)\, x_l \;\approx\; d\,\text{sc}_j\, s_x \sum_l q_l \hat{x}_l \;-\; d_{\min} m_j \sum_l x_l
$$

The first sum is one `vpdpbusd`. The second is the **offset term**: one number per sub-block, independent of the
weights' values. Q6_K works the same way: its weights 0–63 are used as unsigned bytes, its "−32" becomes an offset
term, and its 16-weight scales map onto the two halves of the 8 int32 lanes. Q8_0 has signed weights, so it uses
Chapter 11's sign trick.

**The accuracy choice:** one input scale per **32** values. llama.cpp uses 256. Chapter 11 measured that groups of 32
cost about +0.2% perplexity and groups of 128 +0.5%, and 32 matches the sub-block size, so the scales line up.

The expected cost: about 5 instructions per 32 weights instead of about 60. That is well under the memory time, so
decode should be memory-bound again. Results (best of 5, CPU at 95 °C):

| Kernel | ms per token | GB/s read | tok/s ceiling from matmuls |
|---|---|---|---|
| C++ int8 (1.55 GB), 2 threads | 82.4 | 18.8 | 12.1 |
| Rust 4-bit, floats (13.1), 10 threads | 96.6 | 10.1 | 10.3 |
| Rust 4-bit, integer (W4A8), 1 thread | 171.8 | 5.7 | 5.8 |
| Rust 4-bit, integer, 4 threads | 69.4 | 14.1 | 14.4 |
| **Rust 4-bit, integer, 6–10 threads** | **54** | **18.1** | **18.5** |
| Rust 4-bit, integer, 12 threads | 62.1 | 15.8 | 16.1 |

Memory-bound again, at the same ~18 GB/s as the int8 kernel, but reading 0.98 GB instead of 1.55: **1.5× faster
matmuls**. One core can't stream fast enough on its own (5.7 GB/s), so it needs at least 6 threads. 12 threads (adding
the P-cores' second hyperthreads) is slower than 10, so Ember's Rust pool now defaults to the 10 physical cores.

The float kernel stays, as the exact reference and as the fallback for CPUs without AVX-VNNI.

## 13.3 A 13× accuracy bug in a "more accurate" choice

Step 40c put the kernel into the engine:

- `GGUFLinear` holds the packed rows as a zero-copy view into the memory map.
- `GGUFEmbedding` unpacks only the rows of the tokens looked up.
- Formats the Rust kernels don't have (Q5_K, Q4_0, …) are converted to Ember's int8 at load, with a note.
- `--quant auto` became the default: `gguf` (packed) for `.gguf` files, float32 otherwise.
- Q, K and V aren't fused into one matrix for GGUF weights: in a Q4_K_M file they can be in *different* formats
  (Q4_K and Q6_K), so `GGUFLinear` holds a list of packed parts and concatenates their outputs.

It ran, answered correctly in chat, used 1.11 GB of weights and 2.5 GB peak RAM for a perplexity run. But perplexity
was **12.571: +1.3% over the exact 12.406** of Chapter 12. Chapter 11 predicted about +0.2% for int8 inputs with a
scale per 32, so something was off.

The suspect was the formula above, specifically its choice to compute the offset term from the **exact** float sum
$\sum x_l$. It looks more accurate. Look at Q6_K, which computes $\sum (q - 32) \cdot x$ as
$s_x \sum q \hat{x} - 32 \sum x$. The first term's rounding error scales with $q$ (0–63, averaging 32), not with the
real weight $q - 32$ (centred on zero). The exact second term can't cancel an error it doesn't contain. If both terms
use the **same rounded** inputs, the total becomes

$$
s_x \sum_l (q_l - 32)\,\hat{x}_l \;=\; \sum_l w_l\, \hat{x}_l\, s_x
$$

So the error becomes $\sum w \cdot (\hat{x} - x)$: proportional to the actual weights, as intended. Q4_K's minimums
have the same issue. llama.cpp does it this way too: its offset sums are per-block sums of the *rounded* inputs.

The fix was one line in spirit: the per-16 sums become $s_x \sum \hat{x}$ instead of $\sum x$.

| GGUF Q4_K_M, whole evaluation text | Perplexity | vs original float32 (11.720) |
|---|---|---|
| unpacked to float32 (exact 4-bit) | 12.406 | +5.9% |
| packed, W4A8, inexact offsets | 12.571 | +7.3% |
| **packed, W4A8 (int8 inputs, scale per 32), consistent offsets** | **12.419** | **+6.0%** |

**+0.10% over exact**, down from +1.3%. The Rust test was tightened to require exactly $\sum w \cdot \hat{x}$ (to
2e-5) for Q8_0, Q4_K and Q6_K, so the kernel can't drift back.

> When an approximation is split into terms, approximate them **consistently**, so their errors cancel. Mixing one
> rounded term with one exact term felt more accurate and was 13× worse.

## 13.4 The rest of the decode step

With the kernel working, decode ran at about **10 tok/s, not 17**. One decode step (best of 20):

| Part | ms |
|---|---|
| Rust matmul kernels (197 calls) | 54.5 |
| Python wrapper around them | 4.1 |
| everything else: ~300 small PyTorch ops (norms, RoPE, attention, residuals) | 15.6 |

With int8, the matmuls took 82 ms and hid this. At 54 ms, the non-matmul ~20 ms is a quarter of the step. Chapter 11
deferred moving the rest of decode into Rust because it could win at most ~15%; now it had a reason.

**Step 41: whole layers in Rust, for decode too.** Chapter 11's Rust layer did a whole layer per call, but only for
prompt chunks of int8 models. It became `forward_layer`, for any number of rows:

- A weight is an `enum Weight { Int8 {..}, Packed { parts, .. } }`. Int8 uses the W8A16 kernel for ≤ 16 rows and W8A8
  for more. Packed weights round the input **once** and share it across all their parts (Q, K and V, say).
- **Attention for few rows:** the Chapter 11 kernel gave each task a block of 4 rows with all heads. For a single
  decode row that is *one* task: one core doing all of attention. For ≤ 4 rows, there is now one task per (row,
  head) instead (12 tasks for Qwen-1.5B).
- **Engine:** every forward pass of a single sequence (decode, speculative verify, prompt chunks) uses the Rust layers
  whenever all layers qualify. Batches mixing several sequences stay on the PyTorch path for now.

### A wrong prediction, and the nudge test

The prediction was that GGUF decode through the Rust layers would match the PyTorch path to float precision, since it
is the same kernel either way. It didn't:

| Check | Result |
|---|---|
| int8 decode logits, Rust layers vs PyTorch (SmolLM-135M) | max relative difference **2.3e-6**, same top tokens |
| Q4_K_M prompt + decode, Rust layers vs PyTorch (Qwen-1.5B) | KL 0.005, same top token 99.3% |
| …PyTorch path vs *itself*, input nudged by 1e-6 | KL 0.003 (prompt) / 0.006 (decode) |
| packed Q4_K_M vs original model, now through Rust layers | KL 0.219, 81.7% (unchanged) |

W4A8 rounds every matmul's input, and rounding is discontinuous (Chapter 11): a tiny difference in summation order
can flip a value across a rounding boundary. With groups of only 32 values that happens more often than with W8A8. The
**nudge test** settles whether it's a bug. Perturb the reference path's own input by one part in a million and
measure how far *it* moves. The Rust layers are as far from the PyTorch path as the PyTorch path is from itself
under that nudge. So this is rounding chaos, not a bug, and the test threshold is KL < 0.02.

### Results, and two thread pools fighting

Decode speed, Qwen2.5-1.5B, on AC, best of 3 × 64 tokens after a 128-token prompt:

| Weights | PyTorch path | Rust layers | |
|---|---|---|---|
| Q4_K_M (packed) | 269 ms (3.7 tok/s) | **60 ms (16.7 tok/s)** | 4.5× |
| int8 | 108 ms (9.3 tok/s) | 104 ms (9.7 tok/s) | 1.04× |

- **Q4_K_M: 60 ms per token, against a predicted ~58.** That is about what the matmul kernels alone took, so the
  Python and PyTorch overhead is gone.
- **int8 barely changed**, and its predicted 85 ms was wrong. The int8 step reads ~1.75 GB of weights (`lm_head`
  included), so at ~20 GB/s it is memory-bound at ~90 ms whatever the glue costs. 4-bit reads ~1 GB, which is why it
  is now well ahead.

Why was the PyTorch path so slow (269 ms, against 75–100 ms a step earlier)? **PyTorch's OpenMP threads keep spinning
for a while after each operation**, holding the cores the Rust pool needs for the next matmul. In that path, Rust
matmuls and PyTorch ops alternate about 300 times per token, so each keeps stealing the other's cores. The proof:
with `OMP_WAIT_POLICY=PASSIVE` (OpenMP threads sleep at once), the 4-bit PyTorch path drops to 125 ms. That setting
isn't a default, though. The int8 PyTorch path uses Ember's OpenMP C++ kernel back to back, and slows from 110 to
173 ms with it. Whole Rust layers avoid the fight altogether: one hand-off per layer.

Remember the spinning threads. In Chapter 14 they turn out to be llama.cpp's advantage.

## 13.5 A kernel built for prompts

`python -m engine bench` on the Q4_K_M file then showed the new weak spot: prompts of 256 and 1,024 tokens at
**43.6 and 34.7 tok/s**. The int8 model does them at ~130–146 with W8A8, and llama.cpp on the same file at
**109 and 85**.

The decode kernel was never meant for many rows. `experiments/w4a8_prefill_speed.py` times one matmul with 256 input
rows on layer 0's real weights:

| Weight | Format | W4A8 (decode kernel) | W8A8 (int8) |
|---|---|---|---|
| attn_q [1536 × 1536] | Q4_K | 8.3 ms (73 GMAC/s) | 2.9 ms (205 GMAC/s) |
| ffn_gate [8960 × 1536] | Q4_K | 36.0 ms (98 GMAC/s) | 11.9 ms (295 GMAC/s) |
| ffn_down [1536 × 8960] | Q6_K | 48.3 ms (73 GMAC/s) | 10.9 ms (324 GMAC/s) |

(GMAC/s: billions of multiply-adds per second.)

For each weight row, the decode kernel walks the inputs in groups of 4. For *every* group it unpacks the row's nibbles
again and recomputes its 6-bit scales. Per `vpdpbusd` (32 multiply-adds) it also does a scalar `d × sc × sx` product,
a broadcast, a convert and an FMA, plus scalar arithmetic for the offset term and a horizontal sum per output. Integer
work is a small share of the instructions.

**Step 42a: the blocked kernel**, same math and same rounding (only the summation order changes):

1. **Unpack once per task.** A task owns 16 weight rows and unpacks them into a scratch buffer, in one form that
   serves every format: unsigned bytes $u$, plus per 16 values a float scale $w_s$ and an offset coefficient $w_o$,
   so that $w = w_s \cdot u - w_o$:

   | Format | $u$ | $w_s$ | $w_o$ |
   |---|---|---|---|
   | Q4_K | $q$ | $d \cdot \text{sc}$ | $d_{\min} \cdot \text{mn}$ |
   | Q6_K | $q$ | $d \cdot \text{sc}$ | $32 \cdot d \cdot \text{sc}$ |
   | Q8_0 | $q + 128$ | $d$ | $128 \cdot d$ |

2. **Register tile:** 2 weight rows × 4 input rows = 8 accumulators. Per 32 values: 2 weight loads, 4 input loads,
   then 8 × (`vpdpbusd`, convert, scale multiply, FMA). The scale is a broadcast weight scale times a broadcast input
   scale, so there is no scalar math in the loop.
3. **Offset terms after the loop**, as a small vectorized dot product per output: $\sum$ over 16-value groups of
   $w_o \times$ (sum of the rounded inputs).
4. **Cache blocking:** inputs in blocks of 32 rows (at most 287 KB for k = 8,960), so a block stays in L2 while all
   the task's weight pairs stream over it. Outputs go straight into [m, n], with no transpose.

The prediction was about 2× faster matmuls. Results:

| | 256-token prompt | 1,024-token prompt |
|---|---|---|
| decode kernel | 43.6 tok/s | 34.7 tok/s |
| **blocked kernel (42a)** | **79.3 tok/s** | **62.0 tok/s** |
| llama.cpp, same file | 109 | 85 |

Matmuls at 256 rows: attn_q 8.3 → 5.3–6.1 ms, ffn_gate 36.0 → 28.3–30.3 ms, ffn_down 48.3 → 37.7–39.1 ms (ranges are
repeated runs; the clock moves with heat). **1.8× on whole prompts**, but still behind llama.cpp.

One idea was tried and dropped: computing the scale products ahead of the loop (one vector multiply per 8 values
instead of one per tile element). It was *slower* (ffn_down 48.6 ms). The extra scratch buffer cost more than the
multiplies it saved.

### Why not faster: the input scale group

With a different input scale every 32 values, every `vpdpbusd` needs a convert, a multiply and an FMA: 4 vector
instructions per 32 multiply-adds, where W8A8 (one input scale per 128) needs about 1.25. llama.cpp uses one input
scale per 256 values, so it can add up a whole super-block's integer products before converting once.

Is coarser rounding accurate enough? A temporary switch gave every 32-value group inside a larger group the same
scale. That is identical to rounding with the larger group, and needs no kernel change. Perplexity on the evaluation
text (window 512, 14,366 tokens; these figures are on the full text, so they're higher than the 8,191-token ones
above):

| Input scale group | Perplexity | |
|---|---|---|
| 32 (now) | 13.698 | |
| 128 | 13.750 | +0.38% |
| 256 (llama.cpp's choice) | 13.844 | +1.07% |

256 is too lossy. 128 costs about what W8A8 costs the int8 model. So **Step 42b** built an integer kernel with input
groups of 128, for prompt chunks only (decode is memory-bound and wouldn't gain):

- per 32 values: `vpmaddubsw` (unsigned weights × int8 inputs → pairs summed into int16), then `vpdpwssd` (× the
  weights' small integer scale, Q4_K's 6-bit `sc` or Q6_K's 8-bit one, added into int32): 2 instructions instead of 4;
- once per 128 values: convert + FMA with $d$ × input scale;
- no overflow: the largest Q6_K pair is $2 \cdot 63 \cdot 127 = 16{,}002 < 32{,}767$.

**The decision rule was written before measuring:** keep it only if prompts get at least **1.3×** faster, since it
costs accuracy.

The kernel passed its tests. Along the way it exposed an unrelated slowdown: input rounding (`quantize_acts_q8`) ran
on one thread. Parallelising it took ffn_down from 32–37 ms to 24–25 ms, and that fix stayed. The matmul microbench
looked promising: 140–160 GMAC/s against 42a's 90–125. Real kernel perplexity: **13.758 (+0.44%)**, close to the
simulated 13.750.

Then the prompt benchmark, and a measurement problem. Separate runs were useless: the CPU went from cool to 96 °C
between them, and even attention, identical code in both, got 25% slower. So a temporary switch picked the kernel at
run time, and **one process alternated them pass by pass** (A B B A …), 4 passes each, so heat hit both alike:

| Prompt | 42a (group 32) | 42b (group 128) | |
|---|---|---|---|
| 256 tokens | 57.9 tok/s (matmuls 4.20 s of 4.42 s) | 67.6 tok/s (3.57 s of 3.79 s) | 1.17× |
| 1,024 tokens | 56.6 tok/s (16.30 s of 18.09 s) | 62.6 tok/s (14.53 s of 16.35 s) | 1.11× |

(Hot CPU, so lower than the 79 and 62 tok/s measured cooler; the comparison is what counts.)

**Dropped, by the rule set beforehand:** 11–17% faster prompts aren't worth +0.44% perplexity. The integer kernel and
the switch were removed; the parallel input rounding stayed. In a full layer the gain shrank to ~1.15×: both kernels
sit near 150 GMAC/s against W8A8's ~235, so 2 against 4 instructions doesn't translate 1:1. The likely reasons were
not measured: the E-cores run 256-bit instructions as two 128-bit halves, and loads and address arithmetic also take
issue slots.

Two lessons, both of which carry into the rest of the book:

> **Interleave A/B comparisons within one process.** On this laptop, absolute numbers swing ±30% with heat; a
> comparison is only fair when both arms see the same conditions. (Appendix D.)

> **Set the bar before you measure.** With a number in hand it is easy to argue that 1.17× is "worth it". Deciding
> first what would justify the cost keeps the decision honest.

Chapter 15 returns to prompts with a different idea, changing the *layout* of the weights rather than the arithmetic,
and it gets past llama.cpp.

## 13.6 A bigger model: Qwen2.5-3B

The point of 4-bit is running models that int8 can't make fast, or can't fit. Qwen2.5-3B in Q4_K_M is about 2 GB, so
decode should run at about 18 GB/s ÷ 2 GB ≈ **8–9 tok/s**. In int8 it would be 3.4 GB and about 5 tok/s.

The file: **435 tensors**, 217 Q4_K and 37 Q6_K (`attn_v` and `ffn_down` alternate between the two by layer; the
output layer is Q6_K), 3.40 billion weights in 2.10 GB = **4.94 bits per weight**. Hidden size 2,048, 36 layers, 16
query heads and 2 KV heads, MLP width 11,008 = 43 × 256, so k-quant rows fit. Every format runs on the Rust kernels,
so the whole model uses the Rust layers. **It loaded and answered with no code changes.**

**Same predictions as llama.cpp** (512 tokens): KL **0.025**, same top token **95.5%**, perplexity on those tokens
2.457 (Ember) against 2.518 (llama.cpp). That is the same size of difference as for 1.5B, for the same reasons:
llama.cpp rounds inputs per 256 values and keeps a float16 KV cache.

**Speed against llama.cpp.** A new experiment, `experiments/vs_llama_cpp_speed.py`, runs both engines in one process,
alternating (the 13.5 lesson), and reports medians of 3 rounds (8 for decode):

| tok/s | Prompt 256 | Prompt 1,024 | Decode |
|---|---|---|---|
| Ember | 30.5 | 28.7 | 7.6 |
| llama.cpp | 40.5 | 36.8 | 9.1 |

- **Quality:** perplexity on the evaluation text **10.448**, against 13.698 for 1.5B Q4_K_M: **24% lower**.
- **Memory:** 2.72 GB for the whole process after a prompt and decode (2.10 GB of memory-mapped weights, 0.30 GB of
  KV cache for 4,096 tokens). 3B leaves most of the 14 GB free.
- **Prompts:** about 2× slower than 1.5B (30 against 60–80 tok/s), as expected for 2× the work per token.
- **Decode:** the predicted 8–9 tok/s held only while the CPU was cool. Every series started at ~8.9 tok/s and settled
  at ~7.5 as it heated. **llama.cpp decoded ~20% faster.**

That last gap looked small and turned into a whole chapter. Checked and ruled out at this point: PyTorch's OpenMP
threads (1 or 10 PyTorch threads: 7.64 against 7.70 tok/s). A decode step (112 ms when cool) split into:

| Part | ms |
|---|---|
| matmuls (at ~17–20 GB/s) | 87 |
| lm_head | 12.9 |
| Python | ~6 |
| attention | 4 |
| SiLU | 1.8 |

When hot (141 ms per step), the big matmuls fell to 15–17 GB/s. With 4 threads decode ran at 6.1 tok/s and with 10
threads at 6.6 (hot, noisy), so it was mostly memory- and heat-bound, not compute-bound.

## Summary

- Keeping weights packed and unpacking to floats made decode compute-bound: fewer bytes but 2 cycles per weight,
  slower than int8.
- W4A8 rounds the input once per token and multiplies 4-bit weights as unsigned bytes with `vpdpbusd`: memory-bound
  again, 1.5× faster matmuls than int8.
- Split approximations must be consistent: using exact sums for the offset terms cost +1.3% perplexity; rounded sums
  gave +0.10%.
- Once matmuls were fast, the ~20 ms of Python and PyTorch glue mattered. Whole layers in Rust: 16.7 tok/s on 1.5B
  Q4_K_M, 4.5× the PyTorch path, which suffered from OpenMP and Rust threads fighting for cores.
- The nudge test separates rounding chaos from bugs.
- A blocked prompt kernel (unpack once, register tile, cache blocking) gave 1.8× on prompts. A faster group-128
  variant was dropped by a rule set beforehand (≥ 1.3×), measured by interleaving in one process.
- Qwen2.5-3B: 2.10 GB, 24% better perplexity than 1.5B, 7.5–9 tok/s, no code changes. But llama.cpp decoded 20% faster.

**Next:** Chapter 14 chases that 20% and finds it wasn't in the arithmetic at all, but in how the CPU picks its clock.
