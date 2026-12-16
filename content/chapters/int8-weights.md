---
title: Int8 weights
summary: Storing every weight in one byte instead of four - the quantization math, three ready-made kernels that each failed in a different way, a hand-written AVX2 kernel, fusing matmuls, finding the right thread count, and the real payoff, a three-times-larger model that answers better.
---

> **What you'll learn in this chapter**
>
> - How symmetric per-row int8 quantization works, and how much error it adds
> - Why *how* you use int8 matters more than *whether* you use it: one approach was 10× slower than float32
> - How a fast library kernel quietly ruined the model, and the controlled experiment that found out why in minutes
> - Weights are easy to quantize, activations are hard: outliers
> - A hand-written AVX2 kernel that reads int8 directly and reaches the RAM's speed limit
> - Amdahl's law in practice: fusing matmuls, and choosing threads on a CPU with fast and slow cores
> - How to test an approximate model properly: perplexity, KL divergence, and top-1 agreement over enough tokens

> **Key concepts**
>
> - **Quantization:** storing numbers in fewer bits, at the cost of a small rounding error.
> - **Scale:** the float that maps integers back to real values: `weight ≈ int8 × scale`.
> - **Per-channel / group-wise:** one scale per weight row, or one per group of 32–128 weights in a row.
> - **Activations:** the values flowing through the model at run time, as opposed to the fixed weights.
> - **Outlier:** an activation channel far larger than the rest.
> - **W8A16 / W8A8:** int8 weights with float activations / both rounded to int8.
> - **Perplexity:** how surprised a model is by real text; lower is better.
> - **KL divergence:** how different two probability distributions are; 0 means identical.
> - **SIMD, AVX2, FMA:** one instruction on 8 floats at once; the instruction set that provides it; multiply and add in
>   one step.
> - **Amdahl's law:** making one part faster only helps by that part's share of the total.

## 6.1 The goal

Chapter 5 settled it: a decode step is the cost of reading the weights once, and float32 spends 4 bytes on every
weight. Store them in 1 byte and, if the kernel is good, decode gets up to ~4× faster, and a model 4× larger fits in
the same RAM. That second part is the real prize on a 14 GB laptop.

## 6.2 The quantization math

Ember uses the simplest scheme: **symmetric, per output channel**. For each row $w$ of a weight matrix (one output
of the layer), find its largest absolute value and map it to 127:

$$
s = \frac{\max_k |w_k|}{127}, \qquad q_k = \operatorname{round}\!\left(\frac{w_k}{s}\right) \in [-127, 127], \qquad w_k \approx q_k \cdot s
$$

```python
def quantize_rows(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    scale = w.abs().amax(dim=1).clamp(min=1e-8) / 127.0
    q = torch.round(w / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return q, scale
```

Each weight's error is at most half a step, $s/2$. The range is −127…127, not −128…127, so it stays symmetric and
zero is exact. The cost of the scales is one float per row: for an 896-wide row, 4 bytes on top of 896, under 0.5%.

The alternative is **group-wise** quantization: one scale per 32 to 128 weights within a row. It is more accurate,
because a single large weight only coarsens its own group instead of the whole row; llama.cpp's Q8_0 format uses
groups of 32. Per-row was tried first because it is simpler and, as Section 6.5 shows, already accurate enough at 8
bits. At 4 bits it isn't, and Chapter 13 uses groups.

There is one more design choice before any kernel: **quantize while loading.** Each tensor is read from the
safetensors file and quantized at once, so the full float32 model never exists in RAM. For a model that only fits in
int8, that isn't an optimisation; it's the only way to load it.

## 6.3 Three kernels off the shelf

The catch with int8 is the multiply. The CPU's fast matrix-multiply libraries work on floats. Converting the int8
weights back to a float32 matrix before each matmul would create a full float32 copy, *more* memory traffic than
plain float32. A useful kernel has to read int8 directly. Three candidates were available without writing any code,
and Step 12 timed them on Qwen2.5-0.5B's real matrix shapes, at 4 threads (M=1 is one decode token; M=256 a prompt
chunk):

| Matrix | M | float32 | 1. naive dequantize | 2. PyTorch `_weight_int8pack_mm` | 3. FBGEMM W8A8 |
|---|---|---|---|---|---|
| MLP 4864×896 (17 MB) | 1 | 0.57 ms | 9.2 ms | 2.0 ms | **0.07 ms** |
| MLP 4864×896 | 256 | 14.0 ms | 21.5 ms | 407 ms | **12.5 ms** |
| Output layer 151936×896 (545 MB) | 1 | 26.3 ms | 280 ms | 62 ms | **8.2 ms** |
| Output layer | 256 | 357 ms | 632 ms | 13,638 ms | **256 ms** |
| *max relative error* | | 0 | 0.8% | 0.8% | **2–12%** |

Each one taught something:

1. **Naive dequantize-then-multiply: 10× slower than float32.** Building a float32 copy of the weights on every call
   costs far more than the bytes saved. *How* you use int8 matters more than *whether* you use it.
2. **PyTorch's built-in int8-weight kernel had no fast path for this CPU.** Slower than float32 for decode, and 38×
   slower for a prompt chunk on the output layer. "There's a built-in function for it" is not the same as "it's fast
   here".
3. **FBGEMM was fast**, 3.2× on the large matrix. It rounds the *activations* to int8 too (W8A8), so it can use the
   CPU's integer instructions. Its error was 2–12% instead of 0.8%. That needed a closer look.

### A benchmark trap: the cache

For the small MLP matrix FBGEMM looked **8×** faster than float32. Byte counting allows at most 4×: int8 is a
quarter of the bytes. The extra came from the CPU cache. The int8 matrix is 4 MB and fits in the 12 MB L3 cache, so
in a loop timing the same matrix over and over, it never came from RAM at all. The output layer, 136 MB in int8,
can't fit, and shows the honest figure: **3.2×**.

In a real model, the 24 layers' matrices evict each other from the cache as a token passes through, so nothing is
hot when it's needed again. **Only whole-model benchmarks are trustworthy**; a single-matrix micro-benchmark is a
tool for comparing kernels, and must use a matrix too big for the cache.

## 6.4 The fast kernel that broke the model

FBGEMM went into the model first (Step 13), with a perplexity check alongside. Perplexity measures how surprised a
model is by real text it didn't write:

$$
\text{PPL} = \exp\!\left(-\frac{1}{N}\sum_{i=1}^{N} \log p(t_i \mid t_{<i})\right)
$$

If the model gave every actual next token probability 1, perplexity would be 1; a model guessing uniformly among
$V$ tokens scores $V$. Ember computes it over 60 KB of *Pride and Prejudice* (public domain), in non-overlapping
512-token windows (`python -m engine ppl`). A good quantization moves it by less than 1%.

FBGEMM moved SmolLM2's perplexity from 19.2 to **55.0**. The model was nearly three times as confused. It still
produced sentences; they were just worse.

### Finding the cause: change one thing at a time

The experiment (`experiments/quant_error_source.py`) used **fake quantization**: round to int8 and immediately back to
float. That gives exactly the rounding error of int8 with none of the speed, so the error can be applied to the
weights, the activations or both, independently:

| Rounding applied | SmolLM2 perplexity | Qwen2.5-0.5B perplexity |
|---|---|---|
| none (float32) | 17.739 | 18.877 |
| **weights only (W8A16)** | **17.745 (+0.03%)** | **18.893 (+0.08%)** |
| activations only (one scale per token) | 18.257 (+3%) | 19.584 (+4%) |
| both, done carefully | 18.302 (+3%) | 19.608 (+4%) |

(The float32 baseline for SmolLM2 differs from the 19.2 above because the experiment scored a different amount of
text. Compare perplexities within a table, never across.)

Weight rounding costs almost nothing. Activation rounding costs 3–4% even done carefully. And even "both, done
carefully" is nowhere near 55. Two more measurements explained the rest:

- **Overflow.** With full 8-bit activations (`reduce_range=False`), perplexity was **15,761,074**. FBGEMM's AVX2 path
  multiplies 8-bit activations by 8-bit weights and adds each pair of products into a **16-bit** integer. With
  unsigned 8-bit activations (0–255) a pair can reach 255 × 127 × 2 = 64,770, far past the 16-bit limit of 32,767,
  and the sum saturates. By default (`reduce_range=True`) FBGEMM uses 7-bit activations, which keeps the pair sum
  inside 16 bits but halves their precision.
- **One scale for the whole block.** FBGEMM picks one activation scale for the entire input, all 512 tokens. One
  token with an outlier channel makes the scale coarse for every other token.

Behind both is a known property of language models: their **activations have outliers**. A few channels in the
residual stream carry values tens of times larger than the rest. Weights are well behaved; activations aren't. That is
the problem studied in the LLM.int8() and SmoothQuant papers, and it is why llama.cpp, GPTQ and AWQ quantize only the
weights.

The lessons the build log took from Step 13:

1. **Weights are easy to quantize; activations are hard** (outliers).
2. **Always measure accuracy, not just speed.** FBGEMM was the clear winner of the speed table.
3. **A controlled experiment, changing one thing at a time, found the cause in minutes.**

**Decision:** drop W8A8 and write Ember's own **W8A16** kernel: int8 weights, float32 activations, so only the weights
are rounded. Chapter 11 comes back to W8A8 with a careful per-token design and the CPU's VNNI instructions, and makes
it work for prompts, where its speed matters most.

## 6.5 A hand-written W8A16 kernel

The kernel, `engine/kernels/int8_linear.cpp`, is the project's first hand-written low-level code. PyTorch compiles it
automatically the first time it's used (`torch.utils.cpp_extension`, about 13 s, then cached). It computes

$$
\text{out}[m, n] = s_n \sum_k x[m, k] \cdot q[n, k]
$$

with two strategies, chosen by the number of input rows $M$.

**Decode ($M = 1$), memory-bound: stream each weight row once.** The inner loop loads 32 int8 weights, widens each
group of 8 to 32-bit integers and then to floats, and multiplies-and-adds them with 8 floats of $x$ (AVX2 + FMA):

```cpp
// dot(q_row, x) for one weight row of length K.
inline float dot_i8_f32(const int8_t* w, const float* x, int64_t K) {
    // Four independent accumulators: an FMA takes ~4 cycles to finish, so with
    // a single accumulator each FMA would wait for the previous one.
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int64_t k = 0;
    for (; k + 32 <= K; k += 32) {
        __m256i w32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k)); // 32 x int8
        __m128i lo = _mm256_castsi256_si128(w32);
        __m128i hi = _mm256_extracti128_si256(w32, 1);
        a0 = _mm256_fmadd_ps(i8x8_to_f32(lo),                   _mm256_loadu_ps(x + k),      a0);
        a1 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128(lo, 8)), _mm256_loadu_ps(x + k + 8),  a1);
        a2 = _mm256_fmadd_ps(i8x8_to_f32(hi),                   _mm256_loadu_ps(x + k + 16), a2);
        a3 = _mm256_fmadd_ps(i8x8_to_f32(_mm_srli_si128(hi, 8)), _mm256_loadu_ps(x + k + 24), a3);
    }
    float sum = hsum(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
    for (; k < K; ++k) sum += static_cast<float>(w[k]) * x[k];   // leftover tail
    return sum;
}
```

The four accumulators are the one non-obvious line. A fused multiply-add takes about 4 cycles to produce its
result. With one accumulator, each FMA has to wait for the previous one to finish, and the loop runs at a quarter of
the speed the hardware allows. Four independent chains keep the FMA units busy. Each thread takes a band of output
rows; every weight byte is read exactly once.

**Prompts ($M > 1$), compute-bound: dequantize a tile, then use BLAS.** Converting a 256-row tile of weights to
float32 gives a block small enough to stay in the cache (256 × 896 floats is under 1 MB), and the optimised float32
matmul (MKL) runs on it. The full float32 matrix never exists, and the conversion is small next to the matmul.

**Checked** against an exact `x @ (q × scale)ᵀ`: relative error about **10⁻⁷**, float rounding only. Kernel alone,
4 threads:

| Matrix | M | float32 | Ember int8 | Speed-up |
|---|---|---|---|---|
| Output layer 151936×896 | 1 | 26.5 ms | **8.4 ms** | **3.15×** (the RAM's speed limit) |
| MLP 4864×896 | 1 | 0.26 ms | 0.17 ms | 1.5× (fits in cache, so less to gain) |
| MLP 4864×896 | 256 | 13.2 ms | 15.5 ms | 0.85× |
| MLP 4864×896 | 3 | 0.41 ms | 1.49 ms | 0.28× |

The last row shows a gap: for 2–4 rows, the tile path did a whole tile's conversion for almost no arithmetic. Rows
up to 4 now use the decode kernel instead (and Chapter 8 replaces that with a kernel built for small batches).

And the model, with only the weights rounded:

| Model | float32 perplexity | int8 (W8A16) | Weights in RAM |
|---|---|---|---|
| SmolLM2-135M | 19.213 | **19.232 (+0.1%)** | 0.54 → **0.16 GB** |
| Qwen2.5-0.5B | 18.877 | **18.893 (+0.08%)** | 1.98 → **0.63 GB** |

A tenth of a percent: the quality cost of int8 weights is negligible, and the weights take 3.1–3.4× less RAM.

## 6.6 The bottleneck moved

Whole-model speed, 4 threads:

| Model | Prefill, float32 → int8 | Decode, float32 → int8 |
|---|---|---|
| SmolLM2-135M | 460 → 439 tok/s | 31.9 → 37.1 tok/s (1.16×) |
| Qwen2.5-0.5B | 162 → 154 tok/s | **9.4 → 21.5 tok/s (2.3×)** |

The weights shrank 3×, the output-layer kernel was 3.15× faster, and the model was 2.3× faster for Qwen and only
1.16× for SmolLM2. That is **Amdahl's law**: speeding up one part only helps by that part's share of the time. The
profile of an int8 decode step shows where the rest went:

| | SmolLM2 int8 | Qwen2.5-0.5B int8 |
|---|---|---|
| ms per token | 38.7 | 56.5 |
| int8 matmul calls (kernel + wrapper) | 22.8 ms (59%) | 42.4 ms (75%) |
| other ops (norm, RoPE, attention) | 9.9 ms (26%) | 9.3 ms (16%) |
| Python glue | 6.0 ms (15%) | 4.8 ms (9%) |

The matmuls ran at only 7–15 GB/s, well below the 21 GB/s the RAM allows, because there were **many small calls**:
SmolLM2 makes 30 layers × 7 matmuls + 1 = 211 per token, and each pays fixed costs (the Python wrapper, waking 4
threads, splitting and joining the work).

A profiling note from this step: the C++ function wasn't registered with PyTorch's profiler, so its time first showed
up as "Python overhead". Labelling it explicitly with `record_function` fixed the picture. A profiler only sees what
it's told about.

## 6.7 Fewer, bigger matmuls: fusion

Step 15 attacked the call count. Three matmuls read the same input: Q, K and V. Two more do too: gate and up. Stack
their weight rows into one matrix and each group becomes one call, with the output split afterwards:

- `wqkv`: Q, K and V stacked (vLLM calls the same thing `qkv_proj`);
- `w_gate_up`: gate and up stacked (`gate_up_proj`).

That is 7 → 4 matmul calls per layer. With per-row scales, stacking rows changes no number at all; float32 still
matched Hugging Face (3.1 × 10⁻⁵ and 3.5 × 10⁻⁵ on the two models). This is why Chapter 2's code reads `L.wqkv` and
`L.w_gate_up`.

| Model | int8 decode before | after |
|---|---|---|
| SmolLM2-135M | 37.1 tok/s | **50.8 tok/s (+37%)** |
| Qwen2.5-0.5B | 21.5 tok/s | 20.4 tok/s (no change, within noise) |

Fusion helped the small model, where per-call overhead was a large share, and did nothing measurable for Qwen, whose
bigger matrices already amortised it.

### A testing lesson

The int8 test's first version compared the top-1 token at every position of a 12-token prompt, float32 against int8,
and failed: 83% agreement on SmolLM2, two tokens out of twelve. Was the kernel wrong? Measured on 512 tokens of real
text:

| | Top-1 agreement | KL divergence | float32's top-1 vs top-2 gap at the flipped tokens |
|---|---|---|---|
| SmolLM2 int8 | 95.5% | 0.0036 | **0.016** (0.358 on average) |
| Qwen2.5-0.5B int8 | 96.5% | 0.0034 | **0.013** (0.307 on average) |

Tokens only flipped where float32 itself was almost undecided: the top two probabilities were 0.016 apart, against
0.36 on average. Rounding nudged a near-tie the other way, which is harmless. The test was too small to mean
anything: two near-ties in twelve tokens is bad luck, not a bug.

So `test_int8_close_to_float32` now scores 512 tokens and checks the **KL divergence** too:

$$
D_{\text{KL}}(P \,\|\, Q) = \sum_i P_i \log \frac{P_i}{Q_i}
$$

It compares the whole probability distribution, not just its top entry, so it measures how much the model changed
rather than whether a coin-flip landed the same way. Top-1 agreement and KL divergence over hundreds of tokens became
the standard accuracy check for every later approximation in this book (int8 prompts, 4-bit weights, the interleaved
layout).

## 6.8 Threads, again: fast cores and slow cores

With int8, each weight byte needs more CPU work (widen, convert, multiply), so Step 16 re-ran the thread sweep
(Qwen2.5-0.5B int8):

| Threads | Prefill | Decode |
|---|---|---|
| **2** | **200 tok/s** | **29.4 tok/s** |
| 4 | 145 tok/s | 23.0 tok/s |
| 6 | 172 tok/s | 22.0 tok/s |
| 8 | 160 tok/s | 22.2 tok/s |

Two threads beat four by 28%. `lscpu -e` explained it: CPUs 0–3 are the 2 P-cores (4.6 GHz, two hyper-threads each)
and CPUs 4–11 are the 8 E-cores (3.4 GHz). Pinning the process with `taskset`:

| Pinned to | Decode | Effective bandwidth |
|---|---|---|
| 2 threads on the 2 P-cores | **31.7 tok/s** | **20.1 GB/s** (≈ the RAM limit) |
| 4 threads on the P-cores (with hyper-threads) | 27.2 tok/s | 17.2 GB/s |
| 2 threads on 2 E-cores | 15.1 tok/s | 9.6 GB/s |

The work is split into equal shares, so every layer waits for the slowest thread. With 4 threads, two shares run on
hyper-threads that share a P-core's arithmetic units, and finish last; with E-cores in the mix, those finish last.
Chapter 5's float32 sweep had shown the same pattern (2 threads at 9.7 tok/s, 4 at 9.1), and it was put down to noise.
The build log's lesson: **when the same "noise" shows up twice, look for a cause.**

**Change:** `detect_threads()` reads `/sys/devices/system/cpu`, counts the physical cores running at the highest
maximum frequency, and uses one thread per performance core: **2** on this laptop (override with `--threads`). Qwen2.5-
0.5B int8 now decoded at **~30 tok/s, 3.2× the 9.4 tok/s float32 managed at the start of the stage.**

## 6.9 The real payoff: a better model

Quantization's biggest win isn't speed. It's fitting a better model. Qwen2.5-1.5B-Instruct is 3.1 GB in bfloat16
and would need ~6.2 GB of RAM in float32. In int8 it needs 1.78 GB (Step 17):

| | Qwen2.5-0.5B int8 | **Qwen2.5-1.5B int8** |
|---|---|---|
| RAM for weights | 0.63 GB | **1.78 GB** (float32 would be ~6.2 GB) |
| Perplexity | 18.89 | **10.37** |
| Decode | ~29 tok/s | **10.6 tok/s** (18.8 GB/s: at the RAM limit again) |
| Prefill | ~140–190 tok/s | ~40–58 tok/s |
| Time to first token (~50-token prompt) | 0.3–0.6 s | 1.0–1.4 s |

The same questions, greedy decoding:

| Question | 0.5B | 1.5B |
|---|---|---|
| "3 pens for $2, cost of 12?" | $24 ✗ | **$8 ✓**, with correct reasoning |
| Write a palindrome function | started well, cut off at 160 tokens | ✓ correct (its example comment is wrong for punctuated input) |
| "What is a KV cache?" | ✗ confuses it with a key-value database | ✗ the same mistake |

The 1.5B model in int8 decodes at about the speed the 0.5B model managed in float32 at the start of the stage, with
far better answers. Its decode runs at 18.8 GB/s, so it is at the memory wall again: from here on, decode only gets
faster with fewer bytes per weight (4-bit, Chapter 13).

And the bigger model exposed the next weak spot. At ~45 tokens per second of prefill, a 2,000-token conversation
waits ~45 s before the first word. Worse, the chat CLI and the server **re-processed the whole conversation on every
turn**. That is exactly what prefix caching fixes, in Chapter 7.

## 6.10 Looking back: the bytes or the kernel?

Many steps later (2026-12-16), one question from this chapter was answered properly: was int8's 3× decode speed-up
due to *storing* fewer bytes, or to *our kernel*? `experiments/int8_attribution.py` runs the same matmuls five ways in
one process: Qwen2.5-0.5B, 2 threads, 64 tokens after a 128-token prompt, median of 3. B, C and D use exactly the same
int8 numbers. The laptop was busy that day, so the numbers are best compared with each other, not with older tables.

| | how the int8 matmul is done | weights | decode tok/s | vs float32 | GB/s read |
|---|---|---|---|---|---|
| A | float32 weights (PyTorch, MKL) | 1.98 GB | 8.29 | 1.00× | 16.4 |
| B | int8 stored, rebuilt as float32 on every call | 0.63 GB | 1.01 | 0.12× | |
| C | int8, PyTorch's built-in int8 kernel | 0.63 GB | 3.31 | 0.40× | 2.1 |
| D | int8, **our AVX2 kernel** (6.5) | 0.64 GB | **25.14** | **3.03×** | 16.1 |

Perplexity: float32 19.890, int8 19.990 (+0.50%, the same int8 numbers whichever kernel runs).

**Storage sets the ceiling, the kernel reaches it.** D reads memory at the same ~16 GB/s as float32, so its 3.03× is
exactly the 3.1× fewer bytes. Fewer bytes alone are worth nothing. Rebuilding the float copy on every call is 8× *slower*
than float32, and PyTorch's own int8 kernel, not tuned for one row on this CPU, is 2.5× slower. The gain exists only
when a kernel reads the int8 weights directly at full memory speed.

## Summary

- Symmetric per-row int8: scale = max|w| / 127; error ≤ half a step; quantize while loading.
- Dequantizing to a float copy was 10× slower than float32; PyTorch's built-in int8 kernel had no fast path here;
  FBGEMM was fast but rounded activations and wrecked perplexity (19.2 → 55.0).
- Fake quantization isolated the cause: weight rounding +0.03–0.08%, activation rounding +3–4%, plus 16-bit overflow
  and one scale per block in FBGEMM. Activations have outliers; weights don't.
- Ember's own W8A16 AVX2 kernel: 3.15× on the output layer, perplexity +0.1%. Single-matrix benchmarks must not fit
  in the cache.
- Amdahl's law: 2.3× on Qwen, 1.16× on SmolLM2 at first. Fusing Q/K/V and gate/up cut calls from 7 to 4 per layer
  (+37% on SmolLM2).
- Test approximations with KL divergence and top-1 agreement over hundreds of tokens; near-ties flip harmlessly.
- One thread per P-core: 2 threads beat 4 by 28%. Qwen2.5-0.5B decode: 9.4 → ~30 tok/s.
- Looking back (6.10): the 3× is exactly the 3.1× fewer bytes, reached only because the kernel reads int8 at full
  memory speed. Without such a kernel, int8 storage is 2.5–8× slower than float32.
- Int8 fits Qwen2.5-1.5B in 1.78 GB: perplexity 10.37 vs 18.89, and better answers.

**Next:** Chapter 7 stops re-reading the whole conversation every turn: prefix caching.
