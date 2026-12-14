---
title: "Beating llama.cpp on prompts: the interleaved layout"
summary: Why prompts were 1.5–1.7× slower than llama.cpp at 7B - two cache hypotheses measured and rejected, the real cause found by counting instructions, an 8-row interleaved weight layout that made the kernel 2.3× faster, a decode check that failed by 5% because of bytes, and prompts ending 1.2–1.4× faster than llama.cpp at every model size.
---

> **What you'll learn in this chapter**
>
> - How to test a performance hypothesis before writing any fix
> - Cache hierarchy and working sets, and how to tell when they *aren't* the problem
> - Counting "useful" instructions against overhead instructions, and predicting a speed-up from it
> - Interleaving weight rows so one register holds 8 different outputs
> - Repacking at load time without doubling memory
> - Why one extra byte in 19 decides decode speed
> - How to check a surprising number against the laptop's temperature

> **Key concepts**
>
> - **Cache hierarchy (L1, L2, L3):** small, fast memories between the cores and RAM. On this CPU each P-core has
>   1.25 MB of L2, and each group of 4 E-cores *shares* 2 MB.
> - **Working set:** the data a loop keeps reusing. If it is bigger than the cache, every reuse comes from slower memory
>   ("thrashing").
> - **Cache blocking (tiling over k):** splitting a long dot product into slices whose working set fits in the cache.
> - **Instruction mix:** what share of a kernel's instructions do the real work (here, `vpdpbusd`) and what share is
>   conversion, scaling and bookkeeping.
> - **Weight repacking:** rearranging the weights once, at load time, into the order the kernel reads them.
> - **Interleaved layout (x8):** 8 weight rows stored together so each 32-bit lane of a register belongs to a
>   different row.

## 15.1 The gap grows with the model

At the end of Chapter 14, decode matched llama.cpp. Prompts didn't, and the gap grew with the model:

| Model | Prompt 1,024: Ember / llama.cpp | Ember is slower by |
|---|---|---|
| Qwen2.5-1.5B | 62.0 / 85 tok/s | 1.4× |
| Qwen2.5-3B | 28.7 / 36.8 tok/s | 1.3× |
| Qwen2.5-7B | 14.5 / 21.4 tok/s | 1.5× (1.7× at 256 tokens) |

Something got worse as models grew. The goal for Step 47: **the 7B 1,024-token prompt from 14.5 to at least 20 tok/s**,
without slowing 1.5B or 3B. The rule, set first: **measure before fixing**, then change one thing at a time,
interleaved A/B, and **keep a change only if it is at least 5% faster** and the kernel tests pass.

## 15.2 Two cache hypotheses, both wrong

**Hypothesis 1: the working set outgrows L2.** Chapter 13's prompt kernel has each task unpack 16 weight rows
(16 × k bytes) and multiply them against blocks of 32 input rows (32 × k bytes), so each core's working set is
48 × k bytes. For the MLP's down projection, k is the MLP width:

| Model | Down-projection k | Working set per core | × 4 E-cores sharing one 2 MB L2 |
|---|---|---|---|
| 1.5B | 8,960 | 430 KB | 1.7 MB (fits, just) |
| 3B | 11,008 | 528 KB | 2.1 MB (just over) |
| 7B | 18,944 | 909 KB | 3.6 MB (far over) |

This predicts that at 7B the down projection keeps re-reading its inputs from L3 or RAM, so its speed should drop at 7B
while the attention matrices (k = 1,536–3,584) stay steady.

**Measured** (`w4a8_prefill_speed.py --all --no-w8`, m = 256):

| Model | Down projection | Gate / up |
|---|---|---|
| 1.5B | 156 GMAC/s | 171 |
| 3B | 135 | 167–176 |
| 7B | 126 | 133–160 |

The down projection does slow with size, but only ~20%. That isn't enough to explain 1.5–1.7×.

**Where does a whole 7B prompt spend its time?** A profile of the Rust layers for one 1,024-token prompt:

| Phase | Time (cool) | Share |
|---|---|---|
| gate_up matmul | 34.2 s | 52.5% |
| down matmul | 19.2 s | 29.4% |
| qkv matmul | 4.8 s | 7.3% |
| o matmul | 3.3 s | 5.1% |
| attention | 2.5 s | 3.8% |
| SiLU, norms, RoPE | 0.9 s | 1.4% |
| outside the layers | 0.3 s | 0.4% |
| **total** | **65.1 s = 15.7 tok/s** | |

**Matmuls are 94% of the time**, so nothing else is worth touching. Running the same prompt again straight away took
83.0 s: **27% slower from heat alone**, with the same shares. In the model, gate_up ran at ~114 GMAC/s and down at
~102. llama.cpp's 21.4 tok/s implies 140+.

**Hypothesis 2: the 1,024 input rows don't fit in L2.** If so, speed should fall as the number of input rows m grows.
An interleaved sweep:

| m | 128 | 256 | 512 | 1,024 |
|---|---|---|---|---|
| gate (GMAC/s) | 135 | 134 | 113 | 141 |
| down (GMAC/s) | 109 | 114 | 119 | 118 |

No trend with m. **Neither cache hypothesis explains the gap.** Both would have led to plausible-looking fixes (cache
blocking over k, smaller input blocks) that would have changed little. Measuring first saved that work.

## 15.3 The real cause: the instruction mix

What's left is the kernel's arithmetic itself. Chapter 13's register tile holds **32 consecutive values of one weight
row** in a register. So every `vpdpbusd` (one sub-block of one row × one input row) produces a sum that belongs to a
single output, with its own scale, and needs its own float conversion:

```
per vpdpbusd (32 multiply-adds, the useful work):
    convert int32 -> float      \
    multiply by the scale        >  3 float ops of overhead
    FMA into the accumulator    /
```

**3 float ops per integer op.** Only a quarter of the vector work is multiply-adds. On the E-cores (8 of the 10 cores)
everything shares two 128-bit vector ports, so overhead costs even more there.

**What llama.cpp does instead.** Its "repacked" Q4_K (`block_q4_Kx8`) interleaves 8 weight rows at load time, so **one
register holds 4 values from each of 8 rows**, one row per 32-bit lane. An input row's 4 matching values are
*broadcast* to all 8 lanes. Then each lane accumulates a **different output**: no horizontal sums, and the float work
(convert, scale, FMA) happens once per sub-block for all 8 rows at once.

```
before: one register = 32 values of row r          -> 1 output per vpdpbusd
after:  one register = 4 values of rows r..r+7     -> 8 outputs per vpdpbusd
```

## 15.4 A standalone prototype

**Design, `Q4Kx8`** (Step 48): for each group of 8 weight rows and each 256-value super-block:

- **Quants, 4 bits as in the file.** For each 32-value sub-block, 4 chunks of 32 bytes. Byte `4·row + p` of chunk c holds
  value `8c + p` of that row in its low nibble and value `8c + 4 + p` in its high nibble. One load, an AND and a shift
  give two registers of "4 values × 8 rows".
- **Scales and mins pre-decoded** from their 6-bit packing: `sc[8 sub-blocks][8 rows]`, `mn[8][8]` as bytes, plus `d[8]`
  and `dmin[8]` as float32. That is 24 bytes per row per super-block instead of 16: **+5.6% memory** for Q4_K tensors.

**Kernel:** a tile of 4 input rows × 8 weight rows, with one register of 8 outputs per input row. Per sub-block:

- 4 weight loads → 8 nibble registers;
- for each input row, 8 `vpdpbusd`, each against 4 input bytes broadcast to all lanes, summed in int32;
- then per input row: one convert, × ($d \cdot \text{sc}$ for 8 rows × the input's scale), FMA, minus $d_{\min}
  \cdot \text{mn}$ × the input's rounded sum.

That is **~2 vector ops per `vpdpbusd` instead of ~4**, with the same rounded inputs (one scale per 32) and the same
math. Results equal the old kernel apart from the order of float additions.

**Decision bar, set before measuring: ≥ 1.3× on the standalone kernel**, or integrating it isn't worth the extra
memory and code.

**Tests:** `x8_matches_the_q4k_definition` compares against the scalar definition (`kquants::dot_q8_scalar`) for
m = 1, 3, 4 and 7. A planted bug (a wrong value in the high nibble) makes it fail.

**Speed** (`experiments/q4k_x8_speed.py`, real 7B layer-0 weights, 3 interleaved rounds, medians, on AC):

| Matrix | m | Chapter 13 kernel | x8 kernel | Speed-up | Max difference |
|---|---|---|---|---|---|
| attn_q [3584 × 3584] | 256 | 125 GMAC/s | **303** | **2.43×** | 6.7e-7 |
| attn_q | 1,024 | 131 | **297** | **2.28×** | 1.0e-6 |
| ffn_gate [18944 × 3584] | 256 | 131 | **313** | **2.39×** | 3.3e-6 |
| ffn_gate | 1,024 | 128 | **294** | **2.29×** | 2.9e-6 |

(Both include rounding the inputs. Differences are relative to the largest output: float summation order only.)

**2.3–2.4×, far above the bar**, and close to what the instruction count predicted (about 4 → 2 ops per
`vpdpbusd`). At ~300 GMAC/s the matmuls would run about 2× faster than llama.cpp's whole-prompt rate implies.

## 15.5 One layout for prompts *and* decode

Integrating it raised a constraint. Decode can't keep the old layout alongside the new one: two copies would double
RAM. So the new layout had to be at least as fast for decode too. **Bar: ≥ 0.97× the lean Chapter 14 kernel**, at
m = 1.

**First decode check** (7B, 7 interleaved rounds, GB/s of the file's bytes):

| Matrix | Lean kernel | x8 | Ratio |
|---|---|---|---|
| attn_q [3584 × 3584] (7 MB, stays in L3 when repeated) | 49.9 | 83.0 | 1.66 |
| ffn_gate [18944 × 3584] (38 MB, from RAM) | 20.7 | 19.9 | 0.96 |
| ffn_up | 21.0 | 19.9 | 0.95 |

When the matrix comes from RAM, x8 misses the bar by a little, and the reason is **bytes, not code**. The layout stores
152 bytes per row per super-block against the file's 144 (+5.6%), and decode reads every byte once:
19.9 × 1.056 = 21.0 GB/s actually read, the same as the lean kernel.

**Fix: make the layout exactly as compact as the file.**

- `d` and `dmin` stay float16, converted 8 at a time with one F16C instruction (`_mm256_cvtph_ps`).
- The 12 bytes of packed 6-bit scales and mins stay packed, stored "byte b of all 8 rows" (12 × 8 bytes), and are
  decoded per super-block for all 8 rows at once with a few byte-wise AND, shift and OR operations (llama.cpp's
  `get_scale_min_k4` rule, vectorized).

The final group layout, from the top of `rust/src/x8.rs`:

```text
d[8] f16 | dmin[8] f16 | scales[12 bytes][8 rows] | quants[8 sub-blocks][4 chunks][32]
= 1152 bytes = 8 × 144: exactly the file's size
```

And the heart of the kernel, for one sub-block `s`:

```rust
let ws = _mm256_mul_ps(d, sc);        // d * sc for 8 rows at once
let wm = _mm256_mul_ps(dmin, mn);     // dmin * mn for 8 rows
for c in 0..4 {
    let w = _mm256_loadu_si256(q.add(32 * c) as *const __m256i);
    let lo = _mm256_and_si256(w, nib);                              // 4 values x 8 rows
    let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(w), nib);      // 4 more x 8 rows
    for r in 0..R {
        let x = a.q.as_ptr().add((i0 + r) * k + 32 * sb + 8 * c);
        let x0 = _mm256_set1_epi32((x as *const i32).read_unaligned());       // broadcast
        let x1 = _mm256_set1_epi32((x.add(4) as *const i32).read_unaligned());
        isum[r] = _mm256_dpbusd_avx_epi32(isum[r], lo, x0);
        isum[r] = _mm256_dpbusd_avx_epi32(isum[r], hi, x1);
    }
}
for r in 0..R {   // float work: once per sub-block, for all 8 outputs together
    let sx = _mm256_set1_ps(*a.scale.get_unchecked((i0 + r) * k / 32 + sb));
    let s32 = _mm256_set1_ps(*a.sum32.get_unchecked((i0 + r) * k / 32 + sb));
    acc[r] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[r]), _mm256_mul_ps(ws, sx), acc[r]);
    acc[r] = _mm256_fnmadd_ps(wm, s32, acc[r]);
}
```

Eight `vpdpbusd` per input row per sub-block, then *one* convert and two FMAs that serve 8 outputs. That is the whole
idea.

### A heat check before trusting the number

The first re-measurement ran at 97 °C and gave 1.15× and 0.82× for two matrices of *identical shape*. Identical shapes
can't differ by 40% for a real reason, so that was noise. After the laptop cooled to 62 °C, 15 interleaved rounds:

| Matrix | Lean kernel | x8 (compact) | Ratio |
|---|---|---|---|
| attn_q (in cache) | 57.5 GB/s | 88.7 | 1.54 |
| ffn_gate (from RAM) | 20.1 | 20.7 | **1.03** |
| ffn_up (from RAM) | 19.5 | 20.2 | **1.04** |

Decode bar met, and the prompt speed-up holds with the compact layout (attn_q 2.29–2.43×, gate 1.95–2.42×). **One
layout serves both prompts and decode.**

## 15.6 Into the engine

**Rust:**

- `Format::Q4Kx8` gets internal type id **1012**, deliberately not a ggml id, so it can't clash with a real file.
- Its bytes per row equal Q4_K's, so the packed buffer reshaped to [n, row bytes] passes every existing size check.
- `linear_q8` and `dequantize` hand it to `x8.rs`; the row-by-row code paths refuse it explicitly (`unreachable!`).
- Decode-sized calls (m ≤ 4) use the spinning pool from Chapter 14; prompts use rayon.
- New test: dequantizing the repacked weights gives **bit-identical** floats to the original Q4_K.

**Python, at load:**

- Q4_K matrices with n divisible by 8 are repacked once (`quant.repack`).
- Then `GGUFTensor.release()` gives the file's pages back to the operating system with
  `madvise(MADV_DONTNEED)`, so RAM holds **one copy**.
- Embedding tables aren't repacked (rows are looked up, not multiplied), and neither is a tied output layer, which
  shares the embedding's bytes.
- `Transformer.load(..., repack=False)` keeps the file layout, for comparisons.

**Checks:**

- All 12 Rust tests, `test_ggml_quants`, `test_rust_kernels` and `test_gguf_model` pass. Rust layers against
  PyTorch: KL 0.0052.
- Packed against the original float model: KL 0.217, top-1 81.7%, against 0.216 and 82.5% before (rounding noise;
  same math).
- **7B load time 1.8 s** (was 0.2 s: the repack). **Peak memory unchanged at 4.87 GB**, so the release works.
- First real answer: the 39-token prompt runs at **29.4 tok/s (was 15.8)**, decode 4.0 tok/s, and the answer is
  correct.

**Quality, unchanged** (same math; only the order of float additions differs):

| Check | Before (Chapters 12–13) | After |
|---|---|---|
| 7B vs llama.cpp, KL (512 tokens) | 0.0038 | 0.0036 |
| 7B vs llama.cpp, same top token | 99.2% | 98.6% |
| 7B perplexity on those tokens (llama.cpp: 1.783) | — | 1.777 |
| 1.5B perplexity (evaluation text) | 13.698 | 13.699 |

## 15.7 The result

`vs_llama_cpp_speed.py --file-layout` runs **three engines in one process**: Ember repacked, llama.cpp, and Ember with
the file layout. The first engine rotates each round; 3 rounds, medians, on AC:

| Model | Engine | Prompt 256 | Prompt 1,024 | Decode |
|---|---|---|---|---|
| 1.5B | **Ember, repacked** | **109.3** | **89.4** | 16.4 |
| | llama.cpp | 83.1 | 73.5 | 17.0 |
| | Ember, file layout | 61.7 | 55.2 | 16.2 |
| 3B | **Ember, repacked** | **52.8** | **46.0** | **9.4** |
| | llama.cpp | 37.4 | 37.0 | 9.0 |
| | Ember, file layout | 29.9 | 28.5 | 8.5 |
| 7B | **Ember, repacked** | **18.2** | **20.7** | 3.9 |
| | llama.cpp | 14.5 | 15.7 | 4.2 |
| | Ember, file layout | 12.2 | 12.8 | 4.0 |

(The 7B run was hot after the previous runs, so its absolute numbers are lower than cooler ones: llama.cpp did 21–23
tok/s in cooler runs, as in the table in 15.1. The ratios are what interleaving makes trustworthy.)

- **Prompts: 1.6–1.8× faster than before, and 1.2–1.4× faster than llama.cpp at every size.** At the start of this
  chapter Ember was 1.3–1.7× *slower*. The gap is closed and reversed.
- **Decode: within noise** of before and of llama.cpp (±5%). Single rounds swung 3.5–4.4 tok/s for every engine at 7B.
- Same answers, one copy of the weights in RAM, 1.6 s more to load the 7B.

## 15.8 Lessons

1. **Measure before fixing.** Two cache hypotheses were plausible and wrong. Counting instructions per useful operation
   found the real cause, and predicted the speed-up: about 4 → 2 ops per `vpdpbusd`, measured 2.3–2.4×.
2. **Byte counts decide decode.** A layout 5.6% bigger was 5% slower at decode until it was made exactly as compact as
   the file.
3. **Check the heat before trusting a surprising number.** At 97 °C, two identical-shape matrices gave 1.15× and 0.82×.
   After cooling, 1.03× and 1.04×.

**Not done yet** (only if a profile says it's worth it): the same layout for Q6_K. In Q4_K_M files that is half the down
projections, `attn_v` and the output layer.

## Summary

- Prompts were 1.3–1.7× slower than llama.cpp, worst at 7B. Matmuls were 94% of a 7B prompt.
- Two cache hypotheses (the working set outgrowing L2, too many input rows) were measured and rejected.
- The real cause was the instruction mix: 3 float ops per `vpdpbusd`, because each register held one row.
- Interleaving 8 rows per register (one row per lane) makes each `vpdpbusd` serve 8 outputs and halves the overhead:
  2.3–2.4× faster matmuls.
- The layout had to be byte-for-byte as compact as the file, or decode lost 5%. Repacked once at load, with the file's
  pages released: one copy in RAM.
- Final: prompts 1.2–1.4× faster than llama.cpp at 1.5B, 3B and 7B; decode level with it; same answers.

**Next:** Chapter 16 packages Ember so it runs with one `docker run` on any x86 machine, and checks that portability
doesn't cost speed.
