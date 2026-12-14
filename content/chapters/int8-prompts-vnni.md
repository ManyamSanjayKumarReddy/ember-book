---
title: Int8 prompts with AVX-VNNI
summary: Making prompt processing 2-2.6x faster - proving first that rounding activations to int8 can be accurate (it failed in Chapter 6), a VNNI kernel built around register blocking and an unsigned-byte trick, a mystery slowdown that turned out to be idle cores clocking down, whole layers in one Rust thread pool, and why approximate math must be tested by accuracy, not equality.
---

> **What you'll learn in this chapter**
>
> - What AVX-VNNI's `vpdpbusd` does, and why it is 4× the arithmetic of float FMA
> - How to decide whether an approximation is accurate enough *before* writing the fast kernel
> - Why one activation scale per row still loses 3.5% perplexity, and why one per 128 values loses only 0.5%
> - The +128 trick that lets signed activations use an unsigned-times-signed instruction, exactly
> - Register blocking: how many independent sums keep a multiply unit busy, and how to check the assembly
> - Why a 2.7× faster kernel gave only 1.5–2× end to end: cores going to sleep between kernel calls
> - Running whole transformer layers in Rust, attention included, so the cores never wait for another thread pool
> - Rounding is discontinuous: test approximate math by accuracy, not equality; and what batch invariance costs

> **Key concepts**
>
> - **AVX-VNNI:** "vector neural network instructions"; `vpdpbusd` multiplies 32 unsigned bytes by 32 signed bytes
>   and adds each group of 4 products into one of 8 32-bit integers.
> - **W8A8:** int8 weights *and* int8 activations, so the multiply itself is integer.
> - **Group-wise activation scales:** one scale per 128 (or 32) consecutive values of a row.
> - **Register blocking / microkernel:** computing a small block of outputs at once so each loaded value is reused
>   from registers.
> - **Latency vs throughput (of an instruction):** cycles until one result is ready vs how many can start per cycle.
> - **Batch invariance:** a request getting bit-identical results whatever else is in its batch.

## 11.1 The idea, and the doubt

Prompt processing multiplies many input rows by each weight row, so it is limited by arithmetic (Chapter 10). The
laptop's CPU has an instruction made for exactly this: AVX-VNNI's `vpdpbusd` does **32 int8 multiply-adds per
instruction**, four times what a float32 FMA does, and all 10 cores support it.

The catch is that it needs **int8 activations** too: W8A8. Chapter 6 tried W8A8 with FBGEMM, and perplexity went
from 18.9 to 55. Its diagnosis named two causes: 16-bit overflow in FBGEMM's instruction choice, and **one scale for
the whole activation matrix**, so one outlier token squeezed every other token's precision. VNNI accumulates
straight into 32-bit integers, so the overflow is gone. The scale is a design choice. Could W8A8 be accurate with
better scales?

The plan put accuracy before speed (Step 33): **simulate W8A8 exactly in PyTorch first**, and write the kernel only if
it stays within about 1% perplexity of W8A16.

## 11.2 Accuracy first: a simulation

"Fake quantization" again (Chapter 6): round each activation group to int8 with its own scale, multiply, and compare.
Integer accumulation is exact, so this gives the same numbers the real kernel will. Qwen-0.5B with int8 weights,
4,096 tokens, KL divergence and top-1 agreement measured against W8A16 (`experiments/w8a8_accuracy.py`):

| Activation scale | Layers using W8A8 | Perplexity | KL | Top-1 |
|---|---|---|---|---|
| — | none (W8A16, today) | 18.880 | 0 | 100% |
| per row | all | 19.544 (+3.5%) | 0.0383 | 88.4% |
| per row | all except `down` and the output layer | 19.125 (+1.3%) | 0.0177 | 93.0% |
| per row | `down` only | 19.192 (+1.7%) | 0.0128 | 92.7% |
| **per 128 values** | **all** | **18.972 (+0.49%)** | **0.0056** | 94.5% |
| per 128 values | all except `down` and the output layer | 18.926 (+0.24%) | 0.0022 | 96.8% |
| per 32 values | all | 18.917 (+0.20%) | 0.0018 | 97.3% |

Three findings:

1. **One scale per row, and no overflow: +3.5%, not ×3.** That confirms Chapter 6's diagnosis: FBGEMM's damage came
   from overflow and from one scale for the whole matrix.
2. **One scale per row still isn't enough.** Inside a single token, a few channels are far larger than the rest:
   **activation outliers**. They set the scale for the whole row and leave every other value with only a few of the
   255 levels. The input to `down` (after SwiGLU) suffers most.
3. **Group scales fix it.** One scale per 128 consecutive values keeps an outlier's damage inside its own group. All
   layers in W8A8 with group 128: **+0.49% perplexity**, KL 0.0056, about the same as rounding the *weights* to int8
   cost in Chapter 6. Group 32 is better still (+0.20%) but needs four times as much scale handling in the kernel.

**Decision:** W8A8 with **group-128 activation scales**, for **prefill only**. Decode stays W8A16: it is
memory-bound, so int8 activations wouldn't make it faster, only less accurate. The output layer stays W8A16 too
(prefill only needs the last token's logits). A check on the 1.5B model, 2,048 tokens: W8A16 9.189 → W8A8 **9.249
(+0.65%)**, KL 0.0067. Within the 1% bar. Write the kernel.

## 11.3 The VNNI kernel

The kernel is `rust/src/w8a8.rs`. With per-row weight scales $s^w_n$ and per-group activation scales
$s^x_{m,g}$, the output is

$$
\text{out}[m, n] = s^w_n \sum_{g} s^x_{m,g} \sum_{k \in g} x^q_{m,k}\, q_{n,k}
$$

The inner sum is pure int8 × int8 integer arithmetic, done by VNNI; the scales are applied once per group.

### The +128 trick

`vpdpbusd` multiplies **unsigned** bytes by **signed** bytes. Activations are signed (−127…127). So they are stored
shifted, $u = x^q + 128$ (1…255), and the shift is removed exactly afterwards:

$$
\sum_{k \in g} u_k\, q_{n,k} = \sum_{k \in g} x^q_k\, q_{n,k} + 128 \sum_{k \in g} q_{n,k}
$$

The second term depends only on the weights, so the per-group weight sums $\sum_{k \in g} q_{n,k}$ are computed
**once**, when the model loads (about 3% more memory), and subtracted at the end. Exact integer arithmetic throughout.

### Register blocking

`vpdpbusd` takes about 5 cycles to produce its result, and the core can start 2 per cycle. So roughly **10
independent sums** must be in flight at all times, or the unit sits idle waiting for its own previous results. The
microkernel computes a block of **5 input rows × 2 weight rows = 10 accumulators**:

```rust
/// Input rows per microkernel call.
pub const MR: usize = 5;
/// Weight rows per microkernel call. MR * NR = 10 independent accumulators:
/// vpdpbusd takes ~5 cycles to produce a result and 2 can start per cycle, so
/// ~10 must be in flight to keep the unit busy.
pub const NR: usize = 2;
```

```rust
#[target_feature(enable = "avx2,fma,avxvnni")]
pub unsafe fn block<const R: usize, const C: usize>(
    x: [*const u8; R], w: [*const i8; C], sx: [*const f32; R], groups: usize, group: usize,
) -> [[f32; C]; R] {
    let mut facc = [[_mm256_setzero_ps(); C]; R];
    for g in 0..groups {
        let mut iacc = [[_mm256_setzero_si256(); C]; R];
        let mut off = g * group;
        let end = off + group;
        while off < end {
            unsafe {
                let wv: [__m256i; C] =
                    std::array::from_fn(|j| _mm256_loadu_si256(w[j].add(off) as *const __m256i));
                for i in 0..R {
                    let xv = _mm256_loadu_si256(x[i].add(off) as *const __m256i);
                    for j in 0..C {
                        iacc[i][j] = _mm256_dpbusd_avx_epi32(iacc[i][j], xv, wv[j]);
                    }
                }
            }
            off += 32;
        }
        // End of group: integer sums -> float, times this group's activation scale.
        for i in 0..R {
            let s = _mm256_set1_ps(unsafe { *sx[i].add(g) });
            for j in 0..C {
                facc[i][j] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[i][j]), s, facc[i][j]);
            }
        }
    }
    ...
}
```

Each loaded weight vector is used for 5 input rows, and each loaded input vector for 2 weight rows: 7 loads feed 10
multiply-adds of 32 bytes each. The block size is a **const generic**, so the same source compiles into a fully
unrolled version for every edge case (1–5 rows × 1–2 columns) at the borders of the matrix.

Two checks beyond the tests:

- **The assembly.** The inner loop compiles to 7 loads and 10 `vpdpbusd` per 32 bytes, with every accumulator in a
  register and no spills to memory. The intended code is the code that runs.
- **A non-bottleneck.** Removing a heap allocation per block made no difference. It looked wasteful, but it wasn't
  where the time went; the measurement said so before any rewriting.

Work is shared by work stealing over tasks of 16 weight rows: 16 × 1,536 bytes = 24 KB, which stays in the core's
cache while every input row passes by.

### Testing it, and a bug in the reference

`cargo test` compares the kernel against a float64 definition for every block-edge shape, and checks that rounding
error is at most half a step. In Python it was compared against the simulation of Section 11.2. That check first
failed, at 3.6 × 10⁻⁴: the *reference* rounded in float64 while the kernel rounds in float32, and values sitting
exactly on a rounding boundary went different ways. With the reference fixed to round in float32, they agreed to
within 10⁻⁵. Keep that in mind: it comes back in Section 11.6.

### The kernel's speed

Prompt chunk of 256 tokens, Qwen-1.5B's four matrices per layer, milliseconds, best of 5 interleaved
(`experiments/w8a8_kernel.py`):

| | qkv | o | gate_up | down | all four | GOP/s |
|---|---|---|---|---|---|---|
| C++ W8A16 + MKL, 2 threads (before) | 7.5 | 5.8 | 71.9 | 38.0 | 123.2 | 194 |
| Rust W8A8, 1 thread | 11.0 | 9.1 | 93.2 | 48.2 | 161.4 | 148 |
| Rust W8A8, 2 threads | 6.0 | 4.6 | 47.2 | 24.5 | 82.2 | 291 |
| Rust W8A8, 6 threads | 4.0 | 2.9 | 34.2 | 16.3 | 57.3 | 418 |
| Rust W8A8, 10 threads | 3.0 | 2.3 | 26.1 | 14.0 | 45.4 | 527 |
| **Rust W8A8, 12 threads** | 3.0 | 2.5 | 25.8 | 13.7 | **45.1** | **531** |

**2.7× faster** (45 against 123 ms per layer), from two sources that multiply: int8 arithmetic (1.5× over MKL's
float32 on the same 2 cores) and **using every core** (another 1.8× from 2 to 12 threads). Unlike the static split of
Chapter 10, work stealing got faster with every core added. The E-cores help, but less than the P-cores: adding about
8 E-core threads gave 1.8×, not 5×.

## 11.4 In the engine, and the missing 1.6 seconds

In the engine (Step 34), int8 layers call the Rust W8A8 kernel for prompt chunks of more than 16 rows; decode keeps
the W8A16 kernel. Behind `--prefill w8a8` at first, falling back with a warning if `engine_rs` isn't built or the CPU
has no VNNI. Perplexity through the real engine, Qwen-0.5B, 8,191 tokens: **19.893 → 19.990 (+0.49%)**, exactly what
the simulation predicted.

Speed, Qwen-1.5B int8 (on battery, CPU at 88 °C: the absolute numbers are low, the ratio is what counts):

| Prefill path | 256 tokens | 1,024 tokens (= time to first token) | Decode |
|---|---|---|---|
| W8A16 (C++ + MKL) | 4.75 / 5.48 s | 21.0 / 25.2 s | 9.7 / 10.4 tok/s |
| **W8A8 (Rust VNNI)** | **3.33 / 2.86 s** | **13.9 / 12.8 s** | 9.6 / 10.2 tok/s |
| speed-up | 1.4–1.9× | **1.5–2.0×** | the same |

Faster, but not 2.7×. The arithmetic: 28 layers × 45 ms ≈ 1.3 s of the 2.9–3.3 s for 256 tokens. **About 1.6 s
was going somewhere else.**

Step 34b timed the same 112 kernel calls (4 per layer × 28) in different settings:

| Measurement | The 112 int8 kernel calls |
|---|---|
| inside the real forward pass | 2.1–2.7 s |
| replayed back to back (real inputs) | 1.5 s |
| replayed back to back (random inputs) | 1.6 s |
| replayed with 1 ms idle gaps between calls (no PyTorch at all) | 1.7–2.3 s |
| replayed with 4 ms gaps | 2.0–2.3 s |

The suspects, one by one:

- **Not the Python wrapper:** 99% of the call's time was inside the Rust function.
- **Not the input values:** real and random activations took the same time.
- **Not PyTorch's threads busy-waiting:** `OMP_WAIT_POLICY=PASSIVE` and 1 PyTorch thread changed nothing; 10 PyTorch
  threads made it *worse* (they competed with rayon's).
- **It was the gaps.** Idle gaps alone, with no PyTorch involved, reproduced most of the slowdown.

Between kernel calls, PyTorch ran the norms and attention on 2 threads for a few milliseconds. The other 8 cores went
idle, dropped into sleep states and lowered their clocks, and the next kernel call started on cold, slow cores. On
battery the laptop's energy preference (`balance_power`) ramps clocks back up slowly, on purpose.

> **A fast kernel isn't enough; how often you hand off between thread pools matters.** 112 handoffs per forward
> pass cost 0.6–1 s here. Real engines (llama.cpp, for one) keep one thread pool busy across the whole forward pass
> for this reason.

## 11.5 Whole layers in Rust

The fix (Step 35): one Rust call per layer, `engine_rs.prefill_layer`, running **everything** in the layer on the
same work-stealing pool, so the cores never wait for another pool, and the small operations get all 10 cores too:

1. RMSNorm, fused with rounding to int8 per group of 128 (one pass over the input);
2. QKV matmul (W8A8) plus bias, RoPE on q and k, and the keys and values written straight into the KV cache (the
   PyTorch tensors themselves, shared memory, no copy);
3. **causal grouped-query attention**, parallel over heads and query rows;
4. the output projection, added to the residual stream;
5. RMSNorm, int8, gate_up, SiLU(gate)·up, int8, down, added to the residual stream.

It runs for single-sequence prompt chunks; decode, mixed batches and Qwen3's extra norms keep the PyTorch path.
`engine_rs.layer_profile()` reports the time of every phase.

**Prediction:** the kernel calls back to back took 1.5 s and the rest 0.45 s; if attention and friends get 5× faster
on 10 cores, a 256-token forward should go from 2.6–2.9 s to about 1.6–1.7 s.

### "Match to 10⁻⁴" was the wrong test

The test planned for the Rust layer was that its logits match the PyTorch W8A8 path to about 10⁻⁴: the same math,
only the order of additions differs. They didn't. One layer, same input: the keys and values written to the cache
matched to 10⁻⁷, but the layer *output* differed by 0.008 (on values around 2.6).

The reason is that **rounding is discontinuous**. A value sitting near a rounding boundary jumps to the next int8 step
when the float arithmetic before it differs in the last bit, as it does with a different order of additions. The
proof: nudging the input of the *PyTorch* W8A8 path by one part in a million changed its own output by 0.017, twice
the Rust-against-PyTorch difference. The exact W8A16 path, nudged the same way, moved by 7 × 10⁻⁶.

So equality was never a fair test for W8A8. The right test is **accuracy**:

| Qwen-0.5B int8, 8,191 tokens | Perplexity |
|---|---|
| W8A16 (exact) | 19.893 |
| W8A8, PyTorch glue (Step 34) | 19.990 |
| **W8A8, whole layers in Rust** | **19.980** |

### Speed, and attention

`experiments/rust_layer_speed.py`, Qwen-1.5B int8, interleaved best of 3 (battery):

| Path | 256 tokens | 1,024 tokens |
|---|---|---|
| W8A16 (default) | 4.93 s (52 tok/s) | 20.75 s (49 tok/s) |
| W8A8, PyTorch glue | 2.98 s (86 tok/s) | 13.25 s (77 tok/s) |
| **W8A8, whole layers in Rust** | **2.29 s (112 tok/s)** | **11.35 s (90 tok/s)** |

The profile of one 256-token chunk, all 28 layers, showed what was left:

| Phase | Chunk at position 0 | Chunk at position 768 |
|---|---|---|
| gate_up matmul | 890 ms | 897 ms |
| down matmul | 422 ms | 438 ms |
| qkv + o matmuls | 209 ms | 212 ms |
| **attention** | 120 ms | **608 ms** |
| SiLU | 91 ms | 96 ms |
| norms, RoPE, cache writes | 16 ms | 16 ms |
| **total** | 1.78 s | 2.30 s |

At position 0 the total (1.78 s) was close to the prediction. But attention grows with position, because each query
reads every earlier key, and at position 768 it was a quarter of the time.

The attention kernel ran one task per (row, query head), and each task read all the cached keys and values. Qwen-1.5B
has 12 query heads sharing 2 KV heads, so every key was loaded into the core **6 times** per row: at position 768,
about 1.5 GFLOP done at only 66 GFLOP/s, limited by moving data. Step 35b reorganised it the way Chapter 2's
grouped-query attention reshapes queries: one task per block of 4 rows and one KV head, loading each key once and
computing its dot product with all 4 × 6 = 24 queries that share it. The 24 query vectors (12 KB) stay in the L1
cache.

| Attention, 28 layers | Before | After |
|---|---|---|
| chunk at position 0 | 120 ms | **68 ms** (1.8×) |
| chunk at position 768 | 608 ms | **439 ms** (1.4×) |

Less than the 3–5× predicted. What remains is the structure: one 128-long dot product per (query, key), each ending
in a horizontal sum across 8 lanes, and E-cores with vector units half as wide. A tiled attention would avoid it;
at 20% of a late chunk, not yet worth it. With this change, end to end (still on battery):

| Path | 256 tokens | 1,024 tokens |
|---|---|---|
| W8A16 (default) | 4.65 s (55 tok/s) | 19.24 s (53 tok/s) |
| W8A8, PyTorch glue | 2.98 s (86 tok/s) | 13.09 s (78 tok/s) |
| **W8A8, whole layers in Rust** | **1.80 s (143 tok/s)** | **8.39 s (122 tok/s)** |
| speed-up over W8A16 | **2.6×** | **2.3×** |

A real request (`python -m engine run`, a 645-token prompt): time to first token **13.6–14.6 s → 6.6–6.7 s**;
generation unchanged. Perplexity: Qwen-1.5B 11.758 → 11.818 (+0.51%), Qwen-0.5B 19.893 → 19.980 (+0.44%).

## 11.6 On AC power, and the default

Step 36 re-measured with the laptop plugged in (energy preference `balance_performance`):

| Path | AC run 1 (79–93 °C): 256 / 1,024 tokens | AC run 2 (77–97 °C, load 9): 256 / 1,024 |
|---|---|---|
| W8A16 | 4.56 s / 18.74 s | 5.07 s / 21.18 s |
| W8A8, PyTorch glue | 1.97 s / 9.42 s | 2.54 s / 11.26 s |
| **W8A8, whole layers in Rust** | **1.75 s / 7.99 s** (2.6× / 2.3×) | **2.28 s / 10.34 s** (2.2× / 2.0×) |

Two confirmations. **The battery theory held:** on AC the PyTorch-glue path got much faster (1,024 tokens: 13.1 →
9.4 s), because idle cores ramp their clocks up quickly with the performance preference; the whole-layer path is fast
either way, because it doesn't depend on the power setting being generous. And **the ratio was steady at 2.0–2.6×**
in every run, although absolute times moved ±20% with temperature (77–97 °C with the room at 24 °C).

**Decision:** `--prefill auto` became the default: W8A8 with whole layers in Rust when the weights are int8 and
`engine_rs` is installed with VNNI, otherwise W8A16, silently. `--prefill w8a16` gives exact results.

### What the test suite taught: batch invariance

With the new default, two tests failed:

1. **"A token's logits are the same whether computed in prefill or in decode"** (0.7 apart now). By design: prompts
   use W8A8, generation uses exact W8A16.
2. **"A request gives the same text alone as in a batch."** Alone, a prompt runs through the Rust layers; in a batch
   mixing several sequences, through PyTorch with W8A8 matmuls. They differ in the last bits, W8A8 rounding turns
   that into an occasional int8 step (Section 11.5), and with greedy decoding one different token changes the rest of
   the text.

Large serving engines have the same property: results depend slightly on what else is in the batch. Being **batch
invariant** takes extra care (the same kernels and the same order of additions whatever the batch shape) and usually
costs speed. Here both answers are good, just not bit-identical. The two tests now pin `prefill="w8a16"`, because
they test the exact math and the scheduler, and W8A8 accuracy is tested separately, by perplexity, in
`tests/test_rust_kernels.py`. Speculative decoding stays lossless: its verify step (at most 16 rows) uses the same
W8A16 kernel as plain decoding.

## 11.7 Stage 7, in one place

- **Decode:** a Rust port runs at the same speed as C++, because decode is limited by RAM bandwidth. A 1.5B decode step
  takes ~100 ms where streaming 1.78 GB at 21 GB/s takes ~85 ms, so moving the rest of decode to Rust could win at most
  ~15%. Deferred (Chapters 13 and 14 come back to it).
- **Prefill:** int8 activations with group-128 scales (+0.5% perplexity) let the matmuls use VNNI, and whole layers in
  one work-stealing pool keep all 10 cores busy: **2–2.6× faster prompts** (1,024 tokens on Qwen-1.5B: 18.7 s →
  8.0 s), the default for int8 models.
- **Lessons:** measure the whole system, not just the kernel (idle cores clock down between handoffs); rounding is
  discontinuous, so test approximate math by accuracy, not equality; different code paths for different batch shapes
  cost bit-for-bit reproducibility.

## Summary

- Simulate an approximation before building its kernel. W8A8 with one scale per row: +3.5% perplexity; one scale per
  128 values: +0.49%. Decode stays W8A16.
- VNNI's `vpdpbusd` does 32 int8 multiply-adds per instruction. Store activations +128 as unsigned bytes and subtract
  128 × (precomputed per-group weight sums).
- 5 × 2 register blocking keeps ~10 sums in flight; check the assembly. Kernel: 2.7× over W8A16 + MKL, scaling with
  every core.
- Kernel calls separated by idle gaps run on cores that have clocked down; one thread pool for whole layers fixes it.
- Grouped attention loads each key once for all queries sharing it: 1.4–1.8× faster attention.
- End to end: 2.0–2.6× faster prompts, now the default. Test W8A8 by perplexity, not equality; batch invariance is a
  property you pay for.

**Next:** Chapter 12 reads GGUF, the file format of llama.cpp and Ollama, so Ember can run the 4-bit models everyone
already has.
