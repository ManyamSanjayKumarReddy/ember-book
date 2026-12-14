---
title: Continuous batching
summary: Serving several users at once by running all their tokens through one forward pass - why it is nearly free when decode is memory-bound, a kernel for small batches, one flattened forward pass for everyone, a scheduler that re-forms the batch every step, and what users actually experience.
---

> **What you'll learn in this chapter**
>
> - Why serving 4 users costs barely more than serving 1, when decode is memory-bound
> - The difference between static and continuous batching, and why every serious engine does the second
> - A small-batch int8 kernel that reads each weight once for up to 16 rows, and where it stops paying off
> - "Flattened" batching: all users' tokens in one matrix, every matmul run once, only attention per user
> - A scheduler step: decode tokens first, then prompt chunks, so a long prompt can't freeze anyone's stream
> - Measured: throughput ×2.8–3.1 at 8 users, the trade-off for the first user, and a hypothesis that failed
> - What was deliberately left out (paged KV caches), and why

> **Key concepts**
>
> - **Request vs sequence:** the user's question and its reply vs the engine's object tracking it through
>   prefilling → decoding → finished.
> - **Batch / batch size:** requests processed together in one forward pass / how many (`--max-batch`).
> - **Step:** one forward pass that advances every running sequence.
> - **Static vs continuous batching:** a fixed group that runs until all finish vs a batch re-formed between every
>   step.
> - **Scheduler:** decides each step which sequences run and how many tokens each contributes.
> - **Chunked prefill:** long prompts processed a chunk per step, mixed with other users' decoding.
> - **Throughput vs latency:** total tokens per second for everyone vs how long one user waits.

## 8.1 One user at a time

After Part I the server had one worker thread and a queue (Chapter 4). If two apps sent requests at once, the second
waited until the first had *completely* finished. With four users, the fourth waited for three whole answers before
seeing a single word.

## 8.2 Why batching is almost free here

Chapter 5 showed that a decode step is the cost of reading every weight from RAM once, with very little arithmetic
per byte. One decode step for one user on Qwen2.5-1.5B reads all 1.78 GB of weights and does one token's worth of
math. For four users, the engine can read the weights **once** and do four tokens of math while each weight is in
the CPU. The expensive part, the weight traffic, is shared.

So total throughput should grow almost in proportion to the number of users, until the arithmetic itself becomes the
limit. The build log's analogy: requests are passengers and a step is a bus trip. The trip costs about the same with
one passenger or eight, and each passenger gets one token per trip.

### Static vs continuous

The naive version, **static batching**, starts a group of requests together and keeps running until the *longest*
finishes. Short answers sit idle in the batch, and new requests wait outside until the whole group is done.

**Continuous batching** (from the Orca paper, and used by vLLM, TGI and SGLang) re-forms the batch **every step**.
Finished requests leave and new ones join between any two steps. Nobody waits for anyone else's answer to end.

The plan (Step 20) had five pieces: a small-batch kernel, a batched forward pass, a per-request state machine, a
scheduler step, and the server loop around it.

## 8.3 A kernel for small batches

Chapter 6's int8 kernel had two paths: one row (decode), or "convert a tile to float32 and call BLAS" for more than 4
rows. The second is what made Chapter 7's 20-token prefills slow, and it would make batched decode slow too: 8 users
means an 8-row matmul.

The new path (Step 21), `dot_i8_f32_rows<MB>`, converts each group of 8 int8 weights to floats **once**, then
multiply-adds them into one accumulator per input row:

```cpp
// dot(q_row, x[m]) for MB input rows at once. The int8 -> float conversion of
// each 8 weights is done once and reused for all MB rows; MB independent
// accumulators keep the FMA units busy. Templated so the compiler fully
// unrolls the m-loop and keeps all accumulators in registers (AVX2 has 16).
template <int MB>
inline void dot_i8_f32_rows(const int8_t* w, const float* x, int64_t K, float* out) {
    __m256 acc[MB];
    for (int m = 0; m < MB; ++m) acc[m] = _mm256_setzero_ps();
    int64_t k = 0;
    for (; k + 8 <= K; k += 8) {
        const __m256 wf = i8x8_to_f32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w + k)));
        for (int m = 0; m < MB; ++m)
            acc[m] = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x + m * K + k), acc[m]);
    }
    ...
}
```

Making `MB` a template parameter, a compile-time constant, lets the compiler unroll the inner loop completely and keep
all accumulators in registers. AVX2 has 16 vector registers, enough for 8 accumulators plus the converted weights. For
more than 8 rows, groups of 8 reuse the weight row while it is still in the L1 cache, so each weight still comes from
RAM only once.

Measured on Qwen2.5-1.5B's fused gate+up matrix: 17,920 × 1,536, 27.5 MB in int8, more than twice the size of the
L3 cache, so the numbers are honest (Chapter 6's cache trap). 2 threads; relative error about 4 × 10⁻⁷ for every M:

| M rows | float32 BLAS | **int8 small-batch** | int8 tile + BLAS | small-batch cost per row |
|---|---|---|---|---|
| 1 | 4.79 ms | **1.47 ms** | 2.26 ms | 1.47 ms |
| 2 | 9.33 ms | **1.82 ms** | 5.47 ms | 0.91 ms |
| 4 | 8.82 ms | **1.97 ms** | 5.88 ms | 0.49 ms |
| 8 | 9.16 ms | **3.23 ms** | 6.69 ms | **0.40 ms** |
| 16 | 10.16 ms | **7.81 ms** | 8.66 ms | 0.49 ms |
| 32 | 13.19 ms | 15.27 ms | **13.36 ms** | 0.48 ms |
| 128 | 41.05 ms | 64.69 ms | **40.34 ms** | 0.51 ms |

The whole case for batching is in this table:

- **One row runs at 18.7 GB/s** (27.5 MB in 1.47 ms): the RAM limit.
- **Four rows cost barely more than one** (1.97 against 1.47 ms). The cost per row drops 3.7× by eight rows.
- **From about 16 rows, arithmetic is the limit**: about 0.5 ms per row, however many rows. From 32 rows, MKL's
  carefully blocked float32 matmul does arithmetic better than this simple loop, so the tile path wins again.

The kernel now chooses for itself: 1 row → the streaming kernel, up to **16** rows → the small-batch kernel, more →
tile + BLAS.

**A measurement lesson** from this step: the first run of the table had nonsense in it (8 rows slower than 16).
Background programs and CPU frequency changes disturb laptop timings, and they only ever make a run *slower*, never
faster. So for kernel timings the benchmark takes the **minimum over 20 runs**: the run least disturbed by everything
else. (Whole-model benchmarks still use medians; Appendix D discusses when to use which.)

## 8.4 One forward pass for everyone

The batched forward pass (Step 22) takes a list of sequences, each with its new tokens, its own KV cache and its
starting position:

```python
def forward_batch(self, seqs: list[tuple[torch.Tensor, KVCache, int]],
                  all_logits: bool = False) -> torch.Tensor:
    """Run new tokens of several sequences together (continuous batching).

    seqs: (tokens [T_i], that sequence's KV cache, position of its first new token).
    Sequences may be at different stages: one prefilling a 200-token chunk
    while others decode a single token each.
    """
```

It **flattens** the batch, as vLLM does: all sequences' new tokens are concatenated into one `[total_tokens, d]`
matrix, so a decoding user contributes one row and a prefilling user contributes a chunk of rows. Every matmul (QKV,
output projection, MLP) then runs **once for everyone**, reading each weight once. Only two things are per sequence:

- **RoPE** takes a per-token position list, since each sequence is at a different position.
- **Attention** loops over sequences, because each has its own KV cache, its own length and its own causal mask.

```python
# Project every token of every sequence at once (one fused matmul):
# this is where batching pays off, since the weights are read once.
q, k, v = linear(x, L.wqkv, L.bqkv).split([H * D, KVH * D, KVH * D], dim=-1)
...
# Attention itself is per sequence: each has its own cache and length.
outs, off = [], 0
for (_, cache, start), T in zip(seqs, lens):
    outs.append(self._attend(q[off:off + T], k[off:off + T], v[off:off + T],
                             layer_idx, cache, start))
    off += T
```

The single-sequence `forward` became a batch of one. That keeps **one code path**, so every existing test (the
Hugging Face comparison, the KV cache split, int8 accuracy, the prefix cache) kept exercising the batched code
without being rewritten.

**The check:** three sequences at different stages in **one** `forward_batch` call (a fresh 30-token prefill, a
1-token decode at position 50, a 7-token chunk at position 20), compared with three separate calls. Logits differed
by at most **2.3 × 10⁻⁵**, KV cache contents by **10⁻⁵**, in float32 and in int8.

## 8.5 Sequences and the scheduler

Each request becomes a `Sequence` in `engine/batch.py` (Step 23), a small state machine:

```
 WAITING/PREFILLING ──(last prompt chunk done: sample 1st token)──► DECODING ──(EOS/stop/length)──► FINISHED
        ▲ prompt fed in chunks                                        1 token per step     cache → prefix cache
        └ cached prefix skipped (Chapter 7)                           (CANCELLED: client left → same cleanup)
```

Everything that was per request in the old generation loop moved into it: the sampler, the stream decoder,
stop-string state and timing. Its invariant: `computed` equals the number of positions in its KV cache, and
`history[i]` is the token at position $i$.

`Engine.step()` is one iteration of continuous batching:

```python
def step(self) -> bool:
    self._cleanup()        # finished and cancelled sequences leave; caches go to the prefix cache
    self._admit()          # waiting sequences join, up to max_batch
    if not self.running:
        return False

    batch: list[tuple[Sequence, list[int]]] = []
    budget = self.prefill_chunk
    for seq in self.running:
        if not seq.prefilling:
            batch.append((seq, seq.next_tokens(1)))
            budget -= 1
    budget = max(budget, 16)   # always make some progress on waiting prompts
    for seq in self.running:
        if seq.prefilling and budget > 0:
            tokens = seq.next_tokens(budget)
            batch.append((seq, tokens))
            budget -= len(tokens)

    logits = self.model.forward_batch(
        [(torch.tensor(tokens), seq.cache, seq.computed) for seq, tokens in batch])
    for (seq, tokens), row in zip(batch, logits):
        seq.advance(len(tokens), row)
    self._cleanup()
    return True
```

The order matters:

1. **Every decoding sequence gets its one token first.** Streams in progress never stall.
2. **The remaining token budget** (256 per step) goes to **chunks** of prompts still being prefilled, oldest first.
   This is **chunked prefill**: a new 2,000-token prompt is processed 256 tokens per step, *interleaved* with
   everyone else's decoding, instead of freezing every stream for the several seconds a whole prefill takes.
3. **At least 16 prompt tokens per step**, even when many users are decoding, so a waiting prompt always moves.
4. **One `forward_batch` for all of it**, then each sequence takes its row of logits: it samples, or, in the middle
   of its prompt, ignores it.

Admission is where Chapter 7 plugs in: a joining sequence asks the prefix cache for a KV cache, possibly already
holding most of its prompt, and starts prefilling from there.

`Engine.generate()` (used by the CLI and the tests) became "submit one sequence, call `step()` until it's done", and
the server worker became "admit everything that has arrived, mark disconnected clients, `step()`" (Chapter 4 shows
that loop). There is one code path for the CLI, the tests and the server. The option `--max-batch` (default 8)
caps how many sequences run at once; the rest wait.

### Tests

`tests/test_batching.py`, with all earlier tests unchanged:

| Test | Result |
|---|---|
| 4 prompts together vs one at a time, greedy (float32 and int8; arriving together, and staggered 3 steps apart) | **4/4 identical** in every case; 48 steps instead of 4 × 48 = 192 |
| `max_batch=2` with 4 requests | the extras wait, then join; all finish |
| Cancel 1 of 4 mid-generation | the other 3 finish normally; its slot is freed |

Through the HTTP server, with the `openai` client and SmolLM2 int8: four concurrent streaming clients got their first
tokens at 0.05, 0.08, 0.11 and 0.08 s, and all were done in **0.93 s**, with text identical to running them one at a
time. `/health` during the run showed `"running": 3`. Closing one of three streams early didn't affect the other two,
which produced their full 200 tokens.

One result deserves a caveat. Int8 gave *identical* greedy text batched and unbatched, although a batch uses the
small-batch kernel and a single request the 1-row kernel, so the floating-point sums happen in a different order. The
differences (around 10⁻⁶) were too small to flip any greedy choice in these tests. That isn't guaranteed in general:
batched and unbatched results can differ at near-ties, in every engine. Tests that compare batched and unbatched
output need prompts without near-ties, or a tolerance.

## 8.6 Throughput against number of users

`python -m engine bench --batch 1,2,4,8` runs B sequences decoding together (Step 24). Int8, 2 threads:

| Users | Qwen-0.5B: ms/step | total tok/s | per user | Qwen-1.5B: ms/step | total tok/s | per user |
|---|---|---|---|---|---|---|
| 1 | 30.5 | 32.8 | 32.8 | 97.3 | 10.3 | 10.3 |
| 2 | 40.9 | 48.9 | 24.4 | 129.1 | 15.5 | 7.7 |
| 4 | 53.6 | 74.6 | 18.6 | 163.8 | 24.4 | 6.1 |
| 8 | 86.8 | **92.2 (2.8×)** | 11.5 | 247.6 | **32.3 (3.1×)** | 4.0 |

Eight users get 2.8–3.1× the total throughput of one. Why not 8×? Profiling one Qwen-1.5B step:

| | 1 user | 8 users |
|---|---|---|
| int8 matmuls | 93 ms | 214 ms (2.3×) |
| attention (one call per user per layer) | 4 ms | 25.5 ms (11%) |
| step total | 92 ms | 241 ms |

With 8 users the matmuls stop being limited by RAM and become limited by **arithmetic**: 8 rows × 1.5 billion
multiply-adds per step, on 2 cores. That matches the kernel table (8 rows cost 2.2× one row). Batching turned a
memory-bound problem into a compute-bound one, which is exactly what it is supposed to do. Attention, done per user,
grows to 11% of the step.

### A hypothesis that failed

Now that the work is compute-bound, more threads should help. Measured, Qwen-1.5B, 8 users:

| Threads | 2 | 4 | 8 |
|---|---|---|---|
| total tok/s | **33.0** | 27.8 | 29.5 |

It didn't. Threads 3 and 4 are hyper-threads on the same two P-cores, sharing their arithmetic units; threads 5 and
up are E-cores that the equal-share split waits for (Chapters 5 and 6). Using the E-cores well needs *dynamic* work
distribution, where fast threads take more pieces than slow ones: work stealing. It went on the list for the Rust core
(Chapter 10). The build log's lesson: **a hypothesis is only useful if you're willing to measure it failing.**

## 8.7 What users experience

Throughput is the engine's view. `experiments/concurrent_users.py` measures the users' view: 4 chat requests
arriving at the same moment, 64 tokens each, Qwen2.5-1.5B int8:

| | One at a time (`max_batch=1`, the old server) | **Continuous batching** |
|---|---|---|
| Time to first token, users 1–4 | 1.2 / 8.4 / 15.1 / **22.3 s** | 3.2 / 3.2 / 3.2 / **3.2 s** |
| Time to finish, users 1–4 | 7.2 / 14.2 / 21.4 / 28.5 s | 13.7 s for everyone |
| All done | 28.5 s (9.0 tok/s) | **13.7 s (18.7 tok/s), 2.1× faster** |

The fourth user's wait for a first word went from 22.3 s to 3.2 s, and all four were done in under half the time.

**The trade-off:** user 1 now waits 3.2 s instead of 1.2 s and finishes later, because they share the machine.
Batching optimises total throughput and fairness, not the latency of whoever came first. Production engines let
operators tune this with priorities and batch-size limits; Ember has `--max-batch`.

## 8.8 What was left out on purpose: paged KV

vLLM's best-known idea, **PagedAttention**, stores the KV cache in fixed-size blocks rather than one contiguous
buffer per sequence. On a GPU serving hundreds of users, contiguous buffers fragment memory badly, and blocks fix
that (and make prefix sharing free, as Chapter 7 noted). Ember serves a handful of users from CPU RAM, and its
growable per-sequence caches had no measured problem. The plan said: **measure first; add complexity only when numbers
demand it.** Paged KV is on the roadmap for the GPU work, where those numbers will exist (Chapter 18).

> **Later:** Chapter 17 built a paged KV cache on the CPU after all: not because a CPU measurement demanded it, but as
> the foundation for sharing among running users, sleep and the GPU. It also moved 4-bit batches into the all-Rust
> layers.

## Summary

- Decode is memory-bound, so several users can share one read of the weights: batching is nearly free until
  arithmetic becomes the limit.
- Continuous batching re-forms the batch every step; requests join and leave between steps.
- The small-batch int8 kernel converts each weight once for up to 16 rows: 4 rows cost 1.34× one row; at 16+ rows
  arithmetic dominates and BLAS wins from 32. Time kernels with the minimum of many runs.
- One flattened forward pass: every matmul once for all tokens; RoPE positions and attention per sequence. A single
  sequence is a batch of one, so all tests cover the batched path.
- Each step: decode tokens first, then prompt chunks from a 256-token budget (at least 16), oldest first.
- 8 users: 2.8–3.1× total throughput; the step becomes compute-bound. More threads didn't help (hyper-threads and
  E-cores); that needs work stealing.
- 4 simultaneous users: every first token at 3.2 s instead of up to 22.3 s; all done 2.1× sooner. The first user pays
  a little.

**Next:** Chapter 9 uses the same spare arithmetic for a single user: speculative decoding.
