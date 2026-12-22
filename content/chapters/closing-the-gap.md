---
title: "Closing the gap: small batches, async scheduling, and real code"
summary: Engine Steps 76–80. A split-K 4-bit kernel and a thin bf16 matmul for small batches, tuned settings shipped per GPU (4-bit first start 456 → 50 s), and a measurement of how much batched GPU sampling alone was worth (3.3× at 128 users). Then a "slowdown" that was the test client, a hidden synchronisation that cancelled async scheduling until one line was fixed, and a real-code test, asked for on Twitter, where Ember first reached only a third of vLLM's speed. One admission rule took it to 81%. SGLang joined the scoreboard.
---

> **What you'll learn in this chapter**
>
> - Why small matrices are the hard case for a 4-bit kernel, and what split-K does about it
> - Why a GPU step that is faster than vLLM's can still give a slower server
> - Shipping tuned kernel settings per GPU, so a first start doesn't spend minutes tuning
> - Using a *control* in an experiment, and how it showed the "slowdown" was in the test client
> - Async scheduling: launching the next step before handling this one's tokens
> - How one innocent line (`x[idx] = True`) can make the CPU wait for the GPU, and how to find such lines
> - Pre-shuffled 4-bit weights (the Marlin idea) through PyTorch's tinygemm kernel
> - Why a synthetic benchmark can hide the most important problem, and what a real-code test found

> **Key concepts**
>
> - **Split-K:** one output tile's dot products are split over several programs along the long dimension, and the
>   partial sums added afterwards, so a matrix with few output columns still keeps the whole GPU busy.
> - **Thin matmul (2–16 rows):** a matrix product with very few rows, where reading the weights is almost all the work.
> - **Async scheduling:** the next decode step is launched with this step's sampled tokens still on the GPU; the host
>   handles them while the GPU runs.
> - **CUDA streams and events:** a stream is a queue of GPU work run in order; an event is a marker in it that the host
>   can wait on.
> - **Pageable vs pinned memory:** a copy from ordinary (pageable) host memory is synchronous: it waits for all queued
>   GPU work. A copy from pinned memory can be queued and return at once.
> - **Hidden sync:** a line that makes the host wait for the GPU without looking like it.
> - **Pre-shuffled weight layout:** weights rearranged once, at load time, into the order the tensor cores want.
> - **A control:** a run where the suspected cause is absent (here: vLLM in place of Ember), to see if the effect stays.
> - **Synthetic vs real workloads:** random short prompts measure raw speed; real requests have long, shared contexts.

This chapter covers engine Steps 76–80, one long day on the L4. Chapter 21 ended with bf16 at 93% / 88% / 80% of vLLM
for 8 / 32 / 128 users, and 4-bit behind at many users. The work list was locked the evening before:
1. the 4-bit kernel at many rows;
2. the 4-bit first start (456 s);
3. the decode step at 8–32 users;
4. 4-bit prompts;
5. SGLang;
6. async scheduling.

As in Chapter 21, most predictions about *causes* were wrong, and the measurements said so. GPU time for these steps
cost **\$3.62**; the month so far is **\$8.48** of the \$20 cap, all paid by Modal credits.

## 22.1 The 4-bit kernel at many rows, and split-K (Step 76)

At 128 users, 4-bit served 2,812 tok/s and bf16 3,184. Per matrix at 128 rows, our 4-bit kernel was 1.2–1.7× slower
than bf16 cuBLAS, although it reads 4× fewer bytes. My guess: the instruction that turns each 4-bit integer into a
float (`I2F`), which the L4 runs at 1/8 the rate of a multiply-add.

So the first try removed it, two ways:
- **Mode 0, a bit trick:** OR the nibble q into the bits of the float 2²³ (`0x4B000000 | q` is exactly 2²³ + q),
  then subtract 2²³. Two cheap instructions, no `I2F`, the same numbers bit for bit.
- **Mode 1, scale after the dot:** OR the nibble into a bf16 (`0x4300 | q` is 128 + q, exactly), let the tensor cores
  multiply by 128 + q directly, and fix up the scale and offset once per group on the result.

Both were swept on the L4 against today's kernel (`v2`), unpack + cuBLAS, and bf16, µs per call:

| matrix | rows | bf16 | v2 | mode 0 | mode 1 | unpack |
|---|---|---|---|---|---|---|
| w_gate_up 17,920 × 1,536 | 128 | 269 | **310** | 349 | 412 | 532 |
| w_down 1,536 × 8,960 | 128 | 55 | 300 | 550 | 575 | **90** |
| lm_head 151,936 × 1,536 | 128 | 2,247 | **2,847** | 2,968 | 3,777 | 5,617 |

**Prediction missed.** Mode 1 was slower everywhere; mode 0 helped only from ~192 rows. `I2F` was not what held the
kernel back. The table did show the real weak spot: **the small matrices**. w_down at 128 rows took 300 µs against
55 for bf16. It has only 1,536 output columns, so with 32–128-column tiles there are 12–48 programs for the L4's
58 streaming multiprocessors, each walking a row 8,960 long.

That is what **split-K** is for: program (i, j, s) computes the s-th of SPLIT pieces of each row and writes a float32
partial sum; the pieces are added afterwards. SPLIT ∈ {1, 2, 4, 8} became part of the autotuning, for matrices with
≤ 4,096 output columns.

| matrix | rows | bf16 | v2 | v4 (split-K + bit trick) | unpack |
|---|---|---|---|---|---|
| w_down | 16 | 47.4 | 91.3 | **46.1** | 77.8 |
| | 32 | 39.5 | 265.8 | **69.9** | 73.4 |
| | 128 | 52.2 | 301.9 | 234.5 | **87.6** |
| wqkv | 16 | 11.2 | 19.1 | **15.5** | 18.1 |

Split-K halved the small matrices' time at 16 rows. From 32 rows unpack + cuBLAS still won for them, and the engine
picks by timing, so nothing was lost. But the bar, **4-bit ≥ bf16 at 128 users, was not met.** At 128 rows the time
is in gate+up and lm_head, where the kernel is still 1.15–1.26× bf16. Closing that needs a kernel built differently
(§22.7).

## 22.2 The step at 8 users was never slow on the GPU (Step 78)

bf16 at 8 users: 15.5 ms per token against vLLM's 13.8. From 2 users on, every matrix went to cuBLAS, whose kernels
for 2–16 rows read the weights more slowly than our one-user kernel (Chapter 19). So Step 78 added `gemm_small`: the
same weight-streaming loop, with 2–16 rows multiplied on the tensor cores. The engine times it against cuBLAS per shape
and keeps the faster.

The decode step alone, replayed as a CUDA graph:

| users | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| cuBLAS | 12.30 ms | 12.89 | 12.96 | **13.13** | 13.40 | 14.51 |
| with gemm_small | 12.30 | 12.62 | 12.68 | **12.83** | 13.30 | 14.51 |

A small gain, 2.3% at 8 users. The bigger finding was the first row: **with plain cuBLAS the GPU step at 8 users was
13.1 ms, already faster than vLLM's 13.8 ms per token.** Ember's 15.5 ms per token was therefore ~2.4 ms of *host*
work per step, done while the GPU waited. Chapter 21 had concluded the opposite, from a comparison that included the
bench's own host work. The graph replay alone is the GPU's share; everything above it is the host.

That pointed at the fix vLLM uses, async scheduling (§22.5). Step 78 also made admitting 128 requests at once cheaper
(9.7 → 3.3 ms): the sum of reserved blocks is kept up to date instead of recomputed per request, and the 128 "seen
tokens" rows are cleared in one call.

## 22.3 Shipping tuned settings, and smaller fixes (Steps 77, 79, 79b)

**The 4-bit first start took 456 s.** Every 4-bit matrix shape and row bucket tried up to 52 tile settings, each
compiled and timed. Two changes:
- The setting lists were pruned to the settings that ever won in the sweeps: 456 → 196 s.
- The L4's choices ship with the engine (`engine/autotune_defaults.json`, keyed by GPU name), stored as what they are
  ("BLOCK_M=32 BLOCK_N=128 … warps 4") rather than an index into a list. vLLM ships tuned settings per GPU the same
  way. The user's own cache still wins; `EMBER_AUTOTUNE_DEFAULTS=0` ignores the file.

**First 4-bit start on a fresh L4: 50 s** (bar < 120 s), first request 0.24 s. What remains is compiling, not tuning.

**4-bit prompts (Step 79).** A 4,096-token prompt was two steps, and in 4 bits each step unpacked every matrix
again. The prompt budget per GPU step went 2,048 → 8,192 tokens (vLLM's default too): 4-bit 328 → 308 ms, bf16
301 → 295.

**No more stalls mid-serve (Step 79b).** Outside graphs, lm_head runs on one row per sequence, and that count can be
anything (5, 6, 9, 37…). Each new count made the server time gemm_small against cuBLAS, or compile a Triton kernel for
a new kind of row count, mid-serve: steps of 0.9–1.7 s. The fix pads lm_head's rows to a power of two up to 16 and a
multiple of 16 above, by repeating the last row. Every padded count is met during warm-up. Over 15 runs afterwards,
no step was slower than 0.2 s except long prompt steps.

**How much was batched sampling alone worth?** Someone on Twitter asked how much of Chapter 21's 611 → 3,184 tok/s at
128 users came from sampling on the GPU. Ember was restarted with the old way (logits to the host, one sequence at a
time in Python), on today's engine:

| users | batched sampling | old sampling | × |
|---|---|---|---|
| 8 | 498 tok/s | 352 / 395 | 1.3 |
| 32 | 1,633 | 772 / 797 | 2.1 |
| 128 | 3,059 | 951 / 892 | **3.3** |

About 3.3× of the ~5.2× came from sampling alone (my estimate before measuring was ~3.5×). The rest was the larger
prompt budget, graphs up to 128 sequences, the hand-off to the HTTP thread and the faster input fill.

## 22.4 A slowdown that wasn't in the server (Step 80a)

Step 79b found that at 128 users the first run was fast (~2,950 tok/s, p95 TTFT ~1.45 s) and the runs straight after
it slow (~2,550 tok/s, 2.7–3.2 s). My guess was Python's garbage collector, slowed by objects the first run left
behind. Other suspects: the prefix cache, the KV pool's free-list order, the HTTP layer.

The experiment had a **control**: vLLM, alone on the L4, the same back-to-back runs. If the cause is in Ember, vLLM
stays flat.

| server, client | run 1 | run 2 | run 3 |
|---|---|---|---|
| vLLM, one shared client | 4,484 tok/s, p95 TTFT 1.20 s | 3,653, 2.45 s | 3,559, 3.03 s |
| vLLM, a new client per run | 4,350, 1.19 s | 4,442, 1.23 s | 4,425, 1.23 s |
| Ember, one shared client | 3,390, 1.30 s | 2,914, 2.76 s | 2,851, 3.08 s |
| Ember, a new client per run | 3,325, 1.34 s | 3,310, 1.38 s | 3,386, 1.30 s |

**vLLM slowed down the same way.** The cause was the test client. An httpx client that reuses its kept-alive
connections sent the 128 requests one at a time over ~2.3 s. A new client sends them in ~0.35 s. A server can't start
a request it hasn't received, so p95 TTFT doubled for both. Since Chapter 21 the scoreboard's second run at 128 users
had been measuring partly the client, for both servers.

Fixes: every many-user run now opens its own client. Ember's warm-up ends with `gc.collect(); gc.freeze()`: the trace
did show one 118 ms full garbage collection, and frozen objects (the model, kernels, graphs) are no longer walked.

> **Lesson:** before blaming the system under test, run the same test on a system you trust. The control took one
> run and saved a day of looking in the wrong place.

## 22.5 Async scheduling, and the hidden sync (Step 80b)

The 2.4 ms of host work per step (§22.2) is: copy the sampled tokens to the host; let each sequence take its token
(detokenize, stop checks, the chunk for the HTTP thread); register new prefix-cache blocks; fill and copy the next
step's inputs. The GPU waits for all of it.

**Async scheduling** overlaps it. When step k is a plain decode step, step k+1 is launched at once:
- its positions and block tables are known (every sequence moves on by one);
- its token inputs are copied **on the GPU** from step k's sampled tensor;
- the graph replays and step k+1 is sampled, its tokens also kept on the GPU.

Only then does the host wait for step k's tokens (a copy to pinned memory, queued before step k+1) and handle them,
while the GPU runs step k+1. When a sequence might finish with step k's token, when requests are waiting, or when a
row has a seed, the engine takes a normal step instead. A sequence that stops on a stop token at step k has one wasted
row in step k+1, which is dropped; vLLM does the same. `tests/test_async.py` checks that outputs are identical with
chaining on and off: greedy, sampled, stop strings, max_tokens, repetition penalty, staggered arrivals.

**First try: worse.** An event marking "this step's inputs have left the host buffer" was recorded after the graph
replay, so the next step waited for the whole previous step. Moved to just after the input copy. **Second try: still
slightly worse at 8–32 users**, 2–3% better at 128.

A trace of every step at 128 users showed something odd: launching a chained step took 28 ms of a 30 ms period, and
the wait for tokens afterwards was zero. Launching should take 1–3 ms. My next guess was the GIL: the HTTP thread
streaming 128 responses holds Python's lock, and a thread asking for it back can wait up to the 5 ms switch interval.
So I set the switch interval to 1 ms and 0.2 ms. **Nothing changed.** Wrong guess.

The next run split the launch in two and turned on PyTorch's **sync debug mode**
(`torch.cuda.set_sync_debug_mode("warn")`), which warns at every call that makes the host wait for the GPU:

| 8 users, chained step | period | forward launch | sampling launch | wait for tokens |
|---|---|---|---|---|
| median | 15.9 ms | **1.8 ms** | **13.7 ms** | 0.0 ms |

Sync debug named the line, in the sampling code:

```python
self.mask[rows, cols] = True      # mark tokens each sequence has seen (for the repetition penalty)
```

The Python `True` becomes a one-element CPU tensor, copied to the GPU from ordinary (*pageable*) memory. Such a copy
is synchronous: it waits for all work queued before it, which here was the forward pass just launched. So every
chained step waited a whole GPU step, in the middle of its own launch. The fix is a `True` that already lives on the
GPU:

```python
self.true = torch.ones((), dtype=torch.bool, device=device)   # once
self.mask.index_put_((rows, cols), self.true)                  # every step: no host copy
```

Sync debug also flagged copies from pageable memory on the eager path (`tokens.to(device)` and friends); they now go
through a fresh pinned copy, non-blocking.

| bf16, S3 | 8 users | 32 users | 128 users |
|---|---|---|---|
| sync | 15.0 ms/token, 524 tok/s | 18.0 ms, 1,660 | 32.3 ms, 3,470 |
| **async** | **13.5 ms, 572** | **16.6 ms, 1,820** | **29.4 ms, 3,770** |

**9–10% at every load**, and sync debug reports no synchronising call while serving. One user gained too: S1 decode went
72.6 → 79.9 tok/s between Step 79's scoreboard and this one, now ahead of vLLM (74.7) and SGLang (76.4). That gain
was not measured on its own; async scheduling with the sync fixed is the likely cause. At 128 users the host now
launches a step in 11 ms and then waits 15 ms for the GPU: the GPU is the limit, which is the point.

> **Lesson:** measure the launch per part, then ask the framework to name every sync. Guessing (the GIL) cost a run
> and found nothing; the two probes found the line in one.

## 22.6 Pre-shuffled 4-bit weights: tinygemm (Step 80c)

vLLM's 4-bit kernel, **Marlin**, is fast because the weights are rearranged once, at load time, into the order the
tensor cores' register fragments want. The kernel then loads them with wide copies and turns nibbles into half floats
in registers with a few bit operations: no separate pass, no shuffle at run time. Marlin is hand-written CUDA; Triton
can't choose register layouts.

PyTorch ships a kernel built on the same idea, **tinygemm** (`aten._convert_weight_to_int4pack` makes the layout,
`aten._weight_int4pack_mm` multiplies). Adapting our format to it took three details:
- its nibble order is the reverse of ours (high nibble = even column);
- its formula is (q − 8)·scale + zero, so zero = m + 8·s;
- its scales are bf16 (ours fp16), which makes its error ~1.6× ours: still far below 4-bit quantization's own error.

It became a third candidate in the timed choice, from 2 rows. Per matrix, µs, tinygemm / our best:

| matrix | 2 rows | 8 rows | 16 rows | 32 rows | 128 rows |
|---|---|---|---|---|---|
| wqkv | **7.1** / 15.5 | **9.9** / 16.2 | **14.4** / 20.3 | 21.5 / 20.9 | 68 / **24** |
| gate+up | **24.9** / 64.0 | **41.2** / 46.8 | 67.0 / **56.1** | 130 / **121** | 514 / **303** |
| w_down | **14.4** / 30.5 | **24.3** / 35.2 | 58.2 / **42.9** | 102 / **67** | 377 / **87** |

tinygemm is built for few rows: 2–2.5× faster at 2–8 rows, much slower from 32. **4-bit at 8 users: 9.2 → 6.9 ms per
token** (843 → 1,106 tok/s). 128 users didn't move, as predicted.

The real Marlin, for 32–256 rows, has to be compiled as a CUDA extension, and the image had no CUDA compiler. That is
the next session's first item.

## 22.7 Real code: the question from Twitter (Steps 80d, 80e)

After a post about the scoreboard, someone asked: *"curious how this holds up on real multi-file code vs synthetic
benchmarks."* A fair question. S1–S3 send random text in 128-token prompts. A code assistant sends several whole files
(thousands of tokens), many requests share most of that context, and the answers are long. Three things change:
- **long prompts:** time to first token is dominated by reading the prompt;
- **long attention:** every new token attends over thousands of positions;
- **shared prefixes:** the prefix cache decides how much reading is skipped.

So the scoreboard got a **real-code test** (named "S4 code" in `gpu/scoreboard.py`; not to be confused with the
vision's S4, a sleeping model, Chapter 25):
- the prompts are Ember's own `engine/*.py` files with a question appended;
- 4 "repositories", each the files in its own order cut to ~6,000 tokens;
- 32 users at once, 8 per repository, each with a different question (explain a flow, find bugs, write a test…);
- 256-token answers;
- a new session number per run, so nothing is cached from an earlier run, but users of one repository share their
  context within a run;
- quality check: greedy answers from each server, compared.

The first result was humbling:

| real code, bf16 | tok/s | p50 TTFT | p95 TPOT | prompt tokens reused |
|---|---|---|---|---|
| Ember | 350 | 6.4 s | 68 ms | 28% |
| vLLM | **1,002** | **2.0 s** | **27 ms** | ~74% |

**A third of vLLM's speed, where S3 had shown 87–100%.** The answers were fine (both servers cite real function names
from the code, and agree word for word for the first 15–30 tokens). Speed was the problem, and the reuse column said
where.

Ember looks up the prefix cache once, when it admits a request. The 32 requests arrived together, and Ember admitted
29 of them in one step, before any of the shared files had been computed. So each one read its whole 6,000 tokens:
~140k tokens of prompt at ~14k tok/s, ~10 s, during which every decoding user waited behind 8,192-row prompt steps
(hence 68 ms per token). vLLM's scheduler starts new requests only as its per-step token budget allows, so later
requests find the earlier ones' blocks already computed.

**Step 80e, the fix:** a waiting request is held back while a running request is still reading a prefix they share,
if the shared part is at least 256 tokens and at least one more block of it is still to be computed. Other waiting
requests are admitted past it, so unrelated traffic isn't held up. The shared length is found by a binary search on
slice equality, which runs in C. On the laptop, a new test: the second of two requests sharing 600 tokens reuses 592
of them with the wait, 0 without, with identical text.

| real code | tok/s | p50 TTFT | p95 TPOT | prompt tokens reused |
|---|---|---|---|---|
| Ember bf16, before | 350 | 6.4 s | 68 ms | 28% |
| **Ember bf16, Step 80e** | **797** | **2.6 s** | **31 ms** | **87%** |
| vLLM bf16 | 985 | 2.1 s | 26 ms | ~74% |
| Ember 4-bit, before | 395 | 6.5 s | 66 ms | 28% |
| **Ember 4-bit, Step 80e** | **876** | **2.6 s** | **27 ms** | **87%** |
| vLLM 4-bit (Marlin) | 1,316 | 2.0 s | 19 ms | not logged |

**2.3× on real code**, from 35% to 81% of vLLM in bf16. S3 didn't change (its prompts share nothing). Two gaps remain:
- requests sharing a context wait in line for its first request to finish reading;
- the decode attention kernel's tuning tables stop at ~1,000 positions, and these contexts are 6,000.

> **Lesson:** a benchmark measures what it sends. Random 128-token prompts can't show a prefix-cache scheduling
> problem, and that problem cost two thirds of the speed on the workload people actually run.

## 22.8 SGLang joins the scoreboard (Step 80d)

The vision names two GPU competitors, vLLM and SGLang; until now only vLLM had been measured. SGLang went into a
scoreboard image (`Dockerfile.score`) with vLLM, each in its own virtualenv, installed before Ember's code so engine
edits don't rebuild them.

It failed to start twice. Both times it died with exit code −9, which looked like running out of memory. The log said
otherwise: SGLang compiles some kernels (FlashInfer attention, RoPE) with `nvcc` when it starts, and the image had no
CUDA compiler (PyTorch's wheels don't bring one). Switching its attention backend didn't help, because the RoPE kernel
compiles too. NVIDIA's CUDA 13.0 compiler from their apt repository (SGLang's PyTorch is built for CUDA 13.0) fixed it.
That compiler is also what a real Marlin build needs.

Same tests, same L4 type, every server at its defaults:

| tok/s | S3 1 user | 8 users | 32 users | 128 users | real code | real code p50 TTFT |
|---|---|---|---|---|---|---|
| Ember bf16 | **80** | **582** | 1,823 | 3,781 | 797 | 2.6 s |
| vLLM bf16 | 74 | 563 | **1,850** | **4,356** | 985 | 2.1 s |
| SGLang bf16 | 76 | 563 | 1,832 | 2,656 | **1,060** | 2.1 s |
| Ember 4-bit | **199** | **1,391** | 2,246 | 3,258 | 876 | 2.6 s |
| vLLM 4-bit | 166 | 1,223 | **3,496** | **5,388** | 1,316 | 2.0 s |
| SGLang 4-bit | 172 | 1,235 | 3,250 | 2,640 | **1,343** | 2.3 s |

- SGLang is best on real code: its radix-tree prefix cache is built for exactly this.
- At 128 users SGLang drops below Ember, with its default settings (likely its CUDA graphs stop below 128 rows). Not
  tuned here: the scoreboard runs every engine as shipped.
- Ember now leads at 1–8 users in both precisions, is even at 32 users in bf16, and reaches 87% of vLLM at 128.
- 4-bit at 32+ users is the largest gap left: that is Marlin.

**Cost** (Modal's figures; every session ended with `gpu/end_session.sh`, no volumes, every app stopped):

| | cost | month so far |
|---|---|---|
| Steps 76–79b (sweeps, a scoreboard, first-start runs) | \$1.25 | \$6.11 |
| Step 80 (diagnosis, async, tinygemm, three scoreboards, SGLang) | \$2.37 | **\$8.48** |

## Summary

- Split-K fixed the 4-bit kernel's weakest case, small matrices at few rows (w_down at 16 rows 91 → 46 µs). The guess
  that the int-to-float instruction was the bottleneck was wrong.
- At 8 users the GPU step was already faster than vLLM's; the gap was ~2.4 ms of host work per step.
- Shipping tuned settings per GPU took the 4-bit first start from 456 to 50 s. Padding lm_head's row counts ended
  mid-serve compiling.
- Batched sampling on the GPU alone was worth ~3.3× at 128 users.
- The "128-user slowdown" was the test client reusing connections; vLLM, the control, slowed down the same way.
- Async scheduling gave nothing until sync debug mode found `mask[rows, cols] = True` waiting for the GPU. Fixed:
  +9–10% at every load (bf16 128 users 3,470 → 3,770 tok/s).
- tinygemm's pre-shuffled int4 layout: 4-bit at 8 users 9.2 → 6.9 ms per token.
- On real code Ember first reached a third of vLLM's speed, which the synthetic test had hidden. Holding a request
  until a shared prefix is computed: 350 → 797 tok/s, reuse 28% → 87%.
- SGLang is on the scoreboard: best on real code, behind at 128 users with its defaults.

**Next:** Chapter 23 takes on the two largest gaps left:
- 4-bit at 32–256 users, with our own Marlin-style kernel written in CUDA;
- the real-code test's slower decode steps and first token, measured before anything is changed.

Chapter 25 is the plan all of these steps belong to.
