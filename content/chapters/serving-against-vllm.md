---
title: "Many users on the GPU: a scoreboard against vLLM"
summary: Prompts through the decode kernels as rows, attention split for long conversations, an ember:cuda image, and the first scoreboard against vLLM on the same L4. One user was within 8%; 128 users were 7–9× behind. Then the serving loop, not the kernels, got fixed, step by step, each time finding a different cause than the one predicted. bf16 ends at 93% / 88% / 80% of vLLM for 8 / 32 / 128 users.
---

> **What you'll learn in this chapter**
>
> - How a prompt can run through the same kernels as decoding, as rows with their own lengths
> - Splitting attention over positions so one long conversation uses the whole GPU
> - Building a CUDA Docker image, and what a first GPU run of a new image finds
> - How to benchmark a server against vLLM fairly: same GPU, same requests, interleaved
> - Why a kernel benchmark is not a server benchmark
> - Sampling all users at once on the GPU, and sizing the prompt budget for the GPU
> - Python's GIL in a two-thread server, and handing work over once per step
> - Why a server must warm up every *kind* of shape, not only every size

> **Key concepts**
>
> - **A prompt as rows:** each new token is a row with its own length (position + 1); a row sees exactly the
>   positions before it, which *is* the causal mask.
> - **Split-K / FlashDecoding:** one user's attention split over positions into several programs, combined after.
> - **Tiled prompt attention:** several rows of one prompt share each key and value they load.
> - **TTFT, TPOT and p95:** time to the first token; time per token after it; the value 95% of users do better than.
> - **Marlin:** vLLM's hand-written 4-bit kernel, the yardstick for ours.
> - **Batched sampling on the GPU:** all users' next tokens picked in a few operations where the logits are.
> - **The GIL:** CPython runs one thread's Python at a time.
> - **cgroup CPU quota:** a container's CPU limit, which the machine's core count doesn't show.
> - **Choosing a kernel by timing it:** time both ways on the real input the first time, keep the faster.
> - **Triton specialisation:** a kernel is compiled again for each *kind* of integer argument (1, a multiple of 16,
>   other).

This chapter covers engine Steps 67–75, the end of Stage 9. Chapter 20 left one user at 174 tok/s with 4-bit weights,
2.3× bf16. But a server is not one user. The question for this chapter: how does Ember compare with vLLM, the engine
most people deploy, on the same GPU, with the same requests, through HTTP? The first answer was humbling, and every
fix after it found a cause I hadn't predicted. GPU time for these steps cost **$2.72**; the whole GPU part so far,
**$4.86** of the $20 cap.

## 21.1 Prompts as rows (Step 67)

Chapter 19 made the decode step fast: fused kernels, recorded as CUDA graphs. Prompts got none of it. A 512-token
prompt took 55 ms in bf16, and the GPU sat **idle 16.9 ms** of that, waiting for Python to launch ~1,950 kernels.

The fix needed no new kernel, only a different way to see a prompt. The decode kernels already work per *row*: each row
has its own block table and its own length, and attention reads positions below that length. A prompt chunk of T
tokens starting at position `start` is just T rows sharing one block table, with lengths start+1 … start+T. Row i
then sees exactly the positions up to its own: **that is the causal mask**. Each row's key and value are written
before attention runs, so later rows see earlier ones. The same holds for a batch mixing prompt chunks and decode rows,
which is what a server runs when a prompt arrives while others are decoding.

So prompts became rows through the same fused, graph-recorded step (graphs for 1–64 rows as before, plus 128, 256 and
512), with one extra input: which row's logits each sequence returns (its last), so the output layer runs on one row
per sequence, not on a whole chunk.

| 512-token prompt | kernels | kernel time | wall | GPU idle |
|---|---|---|---|---|
| bf16, old path | 1,950 | 38.5 ms | 55.4 ms | **16.9 ms** |
| bf16, rows + graph | **322** | 33.4 ms | 35.9 ms | **2.5 ms** |
| 4-bit, old path | 2,059 | 51.5 ms | 79.0 ms | 27.5 ms |
| 4-bit, rows + graph | 431 | 46.8 ms | 49.1 ms | 2.3 ms |

A step of 16 users decoding plus a new 256-token chunk went from 350.6 to **34.0 ms** (10.3×): the old path did
attention one sequence at a time for all 17 sequences. Same answers (float32 ≤ 5.1e-5, every top token the same), and
perplexity within 0.07%.

One prediction was wrong in an instructive way. I expected the fused path *without* a graph to stay launch-bound.
It took 38.5 ms, only 7% slower than the graph: with 322 kernels instead of 1,950, launching had stopped being the
problem.

## 21.2 Long conversations and prompt attention (Steps 68, 68b)

The decode-attention kernel runs one program per (user, KV head). Qwen2.5-1.5B has 2 KV heads, so one user keeps **2 of
the L4's 58 SMs** busy. After 4,096 positions that user reads 117 MB of keys and values per step, slowly: attention
cost more than the 4-bit weights.

**Split over positions (FlashDecoding):** program s of S takes an equal share of the row's positions and writes a
partial result: its running maximum m, its sum l and its output. A small second kernel combines them, each weighted by
exp(m_s − max m) (the same online-softmax rule as Chapter 18). The share is computed on the GPU from the row's length,
so one recorded graph works whatever the length; S depends only on the row count (16 for one user, 1 from 32 rows up).

| one user, tok/s | bf16 before | bf16 split | 4-bit before | 4-bit split |
|---|---|---|---|---|
| after 128 positions | 73.8 | 75.1 | 171.2 | 177.1 |
| after 4,096 | 45.3 | **71.4** | 69.9 | **160.2** (2.3×) |
| after 8,192 | 32.6 | **67.6** | 43.5 | **143.9** (3.3×) |

A long conversation now keeps 90% (bf16) / 81% (4-bit) of its short-context speed, instead of 44% / 25%.

**Tiled prompt attention:** in the row kernel each prompt row re-reads its whole prefix. A tile of consecutive rows of
one sequence can share every key and value it loads. The first version (8 rows, 16 keys per loop step) was only ~2×
faster: [64 × 128]·[128 × 16] products are too small for the tensor cores. Step 68b took 64 keys per step and 16 rows,
and a sweep on the L4 picked the shape. Its biggest lesson was the warp count: **the same 16 × 64 tile with 4 warps was
29× slower** than with 8 (13.07 vs 0.45 ms at 2,048 rows), and 4 warps was what I had first written as the default.
The laptop tests check answers, not speed, so only the GPU sweep could catch it.

One more fix came from a test that failed on the L4: a bf16 result off by exactly one bf16 step (2⁻⁶ for a value
between 2 and 4) against a flat bar of 1e-2. The bar was wrong, not the kernel: bars for low-precision outputs must be
*relative* to the value.

## 21.3 The `ember:cuda` image (Step 69)

Chapter 16 shipped `ember:cpu`. The GPU image uses the same two stages (the Rust kernels built in a builder stage),
with the CUDA build of PyTorch, which brings its own CUDA libraries: only the driver comes from the host, passed in by
the NVIDIA Container Toolkit (`docker run --gpus all`). Result: **5.89 GB** (`ember:cpu` is 1.42 GB).

Writing it found a bug in the CPU image: `docker run … ember:cpu serve --model …` replaces the image's command and with
it `--host 0.0.0.0`, so the server listened on 127.0.0.1 *inside* the container, unreachable through `-p`. Now
`--host`, `--device` and `--dtype` default from `EMBER_HOST`, `EMBER_DEVICE` and `EMBER_DTYPE`, which the images set.

Modal can build an image from the same Dockerfile, so the L4 tested the image as shipped. Three tries, every failure
real:
1. Modal starts its own worker with `python …`; the image's ENTRYPOINT (`python -m engine`) took that as Ember's
   arguments. Modal-only: `.entrypoint([])` on Modal's copy.
2. `tokenizers` wasn't pinned, and the newest release dropped a method Ember uses. Pinned, in both images.
3. `quantize` reads its calibration text from `docs/`, which wasn't in the image. Copied in.

**Lesson:** an image is a second install. Every unpinned package and every file read from outside the code is a chance
to differ, and the first GPU run of a new image finds them all at once.

## 21.4 The scoreboard (Step 70)

Every GPU number so far came from `bench`, which calls the model directly. The scoreboard goes through the HTTP server,
as a user's request does, and puts vLLM next to it:

- **One L4, both servers at once, requests interleaved** (Ember, vLLM, Ember, …), so both see the same GPU at the same
  hour. bf16: Qwen2.5-1.5B-Instruct on both. 4-bit: Ember's `--quant q4` against vLLM on Qwen's AWQ checkpoint with
  Marlin (different weights: speed only).
- **One client for both** (`gpu/scoreboard.py`, the OpenAI API, streaming). Replies have a fixed length
  (`ignore_eos`, which Ember gained for this), and every prompt starts with a unique number, so no prefix cache helps.
- **S1:** one user, 512-token reply (decode tok/s). **S2:** one user, 1,024- and 4,096-token prompts (TTFT).
  **S3:** 1, 8, 32 and 128 users at once, 128-token prompts, 256-token replies: total tok/s, p95 TPOT, p95 TTFT.

| bf16 | Ember | vLLM | 4-bit | Ember | vLLM |
|---|---|---|---|---|---|
| S1 tok/s | 69.0 | 75.3 | S1 tok/s | 159.5 | 168.1 |
| S2 4,096 TTFT | 514 ms | 278 ms | S2 4,096 TTFT | 699 ms | 276 ms |
| S3 8 users tok/s | 334 | 565 | S3 8 users | 441 | 1,236 |
| S3 32 users | 593 | 1,842 | S3 32 users | 480 | 3,448 |
| S3 128 users | **611** | **4,210** | S3 128 users | **550** | **5,011** |
| S3 128: p95 TPOT | 187 ms ❌ | 25 ms | | 214 ms ❌ | 20 ms |

One user was within 8%. At 128 users Ember was 7–9× behind and over the 100 ms TPOT limit. Ember's total barely grew
past 8 users, while `bench` on the same kernels had reached ~2,000 tok/s at 64. **A kernel benchmark is not a server
benchmark:** everything the server does per user per step, which `bench` skips, grows with the number of users.

Reading the code showed two causes:
- Every step copied **every user's whole logits row** (151,936 floats) to the CPU, 78 MB per step at 128 users. Each
  user then sampled alone on the CPU: about 1.4 ms per user per step.
- The prompt budget was 256 tokens per step. 128 users × 128-token prompts took ~64 steps to get through, hence a
  p95 TTFT of 10–17 s.

## 21.5 The serving loop (Step 71)

**Batched sampling on the GPU** (`engine/batch_sampler.py`): all rows at once where the logits are, with per-row
settings (repetition penalty from a "seen tokens" mask kept on the GPU, temperature, top-k, top-p, min-p). Only the
chosen token ids, a few bytes, come back to the CPU: one copy per step. The distributions match the per-user sampler
exactly (difference 0; 6e-8 on the top-k-only path), and greedy tokens are identical. **The prompt budget** on CUDA
became 2,048 tokens per step. Plus three smaller fixes:
- `quantize`'s file had broken vLLM, which loads every `*.safetensors` in a folder. It now goes in `ember/`.
- The 4-bit kernels' tuning choices are saved on disk, so a second start is ready in 12 s.
- The server warms up every step shape before taking requests, as vLLM does.

| | Step 70 | Step 71 | vLLM |
|---|---|---|---|
| bf16 S1 tok/s | 69.0 | 73.6 | 75.4 |
| bf16 S2 1,024 TTFT | 105 ms | 68.4 ms | 67.4 ms |
| bf16 S3 32 users | 593 | 1,355 | 1,842 |
| bf16 S3 128 users | 611 | 2,374 | 4,085 |
| 4-bit S3 128 users | 550 | 1,472 | 4,924 |

The biggest gains came from *around* the kernels: where sampling happens and how many prompt tokens a step takes.
Four gaps were left, each with a guess at its cause:
1. 4-bit was now *slower* than bf16 at 128 users. Guess: the matrix multiplies.
2. Per-step host work at 8–32 users. Guess: Python bookkeeping.
3. A bench at 64 users that gave 1,773 tok/s in one container and 2,455 in another. Guess: too many CPU threads.
4. At 8 users, one request waited **1.45 s** for its first token. Cause unknown.

Three of the four guesses turned out wrong.

## 21.6 What the host adds, measured alone (Steps 73, 74)

To see Ember's own Python with nothing else, `experiments/host_overhead.py` replaces the model's forward pass with a
10 ms sleep that returns random logits. A sleep, like waiting for the GPU, lets other Python threads run. What remains
per step is scheduling, KV bookkeeping, sampling's Python, text decoding, the prefix cache and the HTTP server.

| host time per step | 8 users | 32 users | 128 users |
|---|---|---|---|
| engine alone | 1.9 ms | 2.3 ms | 9.0 ms |
| through the HTTP server | 1.2 ms | **5.2 ms** | 9.7 ms |

The engine's own step was small. The server more than doubled it at 32 users. Ember's server has two threads, one
running engine steps and one running HTTP, and CPython's **GIL** lets only one of them run Python at a time. Each token
was handed to the HTTP thread separately, which woke it *in the middle of the step*, and the step then shared the CPU
with ~90 µs of streaming work per token. A shorter thread-switch interval barely helped. Handing a step's tokens over
in **one call at the end of the step** took 32 users from 5.2 to 3.3 ms.

The profile also found something bigger. A CUDA graph had room for at most **64 sequences**, so from 65 users on every
step ran without a graph, launching hundreds of kernels from Python. `bench` stopped at 64 users and never saw it. Now
graphs hold 128. And filling a graph's inputs became whole-array numpy operations instead of six per sequence
(0.30 → 0.13 ms at 32 users; a test checks it writes exactly the same bytes).

**The 64-user bench mystery (Step 74).** The guess was too many threads: Ember counted the machine's cores, not a
container's CPU limit. Ember now reads that limit (the cgroup quota and the CPU affinity). But on Modal no quota is
visible, and fewer threads were *slower* (1 thread: 1,238 tok/s; 10 threads: 1,836). Why would a GPU benchmark need
CPU threads? Because `bench` still copied every step's logits to the CPU (39 MB per step at 64 users) and took the
argmax there. That is exactly what the server stopped doing in Step 71. With the bench picking tokens on the GPU:

| bench, bf16, 64 users | before | tokens picked on the GPU |
|---|---|---|
| tok/s | 1,836 | **3,939** |
| ms per step | 34.9 | 16.2 |

The model was never the slow part at 64 users. The two containers had simply had different hosts.

## 21.7 4-bit at many users, chosen by timing (Step 72)

At 65–255 rows, Ember's 4-bit layers used its own kernel for the large matrices and unpack + cuBLAS for the small ones,
switching at fixed row counts measured once (Chapter 20). The new plan:
- a wider set of tile settings for 65–256 rows;
- for each matrix shape and batch size, **time both ways on the real input the first time it appears, keep the faster**,
  and save the choice with the other tuning choices.

The first sweep was wrong for the small matrices. bf16 `wo` (4.7 MB) "took" 44 µs, twice what reading it should take.
Calls timed one by one from Python include waiting for their launch, and inside a CUDA graph that waiting disappears.
So the timing now records the calls as a graph and times its replays.

| µs at 128 rows | bf16 | 4-bit before | 4-bit now | unpack + cuBLAS |
|---|---|---|---|---|
| w_gate_up (17,920 × 1,536) | 269 | 387 | **310** | 532 |
| lm_head (151,936 × 1,536) | 2,244 | 4,130 | **2,817** | 5,611 |
| w_down (1,536 × 8,960) | 52 | 86 (unpack) | 86 (unpack) | 86 |

Summed over a 128-row step, the matrix multiplies went from ~18.5 to ~15.1 ms; bf16's are ~12.0. Below 64 rows 4-bit
stays far ahead (lm_head at 16 rows: 684 vs 1,900 µs). At 128 rows the limit is the kernel itself: it turns 4-bit
values into floats one tile at a time in float32, and with 128 rows that arithmetic, not memory, decides. Marlin's
trick is converting several values at once with bit operations. That's the next 4-bit step.

## 21.8 A first token that waited 2.7 seconds (Step 75)

The scoreboard now keeps every request's timing (a p95 over 8 requests is just the slowest one), and Ember can log
every step slower than a threshold, with what the step held (`EMBER_STEP_LOG=200`). S3 at 8 users repeated 10 times
gave p95 TTFT 77–97 ms every time, against vLLM's 87–103. No stall. But in the main test's *first* 8-user run, 7 of 8
requests waited **2.67 s**. The log said why:

```
[ember step] 2642 ms (admit 0.9, model+sample 2640.5, after 0.3): 8 seqs, 874 rows, prompt chunks [124, 125, …]
```

Later steps of the same kind took ~260 ms. CUDA graph recordings all happened in the warm-up, so this was the first
step of a *kind* that runs without a graph: several prompts together, 874 rows. Triton compiles a separate version of a
kernel for each kind of integer argument (equal to 1, a multiple of 16, or other), and the warm-up had only run one
2,048-row prompt alone.

The warm-up now also runs several prompts together, at row counts that are and aren't multiples of 16, and one
odd-length prompt. The next run still showed two compiles while serving: "1 seq, 1,022 rows: 1,866 ms", although a
1,001-token prompt had been warmed up. The attention kernels take the block table's width as an integer. Outside graphs
that width is the longest sequence's block count: 63 for 1,001 tokens, 64 for 1,022, and 64 is a multiple of 16. The
width is now rounded up to a multiple of 16. The run after that **compiled nothing while serving**.

**Lesson:** a warm-up must cover every *kind* of shape a compiler distinguishes, not only every size. Better still,
keep such integers fixed.

## 21.9 Where it stands

Same setup as Step 70: Ember and vLLM 0.35.0 on one L4, interleaved.

| bf16 | Step 70 | now | vLLM | Ember / vLLM |
|---|---|---|---|---|
| S1 decode tok/s | 69.0 | 73.4 | 74.8 | 98% |
| S2 1,024 / 4,096 TTFT | 105 / 514 ms | 69 / 300 ms | 70 / 281 ms | even / 94% |
| S3 8 users tok/s (p95 TTFT) | 334 | 523 (78 ms) | 563 (102 ms) | 93% |
| S3 32 users tok/s (p95 TPOT) | 593 | 1,613 (18.8 ms) | 1,827 (16.5 ms) | 88% |
| S3 128 users tok/s (p95 TPOT) | 611 (187 ms) | **3,184** (33.9 ms) | 3,982 (25.5 ms) | **80%** |

| 4-bit (vLLM: AWQ + Marlin) | Step 70 | now | vLLM | Ember / vLLM |
|---|---|---|---|---|
| S1 decode tok/s | 159.5 | 164.8 | 168.8 | 98% |
| S3 8 users tok/s | 441 | 782 | 1,242 | 63% |
| S3 32 users tok/s | 480 | 1,719 | 3,368 | 51% |
| S3 128 users tok/s | 550 | 2,812 | 4,850 | 58% |

bf16 went from 1/7 of vLLM at 128 users to 4/5. 4-bit still trails: at many users the matrix multiply is the limit,
and Marlin is very good.

**Cost** (Modal's figures; every session ended with `gpu/end_session.sh`, with no volumes and every app stopped):

| | cost | month so far |
|---|---|---|
| Step 67: prompts as rows | ≤ $0.17 | $2.28 |
| Steps 68, 69: attention, the image (two failed starts) | $0.35 | $2.63 |
| Step 70: the scoreboard | ~$0.50 | $3.13 |
| Steps 71, 68b and fixes | $0.66 | $3.79 |
| Steps 72–75 (two sweeps, three scoreboards) | $1.07 | **$4.86** |

## Summary

- A prompt is just rows with their own lengths; the decode kernels already did causal attention. Prompts went through
  the fused, graph-recorded step: 512 tokens 55 → 36 ms, and a prompt arriving among 16 decoding users 351 → 34 ms.
- Splitting attention over positions made one long conversation use the whole GPU: after 8,192 positions, 4-bit
  43.5 → 143.9 tok/s.
- Prompt attention with bigger key tiles was 1.8× faster, but only with 8 warps; with 4 it was 29× slower. Tile shapes
  must be measured on the GPU.
- `ember:cuda` (5.89 GB) works on an L4. Its first run found three real install bugs.
- The scoreboard showed one user within 8% of vLLM, and 128 users 7–9× behind. The cause was the serving loop, not
  the kernels.
- Batched sampling on the GPU and a 2,048-token prompt budget gave 3.9× at 128 users. One hand-off per step to the HTTP
  thread, graphs up to 128 users and a faster input fill gave the rest.
- Three of four predicted causes were wrong. The 64-user mystery was the bench's own host copy; the stall was
  compiling mid-serve; and the 128-user gap was partly graphs switching off at 64 users.
- 4-bit matrices at many users now pick their kernel by timing both ways. 4-bit is still behind bf16 at 128 users,
  because of the kernel's arithmetic.
- bf16 is at 93% / 88% / 80% of vLLM for 8 / 32 / 128 users, and even for one user.

**Next:** Chapter 22 is the plan these steps belong to. The next items:
- the 4-bit kernel at 64–256 rows (Marlin's bit tricks);
- a faster first 4-bit start (456 s of tuning);
- the last ~1.5 ms per decode step at 8 users.
