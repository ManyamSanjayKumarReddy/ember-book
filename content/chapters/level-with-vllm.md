---
title: "Level with vLLM: the rest of the decode step"
summary: Engine Steps 84–89. A fresh GPU box from 7.7 to 1.9 minutes, and a 4-bit server start from 119 to 34 seconds with the CUDA kernel built ahead of time. Kernel choices timed inside the real decode step, because timing them alone picked the wrong ones. Two GPU timestamps per step that proved a guess wrong and led to the repetition penalty, 4 ms of every step. A prompt attention kernel 35% faster with FlashAttention-2's ideas, a tokenizer that held Python's lock, and a 4-bit kernel redesigned to fold its scales into the weights. At the end bf16 is ahead of vLLM from 1 to 128 users, and 4-bit at 128 users goes from 70% to 98% of it.
---

> **What you'll learn in this chapter**
>
> - What a "cold start" is made of, and which parts can be done once, ahead of time
> - Why timing a kernel alone can pick the wrong kernel, and how to time it inside the real step
> - How two timestamps on the GPU's own clock settle whether the CPU or the GPU is the limit
> - How a default setting nobody looked at (a repetition penalty) cost 4 ms of every step
> - Three ideas from FlashAttention-2 that make prompt attention faster
> - How a tokenizer on one thread can slow down GPU work launched from another
> - Two ways to apply 4-bit scales, and why the one chosen in Chapter 23 was replaced
> - The trade-off between smooth streaming and a fast first token

> **Key concepts**
>
> - **Cold start:** everything between "create a machine" (or "start the server") and the first token served.
> - **TPOT and ITL:** TPOT (time per output token) is one average per request. ITL (inter-token latency) is every single
>   gap between two tokens. TPOT hides a pause; a histogram of ITL shows it.
> - **Mean, p50, p95:** the average, the middle value, and the value 95% of samples are under. If all three are off by
>   the same amount, the cost is paid on every step and not only in a slow tail.
> - **CUDA event:** a marker in the GPU's queue. The GPU writes down the time when it reaches it.
> - **GPU idle time:** the gap between the end of one step's GPU work and the start of the next. Zero means the CPU keeps
>   the GPU fed.
> - **Repetition penalty:** lowers the score of tokens the request has already seen, so the model repeats itself less.
> - **GIL:** Python's global lock. Only one thread runs Python code at a time, unless a library lets go of the lock while
>   it works.
> - **Folding the scale:** turning a 4-bit integer q into the real weight `scale · q + min` *before* the multiply.

This chapter covers engine Steps 84–89, two working days (19 and 21 December 2026). Chapter 23 ended with Ember ahead of
vLLM on real code, and three gaps:
- 4-bit at 128 users: 3,711 tok/s against vLLM's 5,297, or **70%**;
- the first token on real code: about 0.5 s behind;
- a 4-bit server that took 128 s to start, because the CUDA kernel was compiled every time.

## 24.1 A new home for the GPU work (Step 84)

Until now every GPU step ran on Modal, one container per function call. From this chapter on, the GPU work runs on
instabox: a whole virtual machine with the same GPU, an NVIDIA L4, kept until it is deleted. With CPU and memory
included, an L4 costs \$0.765 an hour there. The setups used on Modal cost \$1.06 to \$1.37.

A different machine means a new baseline. Results from the two providers are not compared with each other: every
scoreboard runs vLLM and Ember on the same box, and the first full run on the new machine is what this chapter's numbers
start from. It landed close to the old one: bf16 at 128 users gave 3,801 tok/s for Ember and 4,380 for vLLM (3,829 and
4,414 on Modal).

Docker doesn't run on these GPU boxes, so a script installs the same software natively. That caused a problem worth
remembering. The Docker images set three environment variables: device, number format and host. The native setup
didn't. So Ember's server came up "in 8 seconds" because it was serving float32 **on the CPU**. The start-up test in the
next section fell into the same trap twice, once with the wrong device and once with the wrong number format.

> **Lesson:** when a server falls back to something slower, it should say so. Ember now prints after warm-up whether its
> own 4-bit kernel is in use, was unavailable (and why), or was never asked for.

## 24.2 Doing the slow parts once (Steps 84b and 85)

**The kernel, built ahead of time.** `python -m engine.build_kernels` compiles the CUDA kernel for four GPU generations.
It needs no GPU to do so, so it runs as a stage of the Docker build. Next to the binary it writes a record of the
PyTorch version, the CUDA version and a hash of the source. At start-up the engine loads the binary only if all of that
matches, and otherwise compiles as before. Starting from empty caches:

| | server up in |
|---|---|
| bf16 | 30.1 s |
| 4-bit, compiled at start (before) | 119.2 s |
| **4-bit, prebuilt** | **34.1 s** |

The prediction was "within about 15 s of bf16". It came within 4 s.

**The machine, set up ahead of time.** A fresh GPU box spent 7.7 minutes getting to its first token, most of it
installing the CUDA compiler. A Volume, a folder shared between boxes, can hold the finished result: Ember's Python
environment, the prebuilt kernel and the model, all prepared once on a cheap machine with no GPU.

| Ember only, bf16 | from scratch | from the Volume |
|---|---|---|
| CUDA compiler | 304.8 s | not needed |
| Python environment | 87.8 s | 52.9 s |
| model | 31.2 s | read during the start |
| server start to first token | 39.5 s | 58.9 s |
| **total** | **463.9 s (7.7 min)** | **111.8 s (1.9 min)** |

The server start itself is slower from the Volume. Python opens thousands of small files at start-up, and each one
crosses the network file system. Even so, the total is four times shorter. The prediction (2 minutes or less) was met.

## 24.3 Timing a kernel where it runs (Step 86)

Ember picks its matrix kernels by timing them (Chapter 21). At 128 users that choice was wrong. A profile showed 4-bit
steps as slow as bf16 ones (20.5 against 20.0 ms), and three of the four matrices in each layer were using "unpack to
bf16, then cuBLAS" where our own kernel should have won.

**Why the timing was wrong.** It repeated one call 10 times, so the weights and the unpacked copy stayed in the GPU's L2
cache. In a real step, 28 layers of weights stream through and each matrix starts out of the cache:

| one layer, 128 rows, µs | unpack + cuBLAS, repeated | unpack + cuBLAS, out of cache | ours, out of cache |
|---|---|---|---|
| q/k/v | 22.9 | 45.8 | **12.8** |
| o | 17.3 | 34.0 | **10.3** |
| down | 87.1 | 226.6 | **70.7** |

**The first fix was also wrong.** Clearing the cache before each timing made 128 users 4% faster and 32 users **29%
slower**. Clearing the cache by writing to memory leaves the cache full of data that still has to be written back, and
the kernel being timed pays for that. Kernels also run slower back to back inside a recorded graph than one at a time.
The likely reason is the L4's 72 W power limit: during these runs the chip sat at 1,350 MHz and 66 W, where it can
reach about 2 GHz. That fits, but it isn't proof.

**The fix that worked** was to stop imitating the step and use the step itself. For each matrix and each candidate
kernel, record the real decode graph with that one choice changed, and time its replay:

| users | shipped choices | tuned inside the step |
|---|---|---|
| 32 | 7.10 ms | 7.02 ms |
| 64 | 10.93 ms | 10.13 ms |
| 128 | 19.88 ms | **18.24 ms (−8%)** |

One pass takes about 15 minutes of GPU time, once per GPU model, and the result ships with the engine. Through the
server, 4-bit at 128 users went from 3,780 to 3,922 tok/s: 73% of vLLM.

That small gain was itself a clue. The server took about 27 ms per token at 128 users, but the GPU step took 18.2. Where
was the rest?

## 24.4 Two timestamps, and a wrong guess (Step 86c)

**First, a look at data already saved.** Every request's TPOT was in the result files:

| 4-bit, 128 users, ms per token | mean | p50 | p95 |
|---|---|---|---|
| Ember | 26.99 | 27.06 | 28.76 |
| vLLM | 18.94 | 19.03 | 20.07 |

All three are about 8 ms apart. So this is not a few slow steps. Every step pays.

**The guess**, written down before measuring: the GPU sits idle for about 7 ms per step, waiting for Python. Python had
been the problem before (Chapter 22).

**The measurement:** a CUDA event at each boundary of the GPU's work, read later, when the tokens have arrived anyway, so
that measuring adds no wait. For a typical step:

| whole step | GPU: the model | GPU: sampling | GPU idle |
|---|---|---|---|
| 25.1 ms | 20.1 ms | **5.0 ms** | **0.015 ms** |

The guess was wrong. The GPU is never idle. But *sampling*, picking 128 tokens from finished scores, took 5 ms. Measured
alone, it takes 0.74 ms.

**The cause.** Running a profiler on the live server showed about six passes over a table of 128 × 151,936 scores that
no test loop had ever run. They were the **repetition penalty**. Qwen's own settings file asks for a penalty of 1.1, the
server respects it, and the test loops had used 1.0. vLLM reads the same file, so the comparison had been fair all
along. Ember's penalty was just slow: a chain of separate PyTorch operations, each one reading and writing 78 MB.

**The fix** is one Triton kernel that reads each score once, checks whether the token was seen, and writes the result
once: **4.15 → 0.75 ms**, with results identical to the last bit.

| 4-bit, 128 users | tok/s | mean TPOT |
|---|---|---|
| before | ~3,990 | 26.2 ms |
| **after** | **~4,360 (+9%)** | **23.6 ms** |
| vLLM | ~5,320 | 18.9 ms |

> **Lesson:** measure on the GPU's clock before guessing, and profile the real server. The stand-in loop hid the cause,
> because it used different settings from the requests.

## 24.5 FlashAttention-2's ideas for prompts (Step 87)

Chapter 23 left the prompt attention kernel at about 31 TFLOPS, a quarter of what the L4's tensor cores can do. Tuning
its sizes had not helped. This step changed the work instead:

- **Pack the query slots.** Qwen2.5-1.5B has 6 query heads for each key/value head. The old layout padded 6 to 8, so a
  quarter of every multiplication was thrown away. Packed tightly, 126 of 128 slots do useful work.
- **Skip the mask where it can't matter.** A token may only look at positions up to its own. For most tiles of keys,
  every query in the block may see the whole tile, so there is nothing to mask. Only the tiles on the diagonal need it.
- **Use the exponential the GPU has.** GPUs compute 2ˣ natively, not eˣ. Folding the constant log₂e into the scale gives
  the same softmax with the cheaper instruction.

Each one is a switch, so a sweep could test them one at a time and together (one layer, ms):

| case | before | pack | no mask | exp2 | **all three** |
|---|---|---|---|---|---|
| 4 prompts × 2,048 tokens, from position 0 | 1.75 | 1.36 | 1.62 | 1.59 | **1.09** |
| the same, from position 4,096 | 8.19 | 6.51 | 7.63 | 7.41 | **5.31** |
| one 8,192-token prompt | 6.73 | 5.25 | 6.18 | 6.09 | **4.29** |

About **35% less time, 31 → 49 TFLOPS**, better than the predicted 6 ms for the second case. The gains multiply because
they are independent.

One warning from the sweep: with 4 warps per program and large tiles, the kernel ran out of registers and took 50 to 225
ms where the best settings need 1 to 5. Kernel settings have cliffs, not only slopes.

On the scoreboard, the first token on real code came 0.30 s sooner (2.62 → 2.32 s), and 32 users in 4-bit drew level
with vLLM for the first time (3,453 against 3,449 tok/s).

## 24.6 Small kernels, and a lock (Step 88)

The profile of a served step now listed what remained outside the big matrices and attention.

**Sampling, again: 0.82 → 0.24 ms.** When every user wants the most likely token, one kernel can read the model's output
directly, apply the penalty and keep the best score. No copy to float32, no second pass.

**113 tiny sums: about 1.1 ms per step.** The 4-bit kernel of Chapter 23 needs the sum of every group of 32 inputs.
PyTorch's general-purpose sum took 4 to 16.5 µs per call. A dedicated kernel takes 1.3 to 2.3 µs.

> **Lesson:** launched one at a time from Python, the new kernel looked *twice as slow* (32 against 17 µs), because the
> clock was measuring the launch and not the work. Inside a recorded graph, where the server runs it, it is three to
> seven times faster. Time small kernels where they run.

Together: about 4,630 tok/s at 128 users, 87% of vLLM (predicted: 88%).

**The tokenizer and the lock.** A trace of the real-code test showed its 32 requests reaching the engine one at a time,
16 ms apart, although they were sent together. The web server's thread was turning each 6,000-token prompt into tokens,
and the tokenizer's `encode` holds Python's GIL while it works. That delayed the requests, and it also slowed the
engine's thread, which needs the same lock to launch GPU work.

The library has a second function, `encode_batch`, which returns the same tokens and lets go of the lock. For 32 such
prompts on the laptop:

| | time | speed left for another Python thread |
|---|---|---|
| `encode`, on 8 threads | 281 ms | 45% |
| **`encode_batch`, on 8 threads** | **62 ms** | **93%** |

A change of a few lines, and the first token on real code went from about 2.44 to 2.05 s. No kernel was touched.

**Smooth streaming or a fast first token.** When 128 users arrive at once, Ember read their prompts in a few big steps,
the largest over half a second. The first users got one token and then waited 480 ms for the next. A new setting,
`EMBER_MIXED_CHUNK`, limits how many prompt tokens a step may take while somebody is already being answered:

| limit | longest pause | p95 first token | tok/s |
|---|---|---|---|
| none (8,192) | ~480 ms | ~1.35 s | ~4,630 |
| **2,048** | **~160–210 ms** | ~1.47 s | ~4,440 |

vLLM's longest pause is about 170 ms. Neither row is simply better, so this is a decision and not a measurement. It is
on by default since Step 89: people who are reading should not see their text freeze.

After this step, **bf16 was ahead of vLLM at 128 users for the first time** (4,278 against 4,172 tok/s). 4-bit stood at
86%.

## 24.7 Folding the scale into the weights (Step 89)

Chapter 23's kernel multiplied by the raw integers q and applied each group's scale afterwards, in float32. That was the
more precise choice. At 128 rows it was also the expensive one. For every group of 32 weights, each thread did about 128
float32 multiply-adds to apply the scales, against 32 tensor-core instructions for the actual product. It also kept two
sets of running sums in registers, which left no room for bigger tiles.

Three changes:

- **Fold the scale in first.** Turn q into the real bf16 weight `scale · q + min` in registers, just before the multiply.
  The tensor cores then add straight into the result. No second pass, one set of sums, and no group sums at all. This is
  how vLLM's Marlin does it.
- **Split the tile both ways.** Eight warps share a tile as rows × columns, and not by columns only, so what each warp
  loads is used by more multiplications.
- **Load ahead.** Load the next step's inputs before computing on the current ones, so the wait for memory hides behind
  the arithmetic. The compiler won't reorder these instructions by itself.

| 4-bit kernel, 128 rows, µs | Step 82 | folded | folded + loading ahead |
|---|---|---|---|
| lm_head | 2,206 | 1,448 | **1,323** |
| gate+up | 165 | 126 | **120** |

**The price is precision.** The weights are now rounded to bf16 once. The worst error in the tests is about 5.5e-3 of the
largest output, against roughly 3 to 4.7e-3 for unpacking plus cuBLAS. The tests' limit for these configurations was
raised to 1e-2 to match. The bf16 model itself rounds its weights in the same way.

The prediction for the matrices alone, 11.3 → 8 ms per step, was only about half met. Then the choices were tuned
inside the real step again (§24.3), which found more: 17.15 → 15.61 ms per step at 128 users.

## 24.8 The scoreboard

Ember against vLLM 0.35 on the same L4, Qwen2.5-1.5B-Instruct, through the HTTP API, with the 2,048 limit on. Medians of
interleaved runs: 5 for one user and the prompts, 2 for the rest.

| | bf16 Ember | bf16 vLLM | 4-bit Ember | 4-bit vLLM |
|---|---|---|---|---|
| one user, tok/s | **80.7** | 75.5 | **207.7** | 172.1 |
| 8 users | **589** | 537 | **1,476** | 1,234 |
| 32 users | **1,895** | 1,829 | **3,621** | 3,408 |
| 128 users | **4,379** | 4,226 | 5,115 | **5,216** |
| 128 users, p95 time per token | **24.9 ms** | 26.1 ms | 20.6 ms | 20.7 ms |
| 1,024-token prompt, first token | **65 ms** | 70 ms | 74 ms | **67 ms** |
| 4,096-token prompt, first token | **261 ms** | 278 ms | 274 ms | 271 ms |
| real code, tok/s | **1,093** | 1,013 | **1,534** | 1,346 |
| real code, median first token | 2.13 s | **1.94 s** | 2.23 s | **1.89 s** |

> **Later:** Chapter 26 gave 4-bit models one weight layout instead of three. One user of this 1.5B now gets about 5% less (191 against 202
> tok/s on one machine), still ahead of vLLM, for 2 GB less GPU memory.

- **bf16 is ahead of vLLM on S1, S2 and S3**, from 1 to 128 users.
- **4-bit at 128 users is at 98% of vLLM** (5,115 against a predicted 5,100). On the first scoreboard, in Chapter 21, it
  was 550 against 5,011.
- **What is still behind:** the first token on real code (0.2 to 0.3 s, part of it the price of the 2,048 limit), and
  4-bit on short prompts (74 against 67 ms).
- **What this does not show:** one model, one GPU type, one vLLM version, every engine at its defaults. SGLang was not run
  again on this machine.

**Cost:** about **\$5.50** for these steps, estimated from the hours the machines ran. With Chapters 18–23's \$10.22, all
GPU work so far comes to about **\$15.70**.

## Summary

- Slow parts done once: the CUDA kernel is built into the image (4-bit start 119 → 34 s), and a Volume holds the
  environment and the model (fresh machine to first token 7.7 → 1.9 min).
- Kernels timed alone gave wrong choices, first with a warm cache and then with a badly emptied one. Timing them inside
  the real decode step worked.
- Two GPU timestamps showed the GPU was never idle, against the prediction. The missing time was the repetition penalty:
  4.15 → 0.75 ms.
- Packed queries, no mask below the diagonal and exp2 took prompt attention from 31 to 49 TFLOPS.
- A tokenizer that lets go of Python's lock brought the first token on real code from about 2.44 to 2.05 s.
- Folding the 4-bit scales into the weights, better tiling and loading ahead took 4-bit at 128 users from 4,458 to 5,115
  tok/s.
- bf16 is ahead of vLLM from 1 to 128 users. 4-bit is ahead up to 32 users and at 98% at 128. The first token on real
  code is still behind.

**Next:** Chapter 25 builds the feature Ember is named after: models that sleep and wake without losing conversations, and
several models on one GPU. The CPU measurements Chapter 17 owes are still to come.
