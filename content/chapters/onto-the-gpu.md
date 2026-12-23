---
title: "Onto the GPU: a reference path and one attention kernel for all users"
summary: Renting a GPU by the second with a hard budget and nothing left running, the engine on CUDA as a reference, a bf16 bug hiding in attention scores of 1,700, a first Triton kernel written and debugged on a laptop with no GPU, a float32 accuracy bar missed twice and explained, and decode for 16 users going from 62 to 464 tokens per second.
---

> **What you'll learn in this chapter**
>
> - How to rent a GPU for minutes at a time without risking the budget
> - What changes when the same Python model runs on a GPU, and what a reference path is for
> - Why a 16-bit format's error depends on the size of the numbers, not just its digits
> - What "launch-bound" means, and why plain PyTorch decode uses a quarter of an L4
> - Writing a GPU kernel in Triton: programs, grids, and the online softmax
> - Debugging a GPU kernel on a laptop with no GPU, and where that stops working
> - Telling a rounding difference from a bug, with a third, exact answer

> **Key concepts**
>
> - **CUDA, kernel, launch:** CUDA is NVIDIA's way to run code on its GPUs. A *kernel* is one function run on the GPU by
>   thousands of threads at once; the CPU *launches* it (~5–10 µs each) and moves on without waiting.
> - **SM, warp, thread block:** the GPU is made of *streaming multiprocessors* (the L4 has 58); threads run in groups
>   of 32 (*warps*); a kernel's threads are split into *blocks*, each running on one SM.
> - **Host / device, synchronize:** the *host* is the CPU and its RAM, the *device* the GPU and its memory. Launches
>   are asynchronous, so timing needs `torch.cuda.synchronize()` first.
> - **GPU memory bandwidth:** the L4 reads its 24 GB at ~300 GB/s, 15× this laptop's RAM. Decode is still limited by it.
> - **bf16 / fp16:** 16-bit floats. bf16 keeps float32's range with fewer digits; GPUs compute with them much faster.
> - **Launch-bound:** the GPU waits for the CPU to launch the next small kernel, rather than for memory or math.
> - **Serverless GPU (Modal):** code runs in a container on a rented GPU only while it runs, billed per second.
> - **Triton, program, grid:** GPU kernels written in Python; each *program* works on blocks of data, the *grid* says
>   how many run.
> - **Online softmax:** softmax in one pass, with a running maximum and sum, so scores are never stored.
> - **Split-K / FlashDecoding:** several programs share one user's positions, so a single long conversation still
>   keeps many SMs busy.

This chapter covers engine Steps 55–56, the start of Stage 9's GPU part. Everything in it ran on a rented NVIDIA L4,
in about 8 minutes of GPU time in total. The whole GPU part so far cost **\$0.13**.

## 18.1 Renting a GPU without losing the budget

The laptop has no GPU, so the GPU stages run on a rented one. The rule from the vision (Chapter 28) applies: the price
comes first, then the go-ahead.

The choice was **Modal**, a *serverless* GPU service. A Python function is marked with the GPU it needs; `modal run`
builds a container, runs the function on that GPU, and stops. Billing is per second, and nothing is billed between
runs. The GPU is an **NVIDIA L4**:
- 24 GB of memory at ~300 GB/s;
- the Ada generation, with bf16, int8 tensor cores and CUDA graphs;
- \$0.74 an hour, plus about \$0.30 for the CPU cores and RAM attached to the container (`modal billing rates`).

A budget was set before anything ran: **at most \$20 this month**, out of \$30 of credits. That turned into rules,
written in the build log before the first run:

- every function has a `timeout`, so nothing can run on by mistake;
- nothing is deployed or kept warm;
- the model is downloaded by a **CPU-only** function, so no GPU time is spent downloading;
- spend is checked with `modal billing summary` after each session and kept in a table in the build log.

One more rule came from experience. On another GPU provider, earlier, every GPU had been switched off, but a 100 GB
storage volume had been left on. It kept billing until the credits were gone. Storage is easy to forget because
nothing seems to be running. So here **nothing is stored between sessions**:
- each session downloads the model again (about 30 s, under a cent);
- every session ends with `gpu/end_session.sh`, which deletes the volume, stops any app still running, and prints
  the proof: no volumes, all apps stopped, the month's spend.

The cost of a session is small enough to show here in full:

| | GPU time | cost (Modal's own figure, cumulative) |
|---|---|---|
| Step 55: image builds and download on CPUs, 2 check runs | ~4 min | \$0.08 |
| Step 56: 1 model check, 4 unit-test runs | ~4 min | \$0.13 |

## 18.2 The reference path: the same model on CUDA

Chapter 2's PyTorch model was tested against Hugging Face, and every CPU kernel since then was tested against that
model. GPU kernels need the same thing: a simple, trusted way to compute the same answer. The first GPU step adds
no kernels of ours. It makes the existing Python model run on the GPU with PyTorch's own CUDA kernels.

The change is small, because everything already went through one place (`forward_batch`):

- `Transformer.load(..., device="cuda")` (and `--device cuda`): each weight goes to the GPU as it is read, so the host
  never holds them all;
- the RoPE tables and the whole paged KV pool from Chapter 17 live in GPU memory;
- tokens and indices are moved there; logits come back to the host, where sampling stays for now;
- the Rust paths and the CPU-only formats (int8, packed GGUF) are refused on a GPU with a clear message.

The checks ran in one GPU session, each against our CPU float32 model in the same container:

| check | result |
|---|---|
| GPU float32 | KL 2e-10, the same 32 greedy tokens; max \|diff\| 1.2e-3 |
| 4 users in one batch vs each alone (GPU float32) | max \|diff\| 3.4e-5 |
| a request sharing the first 40 positions of another (copy-on-write on the GPU) | identical (diff 0); the other request untouched |

The float32 bar had been max \|diff\| < 1e-3, and 1.2e-3 misses it. The bar was badly chosen: logits here are 20–30,
so that is a relative difference of ~5e-5, and KL 2e-10 with identical text says both compute the same thing. It
stays on record as missed rather than being moved afterwards.

Before any GPU minute was spent, the CPU test suite found a bug in the new code. The model asked its embedding
matrix which device it was on, but the quantized embeddings (Chapter 6's int8, Chapter 12's GGUF) have no such
attribute. The device now comes from the final norm, which is always a plain tensor.

## 18.3 A bug hiding in numbers of 1,700

GPUs are fast with 16-bit floats, so the real target is bf16, not float32. The bar was set before running, using
what bf16 normally costs: KL < 1e-2 and the same top token at ≥ 95% of positions. The first run failed badly:

| | KL mean (max) | top-1 | greedy tokens the same |
|---|---|---|---|
| ours, bf16, first run | **0.23** (6.4) | 89% | 9 of 32 |
| Hugging Face's own bf16 on the L4 (yardstick) | 4.5e-3 (0.085) | 97.3% | |

Hugging Face's own model, run in bf16 on the same GPU, was added as a yardstick for what bf16 should cost. Ours was 50
times worse. A tiny model had given KL 1.5e-3 in bf16, so this was something specific to Qwen2.5.

The diagnosis didn't need the GPU. bf16 rounds the same way on a CPU, and Qwen2.5-0.5B is the same family at a third
of the size. The first question was how big the numbers flowing through attention get:

> **Attention scores q·k/√D reach 1,676 in layer 0 and 1,576 in layer 8.**

That comes from Qwen2.5's biases on q and k. Our attention stored the scores in bf16 before the softmax. bf16 has 8
significant bits, so between 1,024 and 2,048 it can only hold every 8th number, and a score could be off by up to ±4.
The softmax exponentiates scores, so an error of 4 becomes a factor of e⁴ ≈ 55 in a weight.

The fix: compute the scores and keep them in float32. This is also what FlashAttention does: its scores live in
float32 registers, and only the probabilities are cast to 16 bits for the multiply with V. On the 0.5B model:

| | KL vs float32 | top-1 |
|---|---|---|
| ours, bf16, scores in bf16 | 0.017 | 93% |
| ours, bf16, scores in float32 | 0.007 | 98.7% |
| ours, bf16, the whole attention in float32 | 0.010 (no further gain: noise between 75-position samples) | 98.7% |
| Hugging Face bf16 | 0.004 | 98.7% |

Back on the L4 with the 1.5B model, the fix gives **KL 5.1e-3 and 97.3% top-1, the same as Hugging Face's 4.5e-3 and
97.3%**. The greedy text now stays the same for 11 tokens, then picks "improvements" where float32 picks
"advancements". bf16 is expected to drift like that eventually. For float32 models `.float()` changes nothing, so
every CPU result in this book is unchanged.

> **Lesson:** a 16-bit format's error depends on how big the numbers are, not just on how many digits it keeps.
> Before choosing the precision of a step, look at the largest values that pass through it.

## 18.4 The first GPU speed: a quarter of the L4

One user decoding with the reference path in bf16 (128-token prompt, 64 steps, best of 3):

| users | total tok/s | per user |
|---|---|---|
| 1 | 26.0 | 26.0 |
| 4 | 47.1 | 11.8 |
| 16 | 63.9 | 4.0 |

The ceiling comes from the same arithmetic as Chapter 5, with a faster memory. 3.1 GB of bf16 weights read at
~300 GB/s allows **~97 tokens per second**. One user gets 26, about 27%.

The guess before measuring was 25–40, because plain PyTorch decode is **launch-bound**. A decode step is ~28 layers ×
~25 small kernels, each launched from Python at several microseconds apiece. The GPU finishes most of them faster
than the next one arrives. This is Chapter 14's problem again, in a new place: there, 36 calls per token across the
Python/Rust boundary cost more than they should.

The second line is the more interesting one. Sixteen users get only 2.5× the total of one. The weights are read once
per step for all of them, as intended. But attention runs one user at a time (`_attend` per sequence, ~12 kernels ×
28 layers per user), so the number of launches grows with the number of users. Chapter 17 met exactly this on the
CPU and fixed it by doing all users' attention in one Rust call. The GPU needs the same thing: one kernel.

## 18.5 One kernel for all users

Step 56 writes that kernel: decode attention for every user in one launch, reading each user's keys and values
straight from the block pool through its block table. This is vLLM's *PagedAttention* for decode. The decode path
per layer goes from ~12 kernels per user to two kernels for everyone:
- one indexed write stores every user's new key and value in its block;
- one kernel does every user's attention.

**Why Triton.** Triton writes GPU kernels in Python. Instead of describing what each of thousands of threads does,
you describe what one *program* does with whole tiles of data, and Triton maps it onto threads. It came with PyTorch,
needs no compiler in the container, and compiles in seconds. It is still a hand-written kernel: we choose the tiles,
the loads and the loop. CUDA C++ remains an option if a profile ever shows Triton holding us back.

**The design:**

- **Grid = users × KV heads.** Each program takes one user and one KV head.
- **GQA for free.** Qwen2.5-1.5B has 12 query heads sharing 2 KV heads, so G = 6 query heads use each key. The
  program handles all 6 together, so every key and value is read from memory once for all of them. `tl.dot` needs
  at least 16 rows, so the 6 are padded to 16.
- **Walking the block table.** The program reads the user's table one 16-position block at a time. Block ids are
  widened to 64 bits before multiplying, so a big pool can't overflow the offset.
- **Online softmax.** A softmax seems to need two passes, one to find the largest score and one to add up.
  The online form keeps a running maximum m, a running sum l and a running output. When a new block raises the
  maximum to m′, the old sum and output are scaled by e^(m − m′). One pass, and no scores are ever stored. All of it
  is in float32, as §18.3 taught.
- **16-bit models:** scores from bf16 inputs (exact products, float32 sums); probabilities cast to bf16 for the
  multiply with V, as in FlashAttention. **float32 models:** `input_precision="ieee"`, so Triton doesn't quietly use
  TF32 (a 10-bit shortcut some GPUs take for float32 matmuls).

In the model, the per-step bookkeeping is done once per step, not per layer. The host builds the padded block
tables, the lengths and each user's write slot, and copies them to the GPU in one go. All 28 layers reuse them. Prompt
chunks keep the reference path for now.

## 18.6 Debugging a GPU kernel without a GPU

Triton has an **interpreter mode**: with `TRITON_INTERPRET=1` set, a kernel runs on the CPU through numpy, slowly but
exactly. So the kernel was written and tested on the laptop, for free. The GPU was only used once the tests passed.

The interpreter has two limits, both met on the way:

1. **A value loaded from memory can't be a `for` loop bound** ("only 0-dimensional arrays can be converted"). The
   compiled kernel allows it. A `while` loop does the same work in both.
2. **Its `tl.dot` on bf16 inputs is wrong.** The kernel's bf16 result was off by 8e8. To find out whether the kernel
   or the interpreter was at fault, three tiny kernels were tried: a bf16 copy and a bf16→float32 conversion were
   exact, but a plain 16×16 bf16 matrix product was off by ~2e10. On the laptop, the 16-bit branch is therefore tested
   with fp16, which numpy supports; bf16 is tested on the GPU.

## 18.7 A float32 bar missed twice, and a third answer

The unit test compares the kernel with a plain PyTorch version on random data:
- lengths 1, 15, 16, 17 (around a block edge), 100, 257 and 1,000, mixed in one batch;
- blocks scattered at random through the pool;
- 12/2, 14/2 (G = 7) and 16/16 heads.

To mimic Qwen, one head's queries are scaled ×8 so that its scores are large.

On the laptop everything passed. On the L4, one case did not: 1,000 positions, float32, max \|diff\| **1.35e-5**
against a bar of 1e-5. The interpreter had given 2e-6.

The difference between two float32 results doesn't say which one is wrong. So the test was changed to measure both
against a **third, exact answer**: the same inputs in float64. A second bar was set before rerunning: the kernel's
error must be no more than 2× PyTorch's own float32 error. It missed that too. The kernel was at **1.1e-5**, PyTorch
at 2.1e-6.

Two hypotheses, each tested with one cheap GPU run (~15 s, under half a cent):

1. **`tl.exp` is a fast approximation on GPUs** (the interpreter uses numpy's exact one). Switching to the
   exactly-rounded exponential changed nothing (1.13e-5). Rejected.
2. **The size of the scores.** If the error comes from rounding in the 128-term q·k sums, it should grow with the
   scores. The same case with the big head at ×1, ×4 and ×8:

| big head | kernel error (vs float64) | PyTorch float32 error |
|---|---|---|
| ×1 | 7.2e-7 | 2.4e-7 |
| ×4 | 4.7e-6 | 8.7e-7 |
| ×8 | 1.1e-5 | 2.1e-6 |

The error grows in step with the scores. The kernel adds each q·k sum in a different order than cuBLAS, and large
scores magnify the rounding. That's float arithmetic, not a logic bug: a bug gives errors around 0.1, not 1e-5.

What decides whether it matters is the model. With the kernel against the reference path, from the same caches,
4 users × 12 decode steps:

| | max \|logit diff\| | KL mean | top-1 | bar |
|---|---|---|---|---|
| float32 | 9.4e-5 | 3e-12 | 100% | KL < 1e-6, same tokens: pass |
| bf16 | 0.62 | 3.4e-4 | 97.9% (1 near-tie of 48 flips) | KL < 1e-3: pass |

The float32 model shows nothing, even with Qwen's real scores of 1,676. In bf16, the 1.1e-5 is 400× smaller than
bf16's own rounding (one bf16 step at 1–2 is 7.8e-3; the kernel's bf16 error is exactly that). For scale, Step 55's
path already gives KL 2.5e-4 between a batch of 4 and each user alone in bf16.

The test now asserts what was measured: a float32 error below 2e-6 per unit of score scale. That still fails on any
real bug. Both missed bars stay in the build log. If float32 accuracy ever matters more, the fix is known: split each
q·k sum into pieces.

> **Lesson:** when two implementations disagree, compute a third, exact answer. Then change one thing at a time,
> each with a prediction, until the difference follows something you control.

## 18.8 Results: 7.5× for 16 users

Decode speed, bf16, the same run with the kernel switched on and off (128-token prompt, 64 steps, best of 3):

| users | Step 55: per-user attention | **Step 56: one kernel** | gain |
|---|---|---|---|
| 1 | 25.7 tok/s | **33.1** | 1.3× |
| 4 | 47.1 | **126.8** | 2.7× |
| 16 | 62.1 | **463.9** | **7.5×** |

The guesses were 30–40 for one user and at least 200 for 16. Total speed now grows almost in step with users: 16
users give 14× one user, as it should when the weights are read once per step.

The kernel alone, one layer, bf16, Qwen2.5-1.5B's heads:

| users × positions | time | bandwidth (keys and values read) |
|---|---|---|
| 1 × 1,024 | 71 µs | 15 GB/s |
| 1 × 8,192 | 418 µs | 20 GB/s |
| 16 × 1,024 | 69 µs | **243 GB/s** (81% of ~300) |
| 64 × 1,024 | 263 µs | **256 GB/s** (85%) |

With many users the kernel reads at the memory's speed. With one user it does not. Only 2 programs run (one per KV
head), so 2 of the L4's 58 SMs do all the work. At 8,192 positions that's 0.42 ms per layer, or 12 ms per token over
28 layers, so a long single conversation would be limited by attention. The fix is **FlashDecoding** (*split-K*):
several programs each take a slice of one user's positions, and a small second kernel combines their partial
results with the same online-softmax rescaling. The measurement now says when it's needed.

## 18.9 What's next

One user at 33 tok/s is still only a third of what the L4's memory allows. The rest of each step is ~15 separate
small kernels per layer (norms, matmuls, RoPE, SiLU, additions), all launched from Python. In order:

1. **CUDA graphs:** record a whole decode step once and replay it with one launch (Chapter 19).
2. **4-bit weight kernels:** read the packed weights directly, 4× fewer bytes than bf16 (Chapter 13's idea, for a
   very different memory system; Chapter 20).
3. **The split over positions** for long conversations.

Then the first scoreboard runs against vLLM, after its price has been shown and agreed.

## Summary

- GPU work runs on a rented L4 billed per second, under a \$20 cap. Every function has a timeout, the model downloads
  on CPUs, and nothing stays stored or running between sessions. The whole GPU part so far: \$0.13.
- The engine runs on CUDA as a reference path: float32 matches the CPU (KL 2e-10, same text), and batching and
  copy-on-write work on the GPU pool.
- bf16 first failed badly (KL 0.23). Qwen2.5's attention scores reach 1,676, where bf16 rounds by up to ±4. Keeping
  scores in float32 brings it to Hugging Face's own bf16 error.
- Plain PyTorch decode is launch-bound, at 26 tok/s against a ~97 ceiling, and attention one user at a time kept 16
  users at 64 tok/s in total.
- A Triton kernel does every user's decode attention in one launch through the block tables, with an online softmax
  in float32. It was written and tested in Triton's interpreter on the laptop; bf16 needs the real GPU, because the
  interpreter's bf16 matmul is broken.
- A float32 bar was missed twice. Measuring against an exact answer showed the error grows with score size: rounding
  in long sums, invisible in the model.
- Decode: 1 / 4 / 16 users at 33 / 127 / 464 tok/s, up to 7.5× faster. The kernel reads at 81–85% of the memory's
  speed with many users. A single long conversation needs FlashDecoding.

**Next:** Chapter 19 removes the launches with CUDA graphs, then finds and fixes what the GPU itself still wastes.
