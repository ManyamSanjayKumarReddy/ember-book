---
title: "Matching llama.cpp: threads, clocks and heat"
summary: Chasing a 20% decode gap with llama.cpp - a leaner kernel that was faster alone but slower in the model, the discovery that the CPU was running Ember at 920 MHz, a spin-waiting thread pool, one Rust call per token, and the gap closed.
---

> **What you'll learn in this chapter**
>
> - How to count the work a kernel does per weight block, and how to cut it
> - Why a kernel can be faster on its own and slower inside the model
> - How a modern Intel CPU chooses its own clock, and why sleeping threads lower it
> - Measuring "tokens per GHz" to separate the code from the clock
> - Building a spin-waiting worker pool in Rust: atomics, a job epoch, and sleeping after a while
> - Why per-call overhead adds up when a decode step makes 36 calls
> - How to keep a result honest when the power source changes mid-run

> **Key concepts**
>
> - **Intel HWP (hardware P-states):** the CPU picks its own clock from how busy and how memory-stalled the cores
>   look, not just from the operating system's request.
> - **Busy-waiting (spinning):** a thread that loops checking for work instead of sleeping. Fast to react, and it
>   looks busy to the CPU.
> - **Tokens per GHz:** decode speed divided by the measured clock: how much work each cycle does, independent of
>   the clock the CPU chose.
> - **Epoch counter:** a number bumped once per job, so workers can tell a new job from one they've already done.
> - **Call overhead:** converting arguments, releasing and re-taking Python's lock (the GIL), and waking threads, paid
>   on every Python → Rust call.

## 14.1 The gap

Chapter 13 ended with Qwen2.5-3B decoding at 7.6 tok/s against llama.cpp's 9.1, on the same file, measured in the
same process and interleaved. Decode reads every weight once per token, so both engines should be limited by memory
bandwidth and run at about the same speed. They didn't.

The working hypothesis (Step 44): on this laptop the clock drops when it's hot, and then the **work done per byte**
starts to matter. Ember's decode kernel (`vnni::dot_rows`) did a lot of it per Q4_K super-block of 256 weights. For
each of the 8 sub-blocks of 32 it:

- decoded the 6-bit scale with scalar bit operations;
- multiplied $d \cdot \text{sc} \cdot s_x$ in scalar code and broadcast it;
- converted the integer sum to float and did an FMA on 8 lanes;
- added the offset term in scalar code.

That is roughly **100+ instructions per super-block per input row**, besides the 8 `vpdpbusd` that do the real work.
llama.cpp's kernel converts to float once per super-block, because its inputs have one scale per 256 values (which
Chapter 13 rejected for accuracy).

## 14.2 A leaner kernel, same math

The plan was a decode kernel that computes exactly the same thing (same rounding, results equal up to summation
order) with far fewer instructions:

1. **Reduce before scaling.** The 8 `vpdpbusd` results of a super-block (8 lanes each) are summed down by a tree of
   horizontal adds into 2 vectors holding one integer sum per 16 values. Then 2 converts and 2 FMAs per super-block
   instead of 8 + 8.
2. **Scales as vectors.** Decode all 8 scales and 8 minimums of a Q4_K block together with llama.cpp's 32-bit mask
   trick (a few integer operations for all 16), then $d \cdot \text{sc} \cdot s_x$ for all 8 sub-blocks in one vector
   multiply. Q6_K's 16 signed scales are loaded and widened in one go.
3. **Offset terms as vectors.** Q4_K's $d_{\min} \cdot \text{mn} \cdot$ (sum of 32 rounded inputs) for 8 sub-blocks
   in one FMA (the input quantizer now also stores per-32 sums), Q6_K's in two. They accumulate in a vector, so there
   is only one horizontal sum per output, at the very end.
4. **Small overheads.** Attention for one row was 16 tiny parallel tasks (~35K multiply-adds each), so it runs on one
   core when the whole job is small. SiLU for one row ran on one core, so it is split by elements instead.

The prediction: about 3× fewer instructions per super-block. If the heat hypothesis was right, decode would gain
10–20% and most of the gap would close. If decode was purely memory-bound, little would change, and that would settle
the question too.

**Correctness:** the lean kernel matches the scalar reference for all formats and 1–4 rows. The test was then checked
the other way round: a deliberately broken lane order makes it fail, so the test really covers the reduction tree.

**On its own, it was faster.** One decode row through a 3B matrix, data hot in cache so the numbers show the compute
saved:

| Matrix | Old kernel | Lean kernel |
|---|---|---|
| ffn_gate (Q4_K) | 0.47 ms | 0.28 ms |
| ffn_down (Q6_K) | 0.93 ms | 0.79 ms |

## 14.3 Faster alone, slower in the model

In the model, on battery, the lean kernel made decode **slower**: median **4.6 against 7.1 tok/s** over 8
interleaved rounds. Worse, *every* phase of the step got slower, including ones the kernel doesn't touch: the norm
went from 0.2 to 0.4 ms, attention from 6 to 11 ms.

When code you didn't change gets slower, look at the machine. A small sampler read each core's current clock
(`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`) every 10 ms during the runs:

> **~920 MHz with the lean kernel, against 1,360–1,920 MHz with the old one.**

The CPU picks its own clock (Intel **HWP**, hardware P-states). In power-saving mode, code that mostly waits for
memory gets a low clock, because a higher one wouldn't make it faster. The lean kernel does less work per byte, so it
*looks* more memory-bound, and the CPU lowered the clock. Then the whole step ran at 900 MHz: attention, norms and the
Python glue, all of which are compute-bound.

So the question became: what clock does llama.cpp get, and how much does each engine do per cycle? A three-way
interleaved run with clock sampling:

| | Decode (median) | Clock (median) | tok/s per GHz |
|---|---|---|---|
| Ember, old kernel | 7.57 tok/s | 1,751 MHz | 4.32 |
| Ember, lean kernel | 7.13 tok/s | 1,686 MHz | 4.23 |
| llama.cpp | 9.66 tok/s | 2,186 MHz | 4.42 |

(The charger was plugged in during this run, so the absolute numbers mix conditions. Each round still compares like
with like, because the arms are interleaved.)

**The gap was the clock, not the code.** Per GHz, Ember was within 2–4% of llama.cpp. llama.cpp got a 25% higher
clock.

Why? **llama.cpp's threads busy-wait** between operations. The CPU sees 100% busy cores doing compute and keeps the
clock up. Ember's Rust threads (rayon) go to sleep within microseconds of finishing a task. A decode step is about 10
short parallel pieces per layer with gaps between them. So between pieces the CPU sees idle cores, and lowers the
clock.

This is the same effect Chapter 13 met from the other side: PyTorch's OpenMP threads spin after each op, which made
them bad neighbours for the Rust pool. Here, spinning is exactly what Ember was missing.

## 14.4 A spinning worker pool

Step 44b: a small worker pool, `rust/src/spin.rs`, whose idle workers spin instead of sleeping:

- **N − 1 worker threads**, and the calling thread works too.
- `run(n_tasks, f)` publishes the job (a `Fn(task index)`) and bumps an **epoch** counter. Workers waiting for work
  spin on that counter with the CPU's `pause` hint (`std::hint::spin_loop`).
- Workers grab task numbers from an **atomic counter**, so fast cores (P-cores) simply take more tasks than slow ones
  (E-cores).
- The caller spins until every worker has reported back. **No locks and no allocation per job.**
- **After 5 ms without a job, a worker sleeps** on a condition variable. 5 ms covers the Python glue between layers
  or between tokens (~0.1–1 ms), and an idle engine doesn't burn the battery.
- It is used only for decode-sized work (≤ 4 rows: packed matmuls, decode attention for long contexts, decode SiLU).
  Prompts stay on rayon, which is fine for big parallel jobs.

The heart of it is short. The caller:

```rust
// publish the job, then wake anyone asleep
unsafe { *sh.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), *const Job>(f)) };
sh.n.store(n, Ordering::Relaxed);
sh.next.store(0, Ordering::Relaxed);
sh.pending.store(self.workers.len(), Ordering::Relaxed);
sh.epoch.fetch_add(1, Ordering::Release);
if sh.sleeping.load(Ordering::Acquire) > 0 {
    let _l = sh.lock.lock().unwrap();
    sh.wake.notify_all();
}
take_tasks(sh, f);                                  // the caller works too
while sh.pending.load(Ordering::Acquire) > 0 {      // then waits, spinning
    std::hint::spin_loop();
}
```

And each worker, waiting for a new epoch:

```rust
let e = sh.epoch.load(Ordering::Acquire);
if e != seen { seen = e; break; }                   // a new job: go and take tasks
std::hint::spin_loop();
// ... every 4096 spins, check the time; after SPIN_FOR (5 ms) without a job,
// sleep on the condition variable, re-checking the epoch under the lock
```

The memory ordering is the subtle part. The job pointer is written *before* the `Release` increment of `epoch`. A
worker reads it only after an `Acquire` load sees that increment, and `run` doesn't return, so the job stays alive,
until every worker has decremented `pending`. The sleeping path checks the epoch **under the same lock** that `run`
takes to notify, so a wake-up can't be lost between "no new job" and "go to sleep". The `unsafe` blocks carry comments
saying exactly this.

**Tests:** every task runs exactly once over 50 rounds of 7 job sizes (0 to 1,000 tasks), and workers that have gone
to sleep wake up for the next job.

**Results** (on AC, 3B model, 6 interleaved rounds, clocks sampled):

| Arm | Decode tok/s | Clock MHz | tok/s per GHz |
|---|---|---|---|
| rayon + old kernel (before) | 7.55 | 1,715 | 4.40 |
| spinning pool + old kernel | 7.36 | 1,746 | 4.21 |
| **spinning pool + lean kernel** | **8.09** | 1,831 | 4.42 |
| llama.cpp | 9.08 | 1,864 | 4.87 |

Together, the lean kernel and the spinning pool gave **+7%**, and Ember's clock was now close to llama.cpp's (1,831
against 1,864 MHz). The remaining ~12% on AC was *per cycle*: llama.cpp did more per GHz in this run.

**A cost found later (2026-12-16).** Spinning has a price when the laptop is *not* idle. With IntelliJ, a web dev
server and Chrome busy (load average 7–9 on 12 logical CPUs), Qwen2.5-0.5B int8 decoded at **10.8 tok/s** through the
Rust path with its default 10 threads, and at **21–23 tok/s** with 2–4 threads. This is **oversubscription**: more
threads want to run than there are free cores, so the operating system takes turns. A job ends only when its *last*
task ends, so one switched-out worker stalls the whole step while the others spin for nothing. On an idle laptop all 10
cores help, because work stealing gives the slow E-cores fewer tasks. Making the pool cope with a busy machine is
planned work, with a bar: no loss when idle, and no worse than 2 threads when busy.

## 14.5 One Rust call per token

Where did a decode step's 114.6 ms go now?

| Part | ms |
|---|---|
| the 36 `forward_layer` calls | 97.8 |
| …of which inside the layers | 92.4 |
| …of which **call overhead** | **5.4** |
| lm_head | 12.3 |
| **other Python** (embedding, final norm, bookkeeping) | **4.5** |

Call overhead is converting ~10 Python arguments per call, releasing and re-taking Python's lock, and waking the pool,
36 times per token. With the "other Python", that is **~10 ms, 9% of the step, that llama.cpp doesn't pay**.

**Step 44c: hand the weights over once.** `engine_rs.Layers` (in `rust/src/python.rs`) receives every layer's
weights once, when the model loads. It keeps the NumPy arrays alive and stores their raw pointers. Then
`Layers.forward` checks all layers and runs them in **one hand-off** to the thread pool (`layer::forward_layers`; the
per-layer code was split into `check` and `layer_body`). The model calls it once per forward pass. So the arguments
are converted once per step instead of 36 × 10 times, Python's lock is released once, and there is no Python between
layers.

Same results as before: every suite unchanged (int8 decode against PyTorch 2.3e-6; Q4_K_M Rust against PyTorch KL
0.0042).

## 14.6 The final comparison

3B Q4_K_M decode, everything together:

| | AC (6 rounds) | Battery (8 rounds, stable) |
|---|---|---|
| Ember: rayon + old kernel (start of this chapter) | 7.16 tok/s | — (5.5–7 in earlier battery runs) |
| Ember: spinning pool + old kernel | 8.22 | 5.54 |
| **Ember: spinning pool + lean kernel** | 7.59 | **7.44** (clock 1,900 MHz) |
| llama.cpp | 8.24 | 7.21 (clock 2,009 MHz) |

Honesty about the AC column: the charger was **unplugged during that run**, so its absolute numbers mix conditions.
The battery run had stable power throughout.

- **The gap is closed.** On stable battery power the final version (spinning pool + lean kernel) is ~3% *ahead* of
  llama.cpp. In the AC run, the spinning pool with the old kernel matched llama.cpp (8.22 against 8.24), while the
  lean kernel came out 8% behind, in the run whose power source changed part-way.
- **Old vs lean kernel:** the lean one won 2 of 3 comparisons (+10% in 14.4, +34% on stable battery) and lost one
  (−8%, the run where the power source changed). The lean kernel stays, and the A/B switches were removed. The old
  `dot_rows` still serves Q8_0.
- **The cost:** while generating, idle workers spin instead of sleeping. llama.cpp does the same. They sleep 5 ms
  after the last job, so an idle engine uses no CPU.

## 14.7 What this chapter is really about

The gap was never mostly arithmetic. It was the **CPU's clock policy**. Sleeping threads and memory-bound code get a
lower clock, as low as 920 MHz in the worst case, while llama.cpp's spinning threads keep it up. Fixing that (the
spinning pool), then trimming per-step overhead (one call instead of 36), closed it.

Three habits came out of it, and they are the core of Appendix D:

1. **Measure the clock alongside the speed.** "tok/s per GHz" separates "my code is slower" from "my code got a
   slower CPU".
2. **When untouched code gets slower, suspect the machine**, not the change.
3. **Interleave, and record the conditions.** Two of this chapter's runs had the power source change mid-run. They
   are reported, labelled, and not used to decide anything on their own.

## Summary

- Ember decoded 3B ~20% slower than llama.cpp, on the same file, with the same bytes to read.
- A lean decode kernel (reduce before scaling, scales and offsets as vectors) cut instructions per super-block about
  3× and was faster alone, but slower in the model.
- Sampling the clock showed why: the CPU (Intel HWP) gave memory-bound-looking code and sleeping threads as little as
  920 MHz. Per GHz, Ember was within 2–4% of llama.cpp.
- llama.cpp's threads spin. A spin-waiting pool in Rust (an epoch counter, atomic task numbers, sleep after 5 ms)
  brought Ember's clock up to llama.cpp's. On a busy laptop the same pool loses half its speed (oversubscription), a
  weakness found later and still to fix.
- One Rust call per token instead of 36 removed ~10 ms of overhead per step.
- Result: ~3% ahead of llama.cpp on stable battery power, and level with it on AC (with the old kernel, in a run
  disturbed by a power change).

**Next:** decode now matches llama.cpp. Prompts still trail it (Chapter 13: 30 against 40 tok/s on 3B). Chapter 15
changes how the weights are laid out in memory, and gets past llama.cpp.
