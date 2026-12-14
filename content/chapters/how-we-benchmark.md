---
title: How we benchmark
summary: The measurement method behind every number in the book - the machine, fixed workloads, the noise sources on a laptop, interleaving, when to use the median, the minimum or the best, the cache trap, clocks and tokens per GHz, decision rules set in advance, comparing fairly with llama.cpp, and a checklist.
---

Every chapter of this book rests on measurements taken on a thin laptop that heats up, changes its clock, and runs on
battery half the time. Most of the method below was learned by getting a number wrong first. This appendix collects it
in one place, with the chapter where each rule came from.

## D.1 The machine

| | |
|---|---|
| CPU | Intel Core i5-1334U: 2 P-cores (with hyper-threads) + 8 E-cores = 10 cores, 12 threads |
| Vector instructions | AVX2, FMA, F16C, **AVX-VNNI** (no AVX-512) |
| Caches | L2: 1.25 MB per P-core, 2 MB shared by each group of 4 E-cores; L3: 12 MB shared |
| RAM | 14 GB usable, ~19–21 GB/s measured streaming bandwidth |
| GPU | none |

Two properties of this machine shape everything:

- **Decode is memory-bound.** At ~20 GB/s, a model's decode speed is capped at roughly bandwidth ÷ bytes of weights
  (Chapter 10's roofline). Most "is this fast?" questions start by comparing against that ceiling.
- **It's a laptop.** It throttles when hot, lowers its clock on battery, and picks its own clock from how busy the
  cores look (Chapter 14). A benchmark here measures the code *and* the conditions.

## D.2 Fixed workloads

`python -m engine bench` (Chapter 5) is built so that two runs on different days do the same work:

- **It calls the model directly**, not the chat loop, so a stop token can't end a run early and make it look fast.
- **The input is fixed random token IDs** from a seeded generator.
- **Greedy decoding, and warm-up calls first.** The first calls allocate memory and pick kernels, so they aren't timed.
- **Prompt and decode are reported separately**, at fixed lengths (256 and 1,024 prompt tokens later on). They are
  limited by different things (compute against memory), so a single "tok/s" would hide which one changed.

Kernel experiments use **real weights** from the model (layer 0's matrices, say) and real shapes. Random weights
would behave the same for speed, but real shapes matter: the size of a matrix decides whether it fits in a cache.

## D.3 Where the noise comes from

| Source | Effect | Seen in |
|---|---|---|
| **Heat** | the CPU lowers its boost clock as it heats: the same 7B prompt ran 27% slower on an immediate re-run; series start at ~8.9 tok/s and settle at ~7.5 | Chapters 9, 13, 15 |
| **Battery** | lower clocks; speculative decoding results that "didn't add up" were on battery | Chapter 9 |
| **Background programs** | a browser left open disturbed a whole table | Chapter 9 |
| **Clock policy (Intel HWP)** | code that looks memory-bound, or threads that sleep, get a lower clock: 920 MHz in the worst case | Chapter 14 |
| **Power source changing mid-run** | absolute numbers in one run mix two conditions | Chapter 14 |
| **Caches** | a matrix that fits in L3 looks faster than it will in the model | Chapters 6, 10 |

Before Chapter 9, differences under about 10% were simply treated as noise. The rest of this appendix is how to get
below that.

## D.4 The benchmark checks its own conditions

Since Chapter 9, the benchmark warns before measuring if the conditions are bad (`engine/sysinfo.py`):

```python
def benchmark_warnings() -> list[str]:
    warnings = []
    for bat in Path("/sys/class/power_supply").glob("BAT*"):
        if (bat / "status").read_text().strip() == "Discharging":
            warnings.append("running on battery: CPU clocks are lowered; plug in the charger")
    load1 = os.getloadavg()[0]
    if load1 > 1.5:
        warnings.append(f"system is busy (load average {load1:.1f}): close other heavy apps ...")
    temp = cpu_temperature()
    if temp is not None and temp > 80:
        warnings.append(f"CPU is hot ({temp:.0f} °C): it will lower its boost clock; let it cool down")
    return warnings
```

Each check exists because a real measurement was ruined by exactly that condition.

## D.5 Interleave: the most important rule

**Run the things being compared alternately, in one process, round by round**: A B B A A B …, or with three arms,
rotate which goes first each round. Then heat, background load and clock changes hit every arm alike, instead of
punishing whichever runs last.

The lesson was learned twice:

- **Chapter 9:** a ten-minute run of speculative settings, one after another, left the CPU at 87 °C. The later rows
  got a slower machine (n-gram edit 15.9 tok/s instead of 21.1 ten minutes earlier).
- **Chapter 13:** two prompt kernels measured in separate runs were useless: the CPU went from cool to 96 °C between
  them, and even attention, *identical code in both*, got 25% slower. A run-time switch and alternating passes fixed
  it.

How it's done in practice:

- **Load once, switch between arms.** Models are loaded once; a temporary run-time switch selects the kernel or
  setting. Loading separately per arm adds noise and time.
- **Several rounds**, typically 3–8 (15 when the effect being measured is small, Chapter 15).
- **For engine comparisons**, both engines live in one process (`experiments/vs_llama_cpp_speed.py`): Ember and
  llama.cpp through `llama-cpp-python`, alternating, with the first one rotating each round.

> An interleaved comparison makes the **ratio** trustworthy even when the absolute numbers aren't. Chapter 15's 7B
> run was hot, so every engine was slower than in cooler runs, but the 1.3× between them holds.

## D.6 Median, minimum or best?

Three statistics appear in the book, each for a reason:

| Statistic | Used for | Why |
|---|---|---|
| **Minimum of many runs** (20) | single-kernel timings | disturbances only ever make a run *slower*, never faster, so the fastest run is the least disturbed one (Chapter 8) |
| **Median** | whole-model benchmarks; interleaved engine comparisons | a whole run is long and touches everything; the median ignores a few disturbed rounds in either direction |
| **Best of N, interleaved** | comparing configurations (Chapter 9) | each cell's best run, when all cells were measured alternately |

The minimum is right when the thing measured is short and its true time is "what it takes with nothing in the way".
It's wrong for whole-model runs on a laptop, where heat is part of the real cost: a 7B prompt *will* run hot in real
use. For those, medians over interleaved rounds, with the conditions recorded, are the honest number.

## D.7 The cache trap

**When benchmarking a memory-bound kernel, make the data much bigger than the caches, or you measure the cache.**

- **Chapter 6:** a 4 MB int8 matrix looked **8×** faster than float32, more than the 4× that counting bytes allows,
  because it fit in the 12 MB L3 and repeated runs never touched RAM. The 545 MB `lm_head` gave the honest **3.2×**.
- **Chapter 10:** the same trap in a subtler form: a matrix bigger than the cache, but not big enough for repeated
  runs to start cold.
- **Chapter 15:** the x8 kernel measured on `attn_q` (7 MB, "stays in L3 when repeated") showed 1.5–1.7×, while the
  matrices that come from RAM showed the real 0.96× and later 1.03×. Both are reported, labelled.

In a real model all the layers evict each other from the cache, so **only whole-model benchmarks are fully
trustworthy** for memory-bound work. Kernel benchmarks are for finding causes, not for final claims.

## D.8 Clocks and tokens per GHz

From Chapter 14 on, comparisons that could be affected by the clock sample it: each core's
`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`, every 10 ms during the run. Then report:

$$
\text{tokens per GHz} = \frac{\text{tok/s}}{\text{median clock in GHz}}
$$

This separates **"my code does less per cycle"** from **"my code got a slower CPU"**. In Chapter 14 it showed that a
20% gap with llama.cpp was almost all clock (Ember within 2–4% per GHz), which pointed at the fix: spinning threads
that keep the clock up, not more arithmetic tuning.

A related rule: **when code you didn't change gets slower, suspect the machine.** In Chapter 14, the norm and attention
got slower when only the matmul kernel changed. That was the clue that led to the clock.

## D.9 Decide the bar before measuring

Every change that costs something (accuracy, memory, code) gets a **keep/drop rule written down before the
measurement**:

| Change | Bar | Result | Decision | Chapter |
|---|---|---|---|---|
| group-128 integer prompt kernel (+0.44% perplexity) | ≥ 1.3× prompt speed | 1.11–1.17× | dropped | 13 |
| any 7B prompt fix | ≥ 5% faster, tests pass | — | applied one at a time | 15 |
| interleaved x8 kernel (+code, repack) | ≥ 1.3× standalone | 2.28–2.43× | integrated | 15 |
| x8 layout for decode | ≥ 0.97× the lean kernel | 0.95–0.96×, then 1.03–1.04× | made compact, then kept | 15 |
| portable Docker build | within ~5% of native | 84.3 vs 85.4, 17.5 vs 17.2 tok/s | shipped | 16 |

With a number already in hand it's easy to argue that 1.17× is "worth it". Writing the bar first keeps that argument
from happening.

**Predict, too.** Most steps in the build log state a prediction before the result ("~58 ms per token", "~2× faster
matmuls"). A prediction that misses is information: int8 decode's predicted 85 ms that came out at 104 showed that
int8 decode was already memory-bound (Chapter 13).

## D.10 Comparing with llama.cpp fairly

- **Same file, same machine, same process.** llama.cpp runs through `llama-cpp-python`, built from source for this CPU,
  used only as a reference. Both engines load the same GGUF file.
- **Same threads** (10, the physical cores).
- **Interleaved, first engine rotating each round, medians** (D.5, D.6).
- **Quality alongside speed:** `experiments/compare_llama_cpp.py` checks next-token distributions on the same tokens
  (KL, same top token). A faster engine that predicts differently hasn't won anything.
- **Report losses.** Chapter 13's 20% decode deficit and Chapter 15's 1.5–1.7× prompt deficit were reported as they
  were, before they were fixed.

## D.11 Quality measures

Speed claims always travel with a quality check:

| Measure | What it says | Notes |
|---|---|---|
| **Perplexity** | how surprised the model is by real text (lower is better) | window 512; on the evaluation text (8,191 tokens early on, 14,366 later). **Compare only within one table**: different text, different numbers |
| **KL divergence** | how different two next-token distributions are (0 = identical) | the most sensitive check; position by position |
| **Top-1 agreement** | how often two models pick the same next token | intuitive, but noisy on short texts: one near-tie on 12 tokens swings it a lot (Chapter 6) |
| **Identical text / logits** | for features that must be lossless | prefix caching, batching, speculative decoding (Appendix B) |

And a calibration for "how close is close enough": the **nudge test** (Chapter 13). Perturb the reference's own input
by 1e-6 and see how far *it* moves. Two paths can't be expected to agree better than that.

## D.12 The checklist

Before a measurement:

1. Charger plugged in, CPU below ~80 °C, nothing heavy running (or the benchmark's warnings read and noted).
2. A written prediction and, if the change costs something, a keep/drop bar.
3. Data bigger than the caches for memory-bound kernels, or a note that it isn't.

During:

4. Everything being compared in one process, interleaved, several rounds.
5. Clock sampled if the comparison could be clock-sensitive.

After:

6. The right statistic: minimum for short kernels, medians for whole runs and engine comparisons.
7. Conditions recorded with the result: power source, temperature, anything that changed mid-run.
8. A quality check next to every speed claim.
9. The result written down next to the prediction, including when it missed, and the decision taken by the bar set in
   step 2.
