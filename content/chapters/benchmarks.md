---
title: Benchmarks and where time goes
summary: Building a repeatable benchmark before optimising anything, then three experiments - float32 against bfloat16, the number of threads, and a profile of one decode step - that overturned two guesses and set the order of everything that followed.
---

> **What you'll learn in this chapter**
>
> - Why the first optimisation step is a measuring tool, and what makes a benchmark repeatable
> - **Effective bandwidth**: one number that says how close generation is to the hardware's limit
> - Why halving the bytes doubled generation speed but made prompt processing 5–8× slower
> - Why 12 threads generated at half the speed of 2, on the same machine
> - Where one decode step's time actually goes, and why "Python is the problem" was wrong
> - The ranked list of optimisations that this chapter's numbers produced, and that Parts III and IV follow

> **Key concepts**
>
> - **Throughput / latency / TTFT:** tokens per second overall / how long one user waits / the wait before the first
>   word.
> - **Memory bandwidth:** how fast data moves from RAM to the CPU, measured here at about 21 GB/s.
> - **Memory-bound vs compute-bound:** waiting for data vs doing arithmetic. Decode is memory-bound; prefill is
>   compute-bound.
> - **Effective bandwidth:** model size × decode tokens per second, the rate at which generation actually reads
>   weights.
> - **P-cores and E-cores:** this CPU's 2 fast and 8 slow cores.
> - **Profiler:** a tool that records where time goes, operation by operation.
> - **Warm-up, noise:** discard the first runs; repeat the rest, because laptop timings vary.

## 5.1 Measure before optimising

At the end of Part I Ember generated 6.7 tokens per second on Qwen2.5-0.5B, and there were plenty of ideas for making
it faster: rewrite it in Rust, use smaller numbers, add threads, write custom kernels. Each of those is days of work.
Picking by intuition is how projects spend a week making the wrong thing faster.

So Stage 2 had one rule, written at the top of its build log entry: **first build a measuring tool, then run
controlled experiments, *then* optimise whatever the numbers say is slowest.** Two of this chapter's three experiments
contradicted what was believed beforehand.

## 5.2 A repeatable benchmark

`python -m engine bench` runs fixed workloads and reports the median of several runs. Three design choices make its
numbers comparable from one day to the next:

- **It calls the model directly**, not the chat loop, so a stop token can't end a run early and make it look fast.
- **The input is fixed random token IDs** from a seeded generator, so every run does identical work.
- **Greedy decoding and warm-up runs:** the first calls allocate memory and pick kernels, so they aren't timed.

```python
def run(model: Transformer, prompt_lens=(128, 512, 1024), gen_tokens=128,
        repeats=3, chunk=256, log=print) -> dict:
    gen = torch.Generator().manual_seed(0)
    results: dict = {"prefill": {}, "decode": {}}

    # Warm-up: the first calls allocate memory and pick kernels; don't time them.
    _decode(model, 4, 16)

    for n in prompt_lens:
        tokens = torch.randint(0, model.cfg.vocab_size, (n,), generator=gen)
        secs = statistics.median(_prefill(model, tokens, chunk) for _ in range(repeats))
        results["prefill"][n] = n / secs
    secs = statistics.median(_decode(model, gen_tokens, 32) for _ in range(repeats))
    results["decode"] = gen_tokens / secs

    gb = model.weight_bytes() / 1e9
    # Every decoded token reads every weight once: effective memory bandwidth.
    results["effective_gbps"] = gb * gen_tokens / secs
    return results
```

It measures prefill at 128, 512 and 1,024 prompt tokens and decode over 128 generated tokens, and reports one more
number, which turned out to be the most useful in the whole project.

### Effective bandwidth

Every decode step reads every weight once (Chapter 1). So weight bytes × decode tokens per second is the rate at
which generation *actually* reads memory:

$$
\text{effective bandwidth} = \text{weight bytes} \times \text{decode tokens/s}
$$

Compare it with what the RAM can deliver and you know at once whether decode has room to improve. At 90% of the
hardware's limit, no amount of clever code makes it much faster; only reading fewer bytes does. At 30%, something
other than memory is in the way.

## 5.3 First, measure the hardware

The effective bandwidth is only useful next to the real limit, so the first measurement was of the machine itself:
sum a 512 MB array, many times, with different thread counts. The answer was **about 21 GB/s**, reached with just
2 threads.

Until then the build log had *assumed* about 40 GB/s, and the "Python first" decision in Chapter 1 had used that
figure. Measuring halved it. That correction changed the conclusions of
every calculation before it: Qwen2.5-0.5B in float32 at 7.7 tok/s was reading 15 GB/s, not "a third of the limit" but
three quarters of it.

> Measure the machine, not the spec sheet. Every speed limit in this book is based on the measured ~20–21 GB/s.

## 5.4 Experiment A: float32 or bfloat16?

The models are stored in bfloat16 (2 bytes per number), and Ember converted them to float32 (4 bytes) on load,
because the laptop's CPU has no bfloat16 arithmetic. Keeping bfloat16 would halve the bytes read per token, which
should help memory-bound decode. But every value would have to be converted in software before use, which should hurt
compute-bound prefill. Which effect wins? (10 threads.)

| Model | dtype | Weights | Prefill (512 tokens) | Decode | Effective bandwidth |
|---|---|---|---|---|---|
| SmolLM2-135M | float32 | 0.54 GB | 645 tok/s | 19.8 tok/s | 10.7 GB/s |
| SmolLM2-135M | bfloat16 | 0.27 GB | 84 tok/s | 22.2 tok/s | 6.0 GB/s |
| Qwen2.5-0.5B | float32 | 1.98 GB | 268 tok/s | 7.7 tok/s | 15.2 GB/s |
| Qwen2.5-0.5B | bfloat16 | 0.99 GB | 47 tok/s | **15.1 tok/s** | 14.9 GB/s |

Both effects showed up, each in its own phase:

- **Decode: bfloat16 made Qwen 2× faster.** Half the bytes, half the time, at the same effective bandwidth (15.2 and
  14.9 GB/s). That is the cleanest possible proof that decode is memory-bound: the speed followed the bytes exactly.
- **Prefill: bfloat16 was 5–8× slower.** Prefill is compute-bound, and every multiply now paid for a software
  conversion first.
- **SmolLM2 barely gained from bfloat16** (19.8 → 22.2 tok/s), and its effective bandwidth was low in both cases.
  Something other than memory was limiting the tiny model. Experiment C found it.

The lesson set the direction for Part III: **"smaller numbers are faster" holds only for memory-bound work.** The
ideal is to *store* weights small and *compute* in float32, converting on the fly inside the matmul. That is exactly
what weight quantization does (Chapter 6).

## 5.5 Experiment B: how many threads?

The i5-1334U has 2 performance cores (P-cores, with hyper-threading: 4 threads) and 8 efficiency cores (E-cores),
12 hardware threads in all. PyTorch's default used 10 of them. More threads sounds like more speed. Measured on
Qwen2.5-0.5B, float32:

| Threads | Prefill (256 tokens) | Decode | Effective bandwidth |
|---|---|---|---|
| 2 | 219 tok/s | **9.7 tok/s** | 19.1 GB/s |
| 4 | 172 tok/s | 9.1 tok/s | 18.0 GB/s |
| 8 | 244 tok/s | 8.6 tok/s | 17.0 GB/s |
| 12 | 264 tok/s | **4.7 tok/s** | 9.3 GB/s |

- **Two threads already reach ~90% of the RAM's limit** (19.1 of 21 GB/s). Decode is waiting on memory, and two
  cores can already ask for data as fast as it arrives. More threads only add coordination.
- **Twelve threads halved decode speed.** PyTorch splits each matmul into equal shares, one per thread. The step is
  finished only when the slowest share is finished, and with 12 threads some shares run on E-cores (slower) or on the
  second hyper-thread of a busy P-core (sharing its arithmetic units). Every one of the hundreds of matmuls per token
  waits for its slowest thread.
- **Prefill gained a little from more threads**, as compute-bound work should, but not in a straight line.

**Change made:** the default thread count dropped from PyTorch's 10 to **4**.

Look again at the first two rows: 2 threads decoded faster than 4 (9.7 against 9.1 tok/s). At the time that was put
down to noise. Chapter 6 shows the same pattern again with int8 weights, much larger, and finds the cause: 4 threads
means using the P-cores' hyper-threads, and an equal share on a shared core finishes last. The default then became
one thread per P-core. Chapter 10 attacks the slowest-thread problem itself, by cutting each matmul into many small
chunks that fast cores simply take more of (work stealing). The build log's lesson from that episode: **when the same
"noise" shows up twice, look for a cause.**

A note recorded with these results: **laptop numbers are noisy.** Temperature, background programs and the power
source all move them. Differences under about 10% were treated as noise. That threshold, and the methods used later
to get below it (interleaving runs, medians, checking temperature and power before measuring), are in Appendix D.
The benchmark itself now warns when conditions are bad:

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

Those three checks were added later, in Stage 6 (Chapter 9), after measurements that each of them would have
caught.

## 5.6 Experiment C: where one decode step goes

The last experiment looked inside a single decode step with the PyTorch profiler, at 4 threads. It splits the time
into categories: the weight matmuls, attention itself, the small element-wise operations (norms, RoPE, SiLU),
copies and indexing, and **overhead**: time during which no arithmetic runs at all, spent in Python and in PyTorch
deciding what to run next.

| | SmolLM2-135M, fp32 | Qwen2.5-0.5B, fp32 | Qwen2.5-0.5B, bf16 |
|---|---|---|---|
| ms per token | 38.8 | 106.8 | 65.3 |
| Weight matmuls | **78%** | **94%** | **94%** |
| Norms / RoPE / SiLU | 5% | 2% | 4% |
| Copies / indexing | 3% | 1% | 3% |
| Attention itself | 1% | 0.3% | 0.5% |
| Python + dispatch overhead | 13% | 2% | ~0% (within noise) |

Two beliefs didn't survive this table.

**"Python overhead is the big cost for small models."** Chapter 1's decision to go "Python first, then Rust" was
partly justified by 2,682 PyTorch calls per token, each with a few microseconds of overhead. Measured, the overhead
is 13% of a step for the 135M model and about 2% for the 0.5B one. Real, but not where the time goes. Rewriting the
loop in Rust at this point would have bought 2–13%.

**"Attention is the expensive part of a transformer."** In decode, with short contexts, attention was 0.3–1% of the
time. It grows with the context length (each token's attention reads every earlier key), and it does become worth
optimising for long prompts (Chapter 11), but here it was noise.

What *is* the time: **the weight matmuls, 78–94%**, and they are slow because they read weights from RAM. The cost of
a decode step is, to a first approximation, the cost of moving the weights from memory to the CPU once.

## 5.7 What to optimise, in order

The build log closed Stage 2 with a ranked list. It is the plan for the rest of the book:

1. **Fewer bytes per weight: quantization.** Int8 is a quarter of float32's bytes, so up to ~3–4× faster decode, and
   models 4× bigger fit in RAM. Clearly the first job (Chapter 6).
2. **Keep the arithmetic in float32.** Store int8, convert inside the matmul (Experiment A showed what software
   bfloat16 does to prefill).
3. **Python overhead (≤13%) and attention (≤1%) can wait.** A Rust core pays off once the bytes problem is solved
   (Part IV), and by then it had a second reason: prompt processing, which is compute-bound, where custom kernels with
   the CPU's integer dot-product instructions beat anything PyTorch offered (Chapter 11).

It's worth pausing on how much this ordering mattered. Without measuring, the natural first project was a Rust
rewrite, aimed at the 2–13% overhead, while 78–94% of the time sat in memory traffic.

## Summary

- Build the measuring tool first: fixed inputs, the model called directly, warm-up, several runs, the median.
- **Effective bandwidth** (weight bytes × decode tok/s) shows how close decode is to the hardware limit. Measure that
  limit yourself: here ~21 GB/s, not the assumed 40.
- bfloat16 storage doubled Qwen's decode speed (memory-bound) and made prefill 5–8× slower (compute-bound, no
  hardware bf16). Store small, compute in float32.
- 2 threads reached 90% of the RAM's bandwidth; 12 threads halved decode speed because every matmul waits for its
  slowest thread. Default: 4 threads (later 2, one per P-core).
- One decode step is 78–94% weight matmuls; Python overhead 2–13%; attention under 1%.
- Order of work: quantize the weights, keep compute in float32, then Rust.

**Next:** Part III, Chapter 6: storing weights as int8, writing the kernels that use them, and proving the model
barely changes.
