---
title: Glossary
summary: Every term used in the book, in plain language, alphabetically, with the chapter where it first matters.
---

Every term the book uses, in plain language. The definitions come from the project's concepts file
(`docs/CONCEPTS.md`), which was written stage by stage, each term before the step that needed it. Each entry ends
with the chapter (or chapters) where it first matters.

## The big picture

What happens when you send *"What is 2+2?"* to the engine:

```
 "What is 2+2?"
      │  tokenizer + chat template
      ▼
 [151644, 872, 198, 3838, 374, 220, 17, 10, 17, 30, ...]     ← token IDs (the prompt)
      │
      │  PREFILL: run all prompt tokens through the model at once,
      │           filling the KV cache (the model's memory of the conversation)
      ▼
 logits (a score for every word in the vocabulary) ─► sampler picks "4"
      │
      │  DECODE: feed "4" back in, get the next token, and repeat
      │          one token per step until a stop token (or max_tokens)
      ▼
 "4" "." <stop>   ──► detokenized and streamed back as text: "4."
```

Everything in this project is about making some part of that picture **correct**,
**faster**, **smaller**, or able to serve **more people at once**.

## Terms, A to Z

### 4-bit quantization, packing, nibbles

Storing each weight in **4 bits** (16 possible values) = ½ byte. Two weights are **packed** into one byte:
the low **nibble** (bits 0–3) and the high nibble (bits 4–7). Unpacking is two cheap instructions
(`and 0x0F`, `shift right 4`). Memory for a 7B model: float32 28 GB → int8 7 GB → 4-bit ~4 GB.

*Chapters 12–16.*

### Ablation
Taking one part out of a system and measuring the rest, to see what the part costs. With a kernel the output is then nonsense; only the
time counts.

*Chapter 27.*

### Acceptance length

Average tokens per round of guessing and checking, the big model's own token included. 1 means no guess was ever right. Speed-up = acceptance length x time of a plain step / time of a round.

*Chapter 28.*

### Achieved bandwidth

For a kernel that mainly reads memory (like a matrix-vector product reading a weight matrix once): bytes it must read
÷ its time. Compared with the GPU's peak (L4: 300 GB/s), it says how close the kernel is to the best possible: 90% is
very good, 60% leaves room.

*Chapters 19, 20.*

### Activations, outliers

**Activations** are the intermediate values flowing through the model (as opposed to the fixed weights).
LLM activations contain a few huge **outliers**, which make them hard to quantize.

*Chapter 6.*

### Adaptive speculation

Choosing k **each round** instead of fixing it: estimate α from recent rounds, measure how long draft
guesses and verify passes take on this machine, and pick the k (possibly 0 = don't guess) with the most
expected tokens per second. A **probe** (an occasional 1-guess round) notices when the text becomes
predictable again. For n-gram the probe is free: after a plain step, check whether its guess *would* have
matched.

*Chapter 9.*

### Admission control and preemption

*Admission control* decides when a waiting request may start. Ember admits a request only if the KV pool can hold
every running request at its maximum length plus this one, so no step can run out of memory halfway. *Preemption*
(vLLM; not in Ember yet) admits more optimistically and, if the pool fills, pauses a request and frees its blocks to
recompute later.

*Chapter 17.*

### Agent (coding agent)

A program that gives a model a task and a list of tools, and loops: ask the model, run the tool it asks for, send the result back. It sends the whole conversation again at every step.

*Chapter 29.*

### Aliasing

Two names for the same memory, e.g. two numpy arrays made from one torch tensor (`tensor.numpy()` makes a new array
object each time). If code writes through both at once, here one KV cache passed as two users, the results are
corrupted. numpy's borrow check doesn't catch it, so Ember compares the arrays' memory ranges before writing.

*Chapter 17.*

### Amdahl's law / "the bottleneck moved"

Speeding up one part only speeds up the share of time that part was taking. After int8 made matmuls 3×
faster, other costs (overhead, small operations) became the new bottleneck.

*Chapter 6.*

### API, server, endpoint, OpenAI-compatible

The **server** is a program listening for HTTP requests (`python -m engine serve`). An **endpoint** is one
URL it answers, e.g. `/v1/chat/completions`. **OpenAI-compatible** means it uses the same request/response
format as OpenAI's API, so existing apps and libraries work with it just by changing the base URL.

*Chapters 2–4.*

### Async scheduling (overlapping the host and the GPU)

A serving loop that waits for each step's sampled tokens on the host before it prepares the next step leaves the GPU
idle while the host works (Ember at 8 users: ~2.4 ms per 13 ms step, Step 78). With async scheduling the sampled
tokens stay on the GPU and are copied straight into the next step's inputs, so the next step starts at once, while
the host turns the previous step's tokens into text and streams them. Stop checks then lag by one step. vLLM does
this by default.

*Chapter 22.*

### Attention heads, GQA (Grouped-Query Attention)

Attention is split into several independent **heads** (e.g. 14 in Qwen-0.5B), each free to focus on
different things (grammar, names, …). In **GQA**, several query heads *share* one key/value head
(Qwen-0.5B: 14 query heads, 2 KV heads). That makes the KV cache 7× smaller with little quality loss.
See Chapter 2.

*Chapters 2–4.*

### Attention sink
One more score per head in the softmax that belongs to no token. A head with nothing to say gives it the weight and adds almost
nothing, instead of having to look at some token.

*Chapter 27.*

### Attention, queries / keys / values (Q, K, V)

How a token gathers information from earlier tokens. Each token produces three vectors:
- **Query (Q):** "what am I looking for?"
- **Key (K):** "what do I contain?"
- **Value (V):** "what information do I pass on?"

Each token's query is compared with every earlier token's key (a dot product = a relevance score).
The scores become weights via softmax, and the output is the weighted mix of those tokens' values.
*Analogy:* searching a library. Your query is matched against book titles (keys), and you read the
contents (values) of the best matches.

*Chapters 2–4.*

### Autotuning

Trying several kernel settings (block sizes, number of warps, pipeline stages) on the real shapes and keeping the
fastest. Triton's `@triton.autotune` does it on the first call for each new shape and remembers the winner; the
timing flushes the L2 between runs. (Step 60.)

*Chapters 19, 20.*

### AVX-VNNI, W8A8

**AVX-VNNI** (`vpdpbusd`) multiplies 32 pairs of 8-bit integers and adds them into 32-bit sums in one
instruction: 4× the multiplies per instruction of float32 FMA, and no 16-bit overflow (which broke FBGEMM in
Chapter 6). Using it needs the *activations* in int8 too (**W8A8**): activations get scales chosen on the fly
("dynamic quantization"), one per group of 128 values of a row; one per whole row costs 7× more accuracy,
because a few "outlier" channels are much larger than the rest (Chapter 11).

*Chapters 10–11.*

### AWQ (activation-aware weight quantization) rescaling

Before quantizing, multiply channel c of a norm by s_c and divide column c of the next matrix by s_c: the
model computes exactly the same thing, but the columns that meet large activations get "easier" to quantize.
Qwen's official GGUF files are made this way, so their weights can't be compared one by one with the original
model's (Chapter 12); only the model's output can.

*Chapters 12–16.*

### Batch, batch size

A **batch** is the group of requests the engine processes **together in one forward pass**. The
**batch size** is how many. `--max-batch 8` allows up to 8; extra requests wait their turn.
*Analogy:* a bus. Each passenger is a request, and one trip (step) produces one token for everyone on
board. Driving the route (reading the weights from RAM) costs about the same with 1 or 4 passengers.

*Chapter 8.*

### Batch invariance

Getting bit-identical output for a request whatever else is in the batch. Easy when every row is computed the
same way in the same order; lost as soon as different batch shapes take different code paths (here: Rust
layers alone, PyTorch in mixed batches, with W8A8 rounding magnifying the difference). Most serving engines
aren't batch invariant (Chapter 11).

*Chapters 10–11.*

### Batched decode (many users at once)

When several users are generating at the same time, stacking all their rows into one matrix lets one read of the
weights serve all of them, so total tokens per second can grow almost with the number of users (decode is
memory-bound). Only the matmuls, norms and SiLU are shared; RoPE, the KV cache writes and attention stay per user.

*Chapters 8, 17.*

### Batched sampling on the GPU

Picking every user's next token in a few operations over all logits rows at once, where the logits already are
(penalties, temperature, top-k/top-p/min-p, then argmax or a draw), and copying only the chosen token ids to the CPU.
Done one user at a time on the CPU, each 151,936-value row had to be copied first: most of a step with 128 users.

*Chapter 21.*

### Benchmark conditions: thermal throttling, interleaving, best of N

A laptop CPU slows itself down when it is **on battery** (power saving) or **hot** (thermal throttling, here
above ~85 °C after a few minutes of full load), and other programs steal cores. So: plug in, close busy
apps, and **interleave** what you compare (run A, B, C, A, B, C, …, not A A A, B B B) so slowdowns hit
every option equally. Repeat and keep each option's **best** run (the least-disturbed one). Even then,
differences under ~10% are noise on this machine.

*Chapter 9.*

### Benchmark, warm-up, noise

A **benchmark** is a repeatable speed test (`python -m engine bench`). **Warm-up** runs are discarded
because first runs include one-time costs. Laptop timings are **noisy** (background apps, CPU frequency
changes), so we repeat runs and take the median or the minimum.

*Chapter 5.*

### bf16 and fp16

16-bit floating-point formats. fp16 has more digits (10-bit mantissa) but a small range (max ~65,504); bf16 keeps
float32's range (8-bit exponent) with fewer digits (7-bit mantissa). Models are trained in bf16, so it is the safe
choice. GPUs multiply 16-bit floats on special units (*tensor cores*) many times faster than float32, and the
weights take half the memory, so decode reads half the bytes.

*Chapter 18.*

### Binary parsing, little-endian

Reading a file as raw bytes: "the next 4 bytes are an unsigned 32-bit integer", "then 8 bytes of length,
then that many bytes of UTF-8 text". **Little-endian** = the lowest byte comes first (how x86 and ARM store
numbers), so the bytes `03 00 00 00` mean 3.

*Chapters 12–16.*

### Bit-identical

Two results equal in every bit, not merely close. With floats this happens only when the same operations run in the
same order. Ember's decode batches are bit-identical to running each user alone; a batch with a prompt chunk is not,
because more rows switch some matrices to a kernel that adds in a different order (KL ~1e-4).

*Chapter 17.*

### Block fingerprint (hash) and automatic prefix caching

A *fingerprint* is a short code computed from data (here 128-bit blake2b) such that different data practically never
give the same code. Each full KV block is fingerprinted from its 16 tokens *and* the previous block's fingerprint, so
one code stands for every token from the start of the prompt to the end of that block. A new prompt looks its blocks
up by fingerprint and shares every hit as it is. vLLM calls this *automatic prefix caching*; SGLang gets the same
effect with a *radix tree* of tokens.

*Chapter 17.*

### Block quantization

Instead of one scale per row (our int8, Chapter 6), one scale per small **block** of weights (32 in llama.cpp).
A big weight only spoils the precision of its own 32 neighbours. Essential at 4 bits, where there are only
16 levels to share.

*Chapters 12–16.*

### Bonus token

When the target checks k guesses, its forward pass also produces the distribution for the token *after*
the last guess. So a round where every guess is accepted yields **k + 1** tokens, and even a round where
the first guess is wrong still yields 1 (the target's own correction). Speculation never produces *fewer*
tokens per round than plain decoding; it can only cost more *time* per round.

*Chapter 9.*

### BPE (Byte-Pair Encoding)

The algorithm most tokenizers use: start from single bytes and repeatedly merge the most common
neighbouring pairs into new tokens. Common words become one token; rare words are split into pieces.

*Chapters 2–4.*

### Broadcast

Copying one value (here 4 bytes of input) into every lane of a vector register (`_mm256_set1_epi32`), so it can meet a
different weight row in each lane.

*Chapter 15.*

### Cache blocking

Splitting a computation into pieces whose working set fits a cache level, finishing each piece before moving on. Chapter 15
suspected the prompt kernel needed it at 7B; measuring showed it didn't (no slowdown from 128 to 1024 input rows).

*Chapter 15.*

### Cache hierarchy (L1 / L2 / L3) and working set

Between the cores and RAM sit small, fast memories: L1 (tens of KB per core, ~1 ns), L2 (here 1.25 MB per P-core, and
2 MB *shared* by each group of 4 E-cores), L3 (12 MB for the whole chip), then RAM (~100 ns away, ~20 GB/s). The data
a loop keeps reusing is its *working set*; if it fits in a cache level, reuse is fast. If not, every reuse goes to a
slower level ("thrashing").

*Chapter 15.*

### Cache hit, cached tokens

A **hit** is when a stored entry matches the start of the new prompt. **Cached tokens** is how many
prompt tokens were reused instead of computed (reported in the API's `usage.prompt_tokens_details`).

*Chapter 7.*

### Calibration data; activation-aware rounding

Some quantizers look at real inputs: a few thousand tokens of *calibration text* are run through the model and the
inputs of every matrix are measured. A weight that multiplies large inputs must be rounded more carefully: weighting
each column's rounding error by the mean square of its input (Step 62, "weighted search") cut Qwen2.5-1.5B's 4-bit
loss from +11.8% to +4.7% perplexity. The calibration text must never be the evaluation text.

*Chapter 20.*

### Causal (masking)

A token may only attend to itself and **earlier** tokens, never later ones (it can't peek at the
future). This is enforced with a **causal mask**. An important consequence for Chapter 7: a token's K and V
depend *only on the tokens before it*.

*Chapters 2–4.*

### cgroup CPU quota (containers)

Linux containers limit CPU with *cgroups*. A quota (`cpu.max`, e.g. "400000 100000" = 4 CPUs) caps how much CPU
time the container gets, while the machine still shows all its cores. A program that starts one thread per visible
core then oversubscribes. Ember reads the quota and the CPU affinity; some platforms reserve CPUs without a quota.

*Chapter 21.*

### Chat template

Every chat model was trained on conversations formatted in one specific way, e.g.
`<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n`. The **chat template** (a small Jinja
program shipped with the model) turns a list of `{role, content}` messages into that exact string.
The wrong format makes models noticeably worse.

*Chapters 2–4.*

### Choosing a kernel by timing it

When two ways to compute the same thing win at different sizes on different GPUs, a fixed threshold fits only the
GPU it was measured on. Instead, time both on the real input the first time a shape appears, keep the faster, and save
the choice (like autotuning). Time them as they will run: inside a CUDA graph, without Python's launch overhead.

*Chapter 21.*

### Chunked prefill

A long new prompt is processed a **chunk** at a time (e.g. 256 tokens per step), mixed in with other
users' decode tokens, so it doesn't freeze everyone else's streaming.

*Chapter 8.*

### Compiling GPU kernels without a GPU
A compiler needs to know the GPU's type, not have one. Ember's Triton kernels can be compiled for an L4 on any machine, so mistakes
and too much shared memory show up for free.

*Chapter 27.*

### Consistent rounding (letting errors cancel)

When an approximate result is computed as several terms (e.g. Σ(q−32)·x = Σq·x − 32·Σx), compute all of them
from the *same* rounded input, so their rounding errors cancel. Mixing a rounded term with an exact one sounds
more accurate but leaves an error proportional to the wrong thing (Chapter 13: +1.3% perplexity vs +0.1%).

*Chapters 12–16.*

### Context window (context length)

The maximum number of tokens (prompt + reply) the model can handle in **one request**. Ours defaults
to 4096 (`--max-seq`). Every request has **its own** context window. See Chapter 8.

*Chapters 2–4.*

### Control (in an experiment)

A **control** is the same measurement on something you did not change, to tell your own effect from the setup's.
Step 80a: Ember's second 128-user run was ~15% slower than its first. Running vLLM the same way showed vLLM slowed
down just as much, so the cause had to be shared: the test client, not the engine. Without the control it would have
looked like an Ember bug.

*Chapter 22.*

### Counting sort
Sorting without comparing: count how often each value occurs, and the counts say where each value's places begin. Very fast when there are
few possible values, such as 32 experts.

*Chapter 27.*

### CPU cache (L1 / L2 / L3)

Small, very fast memory inside the CPU that keeps recently used data. L1 is tiny and fastest; L3 is
12 MB here. Data that fits in cache doesn't need RAM, which can make small benchmarks look misleadingly
fast (Chapter 6's "cache trap").

*Chapter 6.*

### CPU frequency scaling (HWP) and why "faster code" can run slower

The CPU picks its own clock speed many times a second (Intel HWP), guided by the OS's energy preference
(`balance_power` on battery, `balance_performance` on AC). It lowers the clock when cores are idle, and also when the
code mostly waits for memory (a higher clock wouldn't help it). Chapter 14: a leaner decode kernel looked *more*
memory-bound, so the CPU dropped to ~920 MHz and the whole step (attention, norms, Python) got slower, although the
kernel alone was faster. Measure the clock (`/sys/devices/system/cpu/cpu*/cpufreq/scaling_cur_freq`) alongside the
speed; "tokens per second per GHz" separates code efficiency from clock effects.

*Chapters 12–16.*

### CUDA graphs

A GPU feature that records a sequence of kernel launches once and replays it with one call. A decode step launches
hundreds of small kernels; launching each separately costs a few microseconds of CPU time, which adds up to a large
share of a fast decode step.

*Chapters 18, 19, 21.*

### CUDA streams and events

A **stream** is a queue of GPU work that runs in order, while the CPU (host) goes on. An **event** is a marker put
in the queue; the host can ask whether the GPU has reached it, or wait for it. A copy to *pinned* (page-locked) host
memory can be queued too (`non_blocking=True`). Async scheduling (Step 80b) queues step k+1 behind step k and
waits only on the event after step k's token copy.

A trap: `torch.tensor(values, device="cuda")` copies with a synchronisation that waits for everything already
queued. A few such small tensors in the sampler would quietly turn async scheduling back into sync. They go through
pinned memory with `non_blocking=True` instead (`batch_sampler._dev`).

*Chapter 22.*

### CUDA, kernel, launch

CUDA is NVIDIA's platform for running code on its GPUs. A *kernel* is one function that runs on the GPU, executed by
thousands of threads at once, each on a different piece of the data (one output element, one row, ...). The CPU
*launches* a kernel: it sends the GPU a command saying which function to run on how many threads. A launch costs
roughly 5–10 µs of CPU time and does not wait for the kernel to finish. A decode step of a 28-layer model run op by op
in PyTorch is ~300–400 launches.

*Chapter 18.*

### Deep sleep
A sleeping model whose weights and conversations are in a file, not in RAM. Its process, compiled kernels and addresses stay. Used when
RAM runs short; waking is then as fast as the disk, or almost as fast as from RAM if Linux still has the file in its page cache.

*Chapter 25.*

### Dequantization

Converting int8 back to floats (`q × scale`) to do the math. *Where* and *how* you do it decides
whether int8 is actually fast (Chapter 6: the naive way was 10× slower).

*Chapter 6.*

### Dequantize on the fly

The 4-bit weights stay packed in memory; the kernel unpacks each block into registers right before using it.
Decode speed is set by bytes read from RAM, so reading 4.5 bits instead of 8.5 per weight is the speed-up;
the extra unpacking arithmetic is nearly free because the CPU was waiting for memory anyway.

*Chapters 12–16.*

### Detokenization, streaming

**Detokenization** turns token IDs back into text. **Streaming** sends text to the user piece by piece as
it's generated instead of waiting for the whole answer. Subtlety: one emoji can span several tokens, so we
hold text back until a character is complete.

*Chapters 2–4.*

### Discontinuous rounding (why W8A8 can't be compared bit for bit)

Rounding to int8 is a staircase: a value right at a step boundary jumps a whole step for a change in its last
bit. So two correct W8A8 implementations that add numbers in a different order give slightly different outputs,
and the right test is accuracy (perplexity, KL vs an exact version), not equality (Chapter 11).

*Chapters 10–11.*

### Docker image

A packaged copy of a program with everything it needs (Python, libraries, compiled kernels). `docker run` starts it the
same way on any machine, which is how vLLM and most servers are deployed. Ember will ship `ember:cpu` and `ember:cuda`.

*Chapter 31.*

### Draft cost and fixed per-step costs

What makes speculation pay is how **cheap** a guess is compared with a target step. A model with ⅓ of the
parameters is *not* ⅓ of the time per step: every forward pass also pays for the vocabulary projection
(lm_head), Python and thread wake-ups. Our 0.5B draft costs ~0.45 of the 1.5B target per guess, which
caps the gain at ~1.3×. Published 2–3× speed-ups use drafts 10–50× smaller than the target.

*Chapter 9.*

### Draft model, target model

The **target** is the model whose quality you want (Qwen-1.5B). The **draft** is a much smaller, faster
model (Qwen-0.5B). They must use the **same tokenizer**, so their token IDs mean the same thing.

*Chapter 9.*

### EAGLE-3 head

A drafter that is not a model of its own but a small layer on top of the big one. The big model has just computed hidden states for the last token, which hold much of what it "is about to say". The head
reads them (from three depths) and guesses the next tokens. So it can be far smaller than a draft model and still guess well, but it is trained for exactly one big model.

*Chapter 28.*

### Effective bandwidth

Model size × tokens per second during decode: how close we are to the RAM's limit. 19 GB/s out of 21
means "nearly as fast as this hardware allows".

*Chapter 5.*

### Embedding

The first step inside the model: each token ID is swapped for a list of numbers (a **vector**), e.g.
896 numbers for Qwen-0.5B, by looking up a row of the **embedding table**. From here on, the model works
on vectors, not IDs.

*Chapters 2–4.*

### Ember

The engine's name from 2026-12-13: models that aren't in use sleep, keeping weights and conversations warm in
RAM, and wake fast, like embers relighting.

*Chapter 31.*

### Expected tokens per round

If each guess is accepted with probability α (given the ones before it were), one round with k guesses
yields on average 1 + α + α² + … + α^k = (1 − α^(k+1)) / (1 − α) tokens. At α = 0.9, k = 4 that is 4.1;
at α = 0.5 it is only 1.9, however large k is.

*Chapter 9.*

### F16C

x86 instructions that convert 8 half-precision floats to 8 single-precision floats at once (`vcvtph2ps`). They let the
repacked layout keep the file's 16-bit scales instead of storing them as 32-bit (smaller = faster decode).

*Chapter 15.*

### FFI, bindings, PyO3, maturin

**FFI** ("foreign function interface") is how one language calls another. **PyO3** is the Rust library
for writing Python modules in Rust; **maturin** builds such a crate into a module Python can `import`.
This lets us swap one piece at a time from Python to Rust and compare the two directly.

*Chapters 10–11.*

### FlashAttention-2's tricks for the prompt kernel

- **Packed query slots:** a program multiplies M query vectors by each key tile. If the query heads per KV head (6
  in Qwen2.5-1.5B) are padded to a power of two (8), a quarter of every product is padding; packing (row, head) pairs
  densely fills 126 of 128 slots.
- **Unmasked tiles below the diagonal:** in causal attention, key tiles before a tile's first query position are seen
  whole by every query of the tile: no causal or bounds mask is needed. Only the tiles on the diagonal are masked.
- **exp2:** `exp(x) = exp2(x · log2 e)`. Folding log2 e into the score scale lets the softmax use the GPU's native
  base-2 exponential; the base cancels in the final division by the running sum.

Together: Ember's prompt kernel went from ~31 to ~49 TFLOPS on the L4.

*Chapter 24.*

### Flattened batching

The new tokens of all requests are stacked into one matrix so every matmul runs **once** for everyone.
Only attention is done per request.

*Chapter 8.*

### Folding the scale into 4-bit weights, warp tiling, double buffering

- **Folding:** a 4-bit weight is `scale · q + min`. Either multiply the raw `q` and fix up each group's partial sum
  afterwards (an extra float32 pass and a second set of accumulators), or rebuild the real bf16 weight in registers
  first and let the tensor cores accumulate straight into the result (Marlin's way). Chapter 24: the second is faster
  at 32-1,024 rows.
- **Warp tiling:** a block's output tile can be split among its warps by columns only, or by rows and columns; the
  second gives each warp a squarer piece, so what it loads is reused by more multiplies.
- **Double buffering in registers:** load the next step's inputs before computing on this step's, so the load's
  latency hides behind the arithmetic. With `asm volatile` instructions the compiler won't reorder them for you.

*Chapter 24.*

### Forward pass

One run of the model on some input tokens, producing logits. Prefill is one (or a few, chunked) forward
passes; decode is one forward pass per generated token.

*Chapters 2–4.*

### Fragmentation

Free memory cut into pieces too small to use: e.g. 3 GB free in total, but no single 1 GB gap for a new request's
tensor. With equal-size blocks any free block fits any request, so there is none.

*Chapter 17.*

### Fusion

Combining several operations into one, e.g. the Q, K and V matrices stacked into one matmul. Fewer,
bigger operations mean less overhead.
See Chapter 6.

*Chapter 6.*

### GGUF

The single-file model format used by llama.cpp and Ollama. One file holds the configuration, the tokenizer
and the weights (usually already quantized). Layout: a small **header** (magic bytes `GGUF`, version, counts),
then **metadata** as key → value pairs (`qwen2.block_count = 28`, `tokenizer.ggml.tokens = [...]`), then one
**tensor info** per weight (name, shape, format, where its bytes start), then the raw tensor data, each
tensor starting at a multiple of the **alignment** (32 bytes by default).

*Chapters 12–16.*

### GIL (Global Interpreter Lock)

CPython lets only one thread run Python code at any moment. A waiting thread gets its turn when the running one
blocks (on the GPU, the network) or after a switch interval (5 ms by default). In a server with one thread for engine
steps and one for HTTP, HTTP work done *during* a step makes the step longer; handing work over once per step avoids
it.

*Chapter 21.*

### GPTQ (error feedback)

Quantizes a matrix one column at a time and moves each column's rounding error onto the columns not yet quantized,
in the way that cancels it best for the calibration inputs (it uses their x^T x and its inverse). Very good on inputs
like the calibration text; with too little or unrepresentative text it *overfits* (Step 62: worse than plain rounding
on held-out text).

*Chapter 20.*

### GPU memory bandwidth

How fast the GPU reads its own memory. The L4 has 24 GB of GDDR6 at ~300 GB/s, about 15× this laptop's RAM (~20
GB/s); an A100 has HBM at ~1.5–2 TB/s. Decode reads every weight once per step, so the same rule as on the CPU gives
the best possible speed: a 1.5B model in bf16 (3.1 GB) on an L4 can do at most ~300 / 3.1 ≈ 97 tokens/s for one user.

*Chapter 18.*

### Group sums in a 4-bit matmul

With weights stored per group of 32 as `scale · q + min`, a dot product is `scale · Σ q·x + min · Σ x` per group. The
second part needs `Σ x` for every 32-value group of the input row (`xsum`), computed once per matmul call and shared
by all output columns. Tiny, but 113 calls per decode step: a generic reduce kernel at 4-16 µs each cost ~1 ms per
step, a dedicated one at 1-2 µs ~0.2 ms.

*Chapter 24.*

### Grouped-query attention, data reuse in attention

With grouped-query attention, several query heads share one key/value head. Computing all of them together
reads each key and value once instead of once per query head (Chapter 11): the same "reuse data while it's in
cache" idea as tiling.

*Chapters 10–11.*

### Group-wise quantization

One scale per *group* of e.g. 32 weights instead of per row. More accurate, because one large weight
only affects its own group. Used by llama.cpp's Q8_0 and Q4 formats (Chapters 12–16).

Each row of a weight matrix is cut into groups of G consecutive weights (Step 61: G = 32). Each group gets its own
scale s and minimum m, so a group of small weights is not rounded as coarsely as a group of large ones. A weight is
stored as an integer q from 0 to 15 (4 bits) with w ≈ q·s + m; s = (max − min) / 15. Smaller groups: better quality,
more bytes for the scales (G = 32 with fp16 s and m: 4 + 32/32 = 5 bits per weight). In a dot product with x, a group
contributes s·Σ(q·x) + m·Σx, so the kernel never needs to rebuild the weights.

*Chapters 6, 20.*

### Grouping by expert, ragged matmul
In a batch each token wants other experts. Sorting the tokens by expert means that each expert's weights are read once for all its tokens. The
groups have different sizes ("ragged"), so the work is cut into tiles: expert, first row, number of rows. How many tiles there can be at most
depends only on the number of tokens, so the step can be a CUDA graph.

*Chapter 27.*

### Harmony, channels
gpt-oss's chat format. A reply consists of messages in channels: `analysis` is the model thinking, `final` the answer. The server sends the
answer as `content` and the thinking as `reasoning_content`; the thinking is left out of the next turn's prompt.

*Chapter 27.*

### Hidden size (residual stream)

The length of the vector each token is represented by inside the model (576 for SmolLM, 896 for
Qwen-0.5B, 1536 for Qwen-1.5B). Each layer reads this vector and *adds* its result back to it. That running
sum is called the **residual stream**.

*Chapters 2–4.*

### Host and device; synchronize

The *host* is the CPU with its RAM; the *device* is the GPU with its memory. Data must be copied from host to device
before the GPU can use it (over PCIe). Kernel launches are *asynchronous*: the host queues them and continues. So
to time GPU work, call `torch.cuda.synchronize()` (wait until the queue is empty) before reading the clock;
otherwise you measure only how fast the CPU queued the work.

*Chapter 18.*

### Hot swap / model pool

One server holds several models; the GPU keeps the ones in use, and the rest wait in RAM, each moved in when a
request for it arrives and the least recently used moved out when memory is short.

*Chapter 25.*

### HTTP keep-alive and connection pools

Opening a TCP connection costs a round trip, so HTTP clients keep connections open ("keep-alive") and reuse them from
a pool. A server closes idle ones after a few seconds (uvicorn: 5 s). Two things to know when benchmarking:
- a request on a connection the server is closing at that moment fails (`ReadError`, Step 79b);
- how a client hands out pooled connections can itself serialise requests. Step 80a: an httpx client reusing 128
  connections sent 128 requests over 2.3 s instead of 0.35 s.

A load test must not measure its own client. One way to make sure is a new client per run.

*Chapter 22.*

### Hybrid CPU, static vs dynamic scheduling

This laptop's CPU has 2 fast **P-cores** (performance, 4.6 GHz, each running 2 threads) and 8 slower
**E-cores** (efficiency, 3.4 GHz, simpler). **Static scheduling** (what OpenMP/PyTorch do by default) gives
every thread an equal share of the work up front, so everyone waits for the slowest core. That's why we
used only 2 threads so far. **Dynamic scheduling** (work stealing) lets fast cores simply do more pieces,
so slow cores can only help, not hold everyone back.

*Chapters 10–11.*

### Hybrid model

A model with both kinds of layers. In Qwen3.5, every fourth layer has ordinary attention, which finds exact places in the text; the others are cheap and carry the general sense.

*Chapter 30.*

### Inference engine

The program that loads a model's weights and runs it efficiently to generate text. Ours is this
repository. Others: llama.cpp, Ollama, vLLM.

*Chapters 2–4.*

### In place vs copy

If a new prompt continues most of a cached entry, the engine takes that cache over (**in place**). If it
shares only a short start (e.g. the same system prompt in a different conversation), it **copies** the
shared part, so the other conversation's cache stays usable.

*Chapter 7.*

### Instruction mix

What a kernel's inner loop spends its instructions on. Chapter 13's tile did 1 integer multiply-add instruction and 3 float
instructions per 32 weights × 1 input, so only a quarter of the work was the multiply itself. Counting instructions
per useful operation predicts speed well when a loop is compute-bound.

*Chapter 15.*

### Int-to-float by bit tricks

Turning a 4-bit integer q into a float normally takes a conversion instruction (`I2F`), which the GPU runs at a
fraction of the rate of a multiply-add. The trick (used by vLLM's Marlin): write q into the low bits of a float whose
exponent makes the last bit worth exactly 1. For float32, the bits `0x4B000000 | q` are the number 2²³ + q exactly;
subtract 2²³ and you have q, with an OR and a subtraction. For bf16, `0x4300 | q` is 128 + q; for fp16, `0x6400 | q`
is 1024 + q. Step 76 measured it: correct, but not where our 4-bit kernel's time went.

*Chapter 22.*

### int8, scale, symmetric per-channel quantization

**int8** is a whole number from −127 to 127. To store a row of weights as int8:
`scale = max(|row|) / 127`, then `q = round(weight / scale)`. To use it: `weight ≈ q × scale`.
**Per-channel** means one scale per row. **Symmetric** means zero maps to zero.

*Chapter 6.*

### Interleaved A/B benchmarking

On a laptop the clock speed follows the temperature, so two runs minutes apart can differ by 30% with identical
code. Fair comparison: one process switches between the two versions on alternate passes (A B B A ...) and
compares medians. Chapter 13: separate runs gave contradictory answers; the interleaved run gave a clear one.

*Chapters 12–16.*

### Intrinsics, target features

**Intrinsics** are functions that map directly to single CPU instructions (like `_mm256_fmadd_ps` in our
C++ kernel). Rust has the same ones in `std::arch`. `#[target_feature(enable = "avx2,fma")]` tells the
compiler a function may use those instructions; we check at runtime that the CPU really has them.

*Chapters 10–11.*

### Keep-alive and wake on arrival
*Keep-alive* (`--sleep-after`, 300 s) is how long a model may be idle before it leaves the GPU. *Wake on arrival* starts bringing it back when
the request comes in, while its text is still being turned into tokens.

*Chapter 25.*

### Kernel

A small, highly optimised function that does one core operation (here, the int8 matmul), usually in
C/C++/assembly.

*Chapter 6.*

### Kernel fusion on the GPU

Doing several small operations in one kernel instead of one kernel each. `rms_norm` written as PyTorch ops is ~7
kernels, each reading and writing the whole vector and each costing a few microseconds even inside a CUDA graph; one
fused kernel reads the vector once and writes it once.

*Chapter 19.*

### Kernel fusion, handoffs between thread pools

Running several steps (norm, matmul, attention, ...) inside one kernel or one thread pool instead of one
library call each. Saves memory traffic, and avoids cores going idle between calls: idle cores drop their
clock speed and take time to ramp up again (Chapter 11: 112 handoffs per forward cost ~0.6–1 s on battery).

*Chapters 10–11.*

### KV cache

When generating token 500, attention needs the keys and values of tokens 1–499. Recomputing them each time
would be enormously wasteful, so we **store** each token's K and V the first time they're computed, in
the **KV cache**, and reuse them for every later token. This is *the* most important inference
optimisation. Cost: memory (about 57 KB per token for Qwen-1.5B in float32).

*Chapters 2–4.*

### KV memory per request

Because each request has its own KV cache, RAM use grows with the number of users × the length of
their contexts (Qwen-1.5B: ~57 KB/token, so 4 users × 4096 tokens ≈ 940 MB). This also limits batch size.

*Chapter 8.*

### KV tiers: spill and restore
Cached conversations can live in two places: GPU memory (fast, small) and pinned RAM (larger, 12 GB/s away on our L4).
**Spill** copies a block to RAM when the GPU must let it go; **restore** copies it back when a prompt needs it. It pays
because copying is far cheaper than reading again: an 8,000-token chat is 219 MB, 23 ms to copy, ~570 ms to recompute.

*Chapter 25.*

### L2 cache (GPU)

A memory on the GPU chip shared by all SMs (L4: 48 MB), much faster than the main GPU memory. Data read recently may
still be there. A weight matrix smaller than 48 MB, timed alone in a loop, is read from L2 after the first time and
looks faster than memory allows (Step 58: "435 GB/s" on a 300 GB/s GPU). In a real decode step the 3 GB of weights
pass through once, so they come from memory. Fair timing cycles through copies that together exceed the L2.

*Chapters 19, 20.*

### Launch-bound

A GPU program is launch-bound when the GPU finishes each small kernel faster than the CPU can launch the next one,
so it sits idle between kernels. Decode with one user is often launch-bound in plain PyTorch: hundreds of tiny
kernels per token. The fixes are fewer, bigger kernels (*fusion*) and *CUDA graphs* (record the launches once,
replay them with one call).

*Chapter 18.*

### Least privilege
A program gets exactly the rights it needs. The agent of Chapter 26 could start a GPU through a small helper with a spending limit, but never saw
the cloud account's sign-in.

*Chapter 26.*

### Least recently used, turns and fair shares (several models)
Three rules for one GPU and many models. **Least recently used:** when room is needed, the idle model nobody asked for longest leaves
first. **Turns:** if the others are busy, each holds the GPU for a while (2 s), its unfinished replies paused in between. **Fair share:** of
the models that do fit together, the one that has used the least GPU time takes the next step.

*Chapter 25.*

### Logits, softmax, probabilities

The model's final output for a position is one score per vocabulary token: the **logits**. **Softmax**
turns those scores into probabilities that sum to 1.

*Chapters 2–4.*

### Lossless (rejection sampling)

With greedy decoding, accepting a guess only when the target would have picked the same token gives
**exactly** the target model's output, just faster. With random sampling, a technique called **rejection
sampling** keeps the output distribution mathematically identical to the target's. Either way, quality is
unchanged.

*Chapter 9.*

### LRU eviction, memory budget

The cache has a size limit (`--prefix-cache-mb`). When full, it removes (**evicts**) the **L**east
**R**ecently **U**sed entry first. Since Chapter 17 the entries are KV blocks: cached blocks no request is using wait
in an oldest-first list, and the pool takes the oldest back when it needs a block.

*Chapters 7, 17.*

### madvise(MADV_DONTNEED)

Telling the OS "I won't need these memory-mapped pages again". After repacking a tensor, its original file pages
leave the process's memory immediately, so RAM holds one copy. They would simply be re-read from the file if touched.

*Chapter 15.*

### Marlin (vLLM's 4-bit kernels)

vLLM runs 4-bit checkpoints (AWQ, GPTQ) through Marlin, a hand-tuned CUDA kernel that keeps 4-bit weights packed in a
layout made for the tensor cores and converts them with bit operations, several values per instruction. It keeps
4-bit fast with many users at once, and it is the yardstick for Ember's own 4-bit kernels.

*Chapter 21.*

### Matrix multiplication (matmul), "linear layer"

The core operation: multiply a vector (or a stack of vectors) by a weight matrix. Almost all of the
model's time is spent here (78–94%, Chapter 5). A **linear layer** is one weight matrix (plus an optional bias).

*Chapters 2–4.*

### Matrix-vector product (GEMV)

A matmul where one side has a single row: one user's decode step multiplies one activation vector by each weight
matrix. Every weight is read once and used for only one multiply-add, so the speed is set by memory bandwidth, not by
arithmetic. Libraries tuned for big matmuls (GEMM) do not always reach full bandwidth on this shape.

*Chapters 19, 20.*

### Memory bandwidth

How fast data can move from RAM to the CPU, in GB/s. Measured on this laptop: about **21 GB/s**.

*Chapter 5.*

### Memory pressure and a RAM reserve
When little RAM is left, Linux swaps or ends the largest process. Ember keeps a reserve (a tenth of the RAM): below it, sleeping models go
into deep sleep, one at a time.

*Chapter 25.*

### Memory-bound vs compute-bound

A task is **memory-bound** when it spends most of its time *waiting for data* to arrive from RAM, and
**compute-bound** when it spends most of its time *doing math*. Decode is memory-bound: every token reads
*all* the weights but does little math with each. So decode speed ≈ bandwidth ÷ model size. Prefill is
compute-bound: each weight is used for many tokens.
*Analogy:* a chef who can chop fast but whose ingredients arrive slowly is "delivery-bound".
See Chapter 5.

*Chapter 5.*

### Memory-mapped file (mmap)

Asking the OS to make a file *look like* memory: nothing is read up front; a page (4 KB) is loaded from disk
the first time it's touched, and the OS can drop it again under memory pressure. Lets a 4 GB model "load"
instantly, and the weights are shared between processes using the same file.

*Chapters 12–16.*

### Memory math for bigger models

Weights RAM ≈ parameters × bits ÷ 8. A 7B model at ~4.8 bits ≈ 4.4 GB, plus KV cache. Decode speed ≈
bandwidth ÷ weight bytes, so on this laptop (≈ 20 GB/s), about 4–5 tokens/s for a 4.4 GB model.

*Chapters 12–16.*

### Mixture of experts (MoE)
Instead of one MLP a layer has many small ones, the *experts*, and each token uses only a few. The model can store much (all experts) and
still read little per token. gpt-oss-20b has 32 experts per layer and uses 4: of 21 billion weights a token reads about 3.6.

*Chapter 27.*

### MLP / SwiGLU

The "thinking" half of each layer: two big matrix multiplies with a non-linearity in between, applied to
each token separately. **SwiGLU** is the variant these models use: `down( silu(gate(x)) × up(x) )`.
The "gate" decides how much of each "up" value passes through.

*Chapters 2–4.*

### Model, weights, parameters

A **model** is a big mathematical function that, given some text, predicts what comes next.
Its behaviour is set by millions or billions of numbers called **weights** (also called
**parameters**), learned during training. "Qwen2.5-1.5B" has about 1.5 billion of them.
*Running* the model (**inference**) means doing the math with fixed weights; changing them is training,
which we never do.

*Chapters 2–4.*

### Multi-stage Docker build

A Dockerfile with two `FROM` steps. The first ("builder") image has the compilers and builds our Rust kernels into a
wheel; the second, final image starts clean and only copies that wheel in. Users download the small runtime, not the
~1 GB of compilers (Chapter 16).

*Chapters 12–16.*

### Multi-turn conversation

A chat with several back-and-forth messages. Each turn's prompt = the whole conversation so far, so
consecutive turns share a long prefix, which is the perfect case for prefix caching.

*Chapter 7.*

### MXFP4
4-bit floating point: a sign, two exponent bits and one bit of fraction, so 0, 0.5, 1, 1.5, 2, 3, 4, 6 and the negatives. 32 weights share one
byte that holds a power of two. 4.25 bits per weight.

*Chapter 27.*

### Number formats (dtypes): float32, bfloat16

How each number is stored. **float32** uses 4 bytes (precise). **bfloat16** uses 2 bytes (less precise,
half the memory). Models are usually shipped in bfloat16; we convert to float32 because this CPU has no
fast bfloat16 math (Chapter 5).

*Chapters 2–4.*

### NVIDIA Container Toolkit and `--gpus`

Docker on its own can't see a GPU. The NVIDIA Container Toolkit on the host passes the GPU and its driver into a
container started with `docker run --gpus all`. The CUDA *libraries* travel inside the image (in the PyTorch wheel);
only the *driver* comes from the host, so it must be new enough for the image's CUDA version.

*Chapter 21.*

### Online softmax

Softmax needs the maximum score (for stability) and the sum of exponentials before any output can be computed,
which seems to need two passes over all scores. The online form keeps a running maximum m, running sum l and running
output o; when a new block of scores raises the maximum to m', the old l and o are rescaled by e^(m − m'). One pass,
and the scores are never stored. This is the core of FlashAttention and of decode-attention kernels.

*Chapter 18.*

### Oversubscription (more busy threads than free cores)

When the threads that want to run outnumber the free cores, the operating system takes turns: each thread runs
for a few milliseconds, then waits. A spin-waiting pool is hit hardest, because a job ends only when its *last*
task ends, and a worker that has been switched out holds everyone up while the others spin uselessly. Found on 2026-12-16 (Chapter 6, §6.10): on a busy laptop (load average ~8 on 12 logical CPUs), the Rust decode path with its
default 10 threads ran at 10.8 tok/s; with 2–4 threads it ran at 21–23. On an idle machine all 10 cores help,
because work stealing gives the slow E-cores fewer tasks.

*Chapters 6, 14.*

### Page cache, file pages and anonymous memory
The *page cache* is RAM Linux fills with files it has read; it takes that RAM back whenever a program needs it. *Anonymous* memory is what
a program writes itself: it can only leave RAM through swap. Mapping weights from a file turns the second kind into the first.

*Chapter 25.*

### Pageable vs pinned memory, and hidden syncs

- **Pageable memory** is ordinary host memory that the OS may move. The GPU cannot copy from it directly, so a copy
  from it goes through a staging buffer, and the call returns only when the copy is done. On a busy stream that means
  waiting for **all work queued before it**.
- **Pinned (page-locked) memory** stays put, so the GPU can copy from it on its own. `x.pin_memory().to("cuda",
  non_blocking=True)` queues the copy and returns at once.
- **Hidden syncs:** innocent-looking lines like `mask[rows, cols] = True` (the Python `True` becomes a CPU tensor
  copied from pageable memory), `.item()`, `.tolist()`, or `torch.tensor(x, device="cuda")`.
- **Finding them:** `torch.cuda.set_sync_debug_mode("warn")` warns at every synchronising call. Ember turns it on
  after warm-up with `EMBER_SYNC_DEBUG=1` and prints each distinct call stack once.

*Chapter 22.*

### Paged KV cache (PagedAttention)

Storing the KV cache in small fixed-size pages (e.g. 16 tokens each) handed out as a conversation grows, instead of
reserving one block for the longest possible conversation per user. No memory is wasted on space that's never used,
and pages can be shared (prefix caching), moved, or copied individually (only used pages need to go to RAM on sleep).
Ember's version: one pool `[blocks, layers, 16, kv_heads, head_dim]`; each request keeps a *block table*, and position
p lives in block `table[p // 16]`, slot `p % 16`. A plain cache is the special case of one big block.

*Chapters 8, 17, 18, 21.*

### PCIe and pinned memory

PCIe is the link between the CPU's RAM and the GPU: 12 GB/s in practice for PCIe 3.0 ×16 (the L4 in this book), ~25 GB/s for PCIe 4.0 ×16, ~50 GB/s for 5.0.
Copying a 4.7 GB model therefore takes ~0.2 s. *Pinned* (page-locked) RAM is memory the OS promises never to move or
swap out, so the GPU can read it directly at full speed. Ordinary RAM must first be copied into a pinned staging
buffer, which makes the copy 2–3× slower.

*Chapter 25.*

### P-cores and E-cores (hybrid CPU)

This laptop's i5 has **2 performance cores** (fast, 4.6 GHz) and **8 efficiency cores** (slower, 3.4 GHz).
Because each thread gets an equal share of the work, every step waits for the slowest thread. Adding slow
cores can make things *slower*. The engine therefore uses 1 thread per P-core (2).
See Chapter 6.

*Chapter 5.*

### P-EAGLE

An EAGLE head that gives all its guesses in one pass. Placeholder tokens stand where the unknown earlier guesses would be. The usual head needs one pass per guess, because each guess is the input of the next.

*Chapter 28.*

### Per-call overhead (crossing from Python to Rust)

Each call from Python into Rust converts its arguments (checking numpy arrays' types, shapes and borrows), releases and
re-takes Python's lock, and wakes the thread pool: microseconds each, but a decode step made 36 such calls with ~10
arguments each, ~5 ms per token. Handing the weights over once and making one call per token removed it (Chapter 14).

*Chapters 12–16.*

### Perplexity

How "surprised" a model is by real text it didn't write. Lower is better. We compare it before and after a
change: int8 moved it by only +0.08%.

*Chapter 6.*

### Pinning cost
Pinned RAM copies at full speed, but making it pinned is slow (the operating system locks every page). So a server pins
its buffers once, and reuses them for every sleep, instead of pinning at the moment a model must leave.

*Chapter 25.*

### Pipelined wake

Copying a model to the GPU layer by layer and starting to compute on the first layers while later ones are still
copying, so copying and computing overlap instead of running one after the other.

*Chapter 31.*

### Poisson arrivals
Requests that come at random moments with a fixed average rate, as from many independent users. Fairer than a steady beat: some
moments are crowded, others empty.

*Chapter 25.*

### Power limit
The most a card may draw, 72 W for an L4. At the limit it lowers its clock. A part of the work that does little is then a rest for the card;
remove it, and the other parts run slower.

*Chapter 27.*

### Pre-shuffled weight layouts (Marlin, tinygemm)

Tensor cores read their operands in a fixed per-thread order ("fragments"). A kernel that loads weights in their
natural row order has to shuffle them in registers or shared memory on every call. Marlin and PyTorch's tinygemm
(`_convert_weight_to_int4pack`) shuffle the packed 4-bit weights into that order *once*, when the model loads. Each
call then loads wide contiguous chunks and turns nibbles into half floats with a few bit operations, in place. The
file format stays the same; only the in-memory copy changes.

*Chapter 22.*

### Prefill vs decode

The two phases of generating:
- **Prefill:** process all prompt tokens in **one** pass. Lots of tokens per pass, so it's fast per token.
- **Decode:** generate the reply **one token per pass**, each new token fed back in. Slow per token.

Why decode is slower per token is explained in Chapter 5 (memory-bound).

*Chapters 2–4.*

### Prefix caching

Keep the KV cache of a finished request. When a new prompt starts with the same tokens, reuse that part
of the cache and compute only the rest. This is valid because of **causality**: a token's K/V depend
only on the tokens before it, so the shared beginning has identical K/V.
*Analogy:* re-reading a book you already read up to chapter 5. Pick up from your bookmark instead of
starting over.

*Chapter 7.*

### Prefix, longest common prefix (LCP)

A **prefix** is the beginning of a token list. The **longest common prefix** of two prompts is how many
tokens they share from the start before they differ.

*Chapter 7.*

### Profiler: kernel time vs gaps

A profiler records every kernel the GPU runs, with its start and end time. Adding up the kernel times of one decode
step says how long the GPU was *working*; the step's wall time minus that sum is how long it sat *idle* (waiting for
the CPU to launch the next kernel, or between kernels inside a graph). Group the kernels by kind (matmuls, attention,
small element-wise ops) to see which kind to make faster. (Step 58; PyTorch's `torch.profiler`.)

*Chapters 19, 20.*

### Profiling, overhead

A **profiler** measures where time goes (e.g. "94% in matmuls"). **Overhead** is time spent on bookkeeping
(Python code, launching operations) rather than useful math.

*Chapter 5.*

### Profiling / time breakdown

Measuring where time actually goes (which phase, which matrix) before changing code. Chapter 15: matmuls were 94% of a 7B
prompt, attention 4%, everything else 2%. Two guesses about caches turned out wrong; the measurements pointed at the
instruction mix instead.

*Chapter 15.*

### A prompt as rows (causal attention from per-row lengths)

A decode step has one new token per user; each is a *row* with its own position, its own KV slot and its own length
(how many positions it may see). A prompt chunk of T tokens is T such rows of one sequence, with lengths
start+1..start+T. If every row's key and value are written before attention runs, row i reads exactly the positions
up to its own, which is the causal mask, with no mask built at all. So one kernel and one CUDA graph per row count
serve decode steps, prompt chunks, and batches mixing both.

*Chapter 21.*

### Prompt, completion

The **prompt** is everything given *to* the model (the formatted conversation). The **completion**
is what the model generates in reply.

*Chapters 2–4.*

### Prompt-lookup (n-gram) decoding

A draft-free variant: guess the next tokens by finding the current text earlier in the prompt and copying
what followed. It works well when answers repeat parts of the input (code edits, summaries).

*Chapter 9.*

### Python's GIL and work that "lets go" of it

Only one Python thread runs Python code at a time: it holds the **GIL** (global interpreter lock). Libraries written
in C or Rust can let go of it while they work, so other Python threads run meanwhile; some don't. Hugging Face's
tokenizer: `encode` keeps the GIL, `encode_batch` lets go. In a server, the HTTP thread tokenizing a long prompt
with `encode` also slows the engine's thread, which needs the GIL to launch its GPU kernels. Measuring it: spin a
counter in a second thread and see how fast it counts while the first works (45% under `encode`, 93% under
`encode_batch`).

*Chapter 24.*

### Quantization

Storing weights with **fewer bits**, e.g. int8 (1 byte) instead of float32 (4 bytes): ¼ of the memory,
and since decode is memory-bound, up to ~4× faster. The cost is a small rounding error.

*Chapter 6.*

### Quantization formats: Q8_0, Q4_0, Q4_K, Q6_K (k-quants)

llama.cpp's named formats. **Q8_0:** int8, one float16 scale per block of 32 (8.5 bits per weight).
**Q4_0:** 4-bit, one scale per 32 (4.5 bits). **K-quants** group 8 blocks of 32 into a **super-block** of 256:
one float16 scale for the super-block, and 6-bit scales for each block *relative* to it, so the per-block
scales cost little. **Q4_K** = 4.5 bits per weight with a scale *and* a minimum per block; **Q6_K** = 6.56
bits. A "**Q4_K_M**" file mixes them: most tensors Q4_K, the most sensitive ones (part of `ffn_down`/`attn_v`,
the output layer) Q6_K.

*Chapters 12–16.*

### Quantized checkpoint file

Quantizing takes time (calibration and a search per group), so engines do it once and save the result: the packed
integers, scales and minimums, plus metadata saying how they were made (group size, method) and for which model.
Loading it skips both the work and the full-precision copy. GGUF files are one such format; ours is a safetensors file
next to the model (Step 66).

*Chapter 20.*

### Reference count and copy-on-write

A *reference count* says how many caches use a KV block; the block is free again when it drops to 0. Sharing lets
two requests with the same prompt start use the same blocks without copying. *Copy-on-write*: a shared block is
copied only at the moment someone needs to write into it, so the other users keep seeing the original.

*Chapter 17.*

### Reference implementation, verification

A known-correct implementation to compare against: Hugging Face `transformers`. We feed both the same
input and check that the numbers match to ~0.00003. A hand-written model can be subtly wrong and still
produce plausible text, so this check comes first.

*Chapters 2–4.*

### Reference path

A simple, obviously-correct way to compute the same result as an optimized one, used to test it. On the CPU the
reference was PyTorch float32 (Chapter 2) checked against Hugging Face; on the GPU it is the same Python model with
PyTorch's own CUDA kernels. Our own GPU kernels are then checked against it.

*Chapter 18.*

### Register tile / micro-kernel

The innermost piece of a matmul: a few input rows × a few weight rows (here 4 × 2) whose running sums all live in
CPU registers. Each loaded value is reused by every row of the other side: one weight load serves 4 inputs, one
input load serves 2 weights. Around it, cache blocking keeps the next-bigger pieces in L1/L2 (Chapter 13: 16 weight
rows unpacked once per task, inputs in blocks of 32 rows). Decode (1 input row) can't reuse anything, which is why
it has its own kernel.

*Chapters 12–16.*

### Release build

Rust (like C++) compiles slowly-but-checked code in *debug* mode and fully optimized code in *release* mode
(`--release`). Benchmarks only mean anything in release mode, where code can easily be 10–50× faster.

*Chapters 10–11.*

### Release candidate

A published version, such as `0.1.0rc5`, that becomes the release if nobody finds a fault in it.

*Chapter 29.*

### Repetition penalty

Lowers the score of every token the request has already seen (positive scores divided by the penalty, negative ones
multiplied), so the model repeats itself less. Many models ship a default in `generation_config.json` (Qwen2.5: 1.1),
and servers apply it unless the request overrides it. On a GPU it touches the whole [users × vocabulary] logits table
every step, so how it is written matters: 6 separate PyTorch operations took 4.15 ms at 128 users; one kernel that
reads each value once, 0.75 ms.

*Chapter 24.*

### Request

**One question sent to the engine plus everything it generates in reply.** You typing a message =
1 request; two apps sending messages at the same time = 2 requests.

*Chapters 2–4.*

### Request vs Sequence

A **request** is the user-facing idea (one question + its reply). A **Sequence** is the engine's internal
object tracking one request: its prompt, generated tokens, KV cache, sampler, and its state
(prefilling → decoding → finished).

*Chapter 8.*

### Resident memory of a sleeping model
What stays on the GPU after weights and KV cache have left: recorded graphs, their work buffers, compiled kernels, small
tables. It limits how many sleeping models one GPU can carry.

*Chapter 25.*

### Residual distribution

With sampling, when the target rejects a guess d, the replacement is drawn from max(0, p − q),
renormalized: "what the target wants more than the draft offered". Together with accepting d with
probability min(1, p(d)/q(d)), this makes every output token follow p exactly (`engine/speculative.py`, `verify`).

*Chapter 9.*

### RMSNorm

A step that rescales a vector so its average size is about 1, keeping the numbers stable as they pass
through dozens of layers. Done before attention, before the MLP, and at the end.

*Chapters 2–4.*

### Rollback

Verification writes K/V for every guess into the target's KV cache. Rejected guesses are undone simply by
setting the cache's `length` back to the last valid position. The stale entries get overwritten by the next
step, so nothing needs to be copied or erased. The draft's cache is rolled back the same way.

*Chapter 9.*

### Roofline: memory-bound vs compute-bound ceilings

Every kernel has two speed limits: how fast memory can deliver the bytes (~21 GB/s here) and how fast the
cores can do the arithmetic. The lower one is the **roofline** for that kernel. Decode is already at ~90%
of the memory limit, so no language can make it much faster. Prefill is far from it, limited by
arithmetic, which is where more cores and better instructions help.

*Chapters 10–11.*

### RoPE (Rotary Position Embedding)

Attention on its own doesn't know word order. RoPE encodes each token's **position** by *rotating* its
query and key vectors by an angle that depends on the position. The dot product between two tokens then
depends on how far apart they are.

*Chapters 2–4.*

### Rounding up to a power of two (pinned memory)
PyTorch rounds each pinned block up to the next power of two and keeps it when it is freed. Good for small buffers that come and go;
for one block of 14.2 GB it means 16. Ember asks CUDA for its big blocks itself, at their exact size (Chapter 25).

*Chapter 25.*

### Router
A program in front of several servers that passes each request to the right one. vLLM needs one to share a GPU between models, since each of
its processes serves one model.

*Chapter 25.*

### Router (mixture of experts)
The small matrix in a mixture-of-experts layer that gives each token one score per expert. The best few are used, their outputs added with the
softmax of the scores as weights. Not the router in front of several servers.

*Chapter 27.*

### Running state (linear attention)

Ordinary attention keeps a key and a value for every token and looks at all of them for each new one. The *gated linear attention* in three of four layers of Qwen3.5 to 3.8 keeps one matrix per head instead. Each token changes it: old content fades a little, new content is
written in. Memory and work per token stay the same however long the text is. The price: the past is mixed into one matrix, so it cannot be cut back to an earlier token.

*Chapter 30.*

### Rust, Cargo, crate

**Rust** is a systems programming language: as fast as C/C++, but its compiler refuses many memory bugs
(use-after-free, data races) at compile time. **Cargo** is its build tool and package manager. A **crate**
is a Rust package (ours lives in `rust/`); crates from others (like `rayon`) are downloaded by Cargo.

*Chapters 10–11.*

### Same address, different memory (GPU virtual memory)
Like a CPU, a GPU uses *virtual* addresses: numbers that the driver maps to real memory. CUDA lets a program reserve a
range of addresses on its own, put memory behind it (map), take the memory away (unmap) and later map other memory at the
same addresses. For a sleeping model this is the key trick: its memory goes to someone else, its addresses stay, and
everything that remembers those addresses (CUDA graphs above all) still works after waking.

*Chapter 25.*

### Sampling: greedy, temperature, top-k, top-p, min-p, repetition penalty

How the next token is picked from the probabilities:
- **Greedy** (temperature 0): always take the most likely token. Deterministic.
- **Temperature:** below 1 = more focused, above 1 = more random.
- **Top-k:** only consider the k most likely tokens.
- **Top-p** (nucleus): only consider the smallest set of tokens whose probabilities add up to p.
- **Min-p:** drop tokens less than min_p × (probability of the best token).
- **Repetition penalty:** make tokens already used less likely.

*Chapters 2–4.*

### Saved state

A copy of the running states at one place in the text. A new request can start only from such a place, so what matters is *where* the copies are made: after the instructions, after the person's last message, before a reply and at its end. That is where an agent's next prompt goes on.

*Chapter 30.*

### Scale after the dot (per-group scaling)

A group-quantized weight is q·s + m. Instead of rebuilding every weight (one multiply-add per weight) and then
multiplying, one can multiply x by the raw integers q (exact in 16 bits) group by group and scale only the small
result: Σ x·(q·s + m) = s·Σ x·q + m·Σ x. Fewer operations per weight, but one scaling of the whole [rows × columns]
result per group, and many tiny products. Step 76: slower than rebuilding the weights, at every size.

*Chapter 22.*

### Scale granularity (how many values share one scale)

Smaller groups follow the data more closely (more accurate) but cost a float multiply-add each time the scale
changes. Chapter 13 measured it for 4-bit weights × int8 inputs: one input scale per 32 values → perplexity 13.698,
per 128 → 13.750 (+0.4%), per 256 (llama.cpp's Q8_K) → 13.844 (+1.1%). The coarser kernel was only 1.1–1.17×
faster on whole prompts, so we kept 32.

*Chapters 12–16.*

### Scheduler

The logic deciding, each step, which requests run and how many tokens each contributes.

*Chapter 8.*

### Separate context per request

Requests in a batch **share only the model weights** and the forward pass. Each has its **own** KV
cache, positions and context window (4096 tokens *each*). Attention is computed per request, so no
request can see another's tokens. The batching test proves it: batched and one-at-a-time text are identical.

*Chapter 8.*

### Serverless GPU (Modal): image, volume, cold start

Modal runs a Python function in a container on a rented GPU only while the function runs, billed per second. The
*image* is the container's software (Python packages, our code), built once and cached. A *volume* is storage that
survives between runs (here: model files), billed per GB per month. A *cold start* is the delay to start a
container, load the image and the model before the first useful work.

*Chapter 18.*

### Shipping tuned settings per GPU

Autotuning picks each kernel's tile sizes by timing them on the GPU at hand; doing it for every shape at start-up can
take minutes. Since the best settings depend only on the GPU model (and roughly on the compiler version), they can be
measured once per GPU and shipped with the program; a machine with that GPU starts with them, and one with another
GPU tunes as before. vLLM ships such tables for its fused-MoE kernels. Ember: `engine/autotune_defaults.json`
(Step 77).

*Chapter 22.*

### Silent failure

The server cannot do what was asked, does something else, and says nothing. The caller then blames the model.

*Chapter 29.*

### SIMD, AVX2, FMA, registers

**SIMD** ("single instruction, multiple data") means one CPU instruction works on several numbers at
once. **AVX2** is the SIMD instruction set on this CPU (8 floats at a time). **FMA** ("fused multiply-add")
computes `a × b + c` in one instruction. **Registers** are the CPU's tiny, fastest storage slots (16 SIMD
registers on AVX2).

*Chapter 6.*

### Sleep mode / wake

Moving an idle model's weights off the GPU into RAM (sleep) and back when it is needed (wake), while the server process
keeps running. vLLM's sleep mode is opt-in and drops the KV cache. In Ember it is on by default (the user can switch
it off) and keeps the used KV pages in CPU RAM while the model sleeps; each conversation's pages go back to the GPU only
when that conversation continues (KV-preserving sleep).

*Chapter 25.*

### Sliding-window attention
A token sees only the last few positions (128 in every second layer of gpt-oss). The layers between see everything, so far information still
arrives.

*Chapter 27.*

### SM, warp, thread block

A GPU is built from *streaming multiprocessors* (SMs): the L4 has 58, an A100 108, an H100 132. Each SM runs many
threads, in groups of 32 called *warps* that execute the same instruction at the same time on different data (like a
very wide SIMD register). A kernel's threads are split into *thread blocks*; each block runs on one SM and its
threads can share that SM's fast on-chip memory (*shared memory*).

*Chapter 18.*

### Solving a chunk at once (triangular system)

Each token's change depends on the changes before it, which would mean one token after the other. Within a chunk of 64 tokens these dependencies are a triangular system of equations, which a GPU solves in one call, for all chunks together. Only the state is handed from chunk to chunk.

*Chapter 30.*

### Special tokens, EOS / stop tokens

Tokens that aren't normal text but act as markers, e.g. `<|im_start|>` (a message begins) and `<|im_end|>`
(a message ends). **EOS** ("end of sequence") is the token the model emits when it's done answering;
the engine stops when it sees one.

*Chapters 2–4.*

### Speculation length (k)

How many tokens the draft guesses per round. Too few wastes the opportunity; too many wastes work when an
early guess is wrong.

*Chapter 9.*

### Speculative decoding

Decode is memory-bound: checking **5 tokens** in one forward pass costs about the same as generating
**1** (the weights are read once either way; the batching results showed this). So:
1. A small, fast **draft model** quickly guesses the next few tokens.
2. The big **target model** checks all the guesses in **one** forward pass.
3. Keep the guesses it agrees with, plus one token of its own. Repeat.

If the draft is right most of the time, you get several tokens for roughly the price of one big-model step.
*Analogy:* a junior writer drafts a sentence and a senior editor approves it in one read instead of
writing every word themselves.

*Chapter 9.*

### Spin-waiting threads (OpenMP wait policy)

When a parallel loop ends, thread-pool workers don't go to sleep at once: they spin (busy-loop) for a while in
case more work comes, because waking a sleeping thread costs microseconds. Great when one library runs
back-to-back loops; harmful when two thread pools take turns (PyTorch's OpenMP and our Rust rayon pool), since
each pool's spinning threads occupy the cores the other one needs. Chapter 13: the 4-bit decode step through the
PyTorch path took 269 ms per token for this reason, versus 60 ms with whole layers in Rust (one handoff per
layer). `OMP_WAIT_POLICY=PASSIVE` makes OpenMP threads sleep at once: it helps the mixed case but slows
pure-OpenMP code, so the real fix is not mixing the pools in hot loops.

*Chapters 12–16.*

### Spin-waiting worker pool

Workers that wait for the next job by busy-looping on a shared counter (with the CPU's `pause` hint) instead of
sleeping. A new job starts in well under a microsecond and the cores look busy, so the clock stays up. The cost is
power while waiting, so they sleep after a few ms without work. llama.cpp's threads work this way; ours do for decode
since Chapter 14 (`rust/src/spin.rs`).

*Chapters 12–16.*

### Split GGUF files

A big model can be published as several GGUF files (`name-00001-of-00002.gguf`, `-00002-of-…`), made with llama.cpp's
`gguf-split`. Each part is a complete GGUF file with some of the tensors. Part 1 also has all the metadata, and every
part says which part it is (`split.no`, `split.count`). You open part 1; the reader finds and merges the rest
(Chapter 12).

*Chapters 12–16.*

### Split-K / FlashDecoding

In decode, each user has one query, so a kernel with one program per (user, head) has few programs: with one user and
2 KV heads, 2 of the L4's 58 SMs do the attention. FlashDecoding splits each user's positions into slices handled by
separate programs, each producing a partial (m, l, o), and a second small kernel combines them with the online-softmax
rescaling. Worth it for long contexts.

*Chapter 18.*

### Split-K for matrix multiplies

A matmul's programs are usually one per tile of output columns. A matrix with few output columns and long rows
(Qwen's `w_down`: 1,536 columns, rows of 8,960) then has too few programs to keep every SM busy, each walking a long
row. Split-K cuts each row into S pieces done by S programs, each writing a partial sum; a small second step adds
the S pieces. More programs, a little extra traffic for the partial sums. (The same idea as FlashDecoding's split over
positions in attention.) Step 76: w_down at 16 rows in 4 bits 91 → 46 µs.

*Chapter 22.*

### SSE (Server-Sent Events)

The streaming format the API uses: the server keeps the HTTP connection open and sends one
`data: {...}` line per text chunk.

*Chapters 2–4.*

### Static vs continuous batching

**Static batching** starts a group of requests together and accepts no new ones until all have finished
(a bus that only departs when full and won't stop until everyone reaches the end). **Continuous
batching** lets requests **join and leave between every step**.

*Chapter 8.*

### Step (iteration)

One forward pass that advances *every* running request: decoding requests get 1 new token each, and
prefilling requests process a chunk of their prompt.

*Chapter 8.*

### Synthetic vs real workloads

A synthetic benchmark (S1–S3: random text, fixed 128-token prompts) isolates one thing: the decode step, or prompt
speed. Real use looks different:
- a code assistant sends long prompts (several files, thousands of tokens);
- many requests share most of that prompt (the same repository), so the prefix cache matters;
- attention over long contexts costs more per token.

S4 (Step 80d) is a workload like that: Ember's own source files as context, several users per repository, a
different question each.

*Chapter 22.*

### Target CPU: `native` vs a baseline like `x86-64-v3`

Compilers may only use instructions they're told exist. `target-cpu=native` means "everything this exact CPU has":
fastest here, but the program can crash with "illegal instruction" on an older or different CPU. A baseline such as
`x86-64-v3` (AVX2, FMA, BMI2: Intel Haswell 2013+, AMD 2015+) runs everywhere from that generation on. Code that needs
newer instructions (our AVX-VNNI kernels) is compiled separately with `#[target_feature]` and chosen at runtime after
asking the CPU what it supports (Chapter 16).

*Chapters 12–16.*

### Tensor cores and tl.dot

Units in each SM that multiply small matrices (e.g. 16×16 by 16×16 in bf16) in one instruction, many times faster
than ordinary multiply-adds. Triton uses them through `tl.dot`. A matrix-vector product (one row) cannot use them
well; several users' rows, or a prompt's tokens, can (Step 63).

*Chapter 20.*

### Tensor core instructions by hand: mma.sync, ldmatrix, cp.async

Triton writes these for you; a CUDA kernel can use them directly (inline PTX), which is how Marlin works:
- **`mma.sync.m16n8k16`**: one warp (32 threads) multiplies a 16×16 tile of A by a 16×8 tile of B and adds into a
  16×8 tile of C, in bf16 or fp16 with float32 sums. No thread holds a whole tile: each holds a fixed piece of it
  (a *fragment*), e.g. for B thread t holds the 4 values at column t/4, rows 2·(t%4), +1, +8, +9. The PTX manual
  gives the map; a layout bug gives wrong numbers, not an error.
- **`ldmatrix`**: loads 8×8 tiles from shared memory straight into that fragment order, one row address per thread.
- **`cp.async`**: copies global memory to shared memory without passing through registers, and without waiting.
  The kernel starts the copy for chunk c+2 and computes chunk c meanwhile (a *pipeline* of 2–4 *stages*);
  `cp.async.wait_group` waits only for the oldest chunk.
- **Pre-shuffled + in-register unpacking:** if the 4-bit weights are stored in fragment order, each thread loads its
  own 16 bytes with one wide load and turns them into B fragments with a few bit operations
  (`(w >> 4i) & 0x000F000F | 0x43004300` is two bf16 values 128 + q).

*Chapter 23.*

### Testing against the reference

The Python engine becomes the known-correct reference. Every Rust kernel must match it within a set
tolerance, just as Python was checked against Hugging Face in Chapter 2.

*Chapters 10–11.*

### Thin matmul (2–16 rows)

With a few users decoding, each matmul is a few rows of x times a big weight matrix: still limited by reading the
weights once, like the 1-row matrix-vector product, but libraries pick general matmul kernels for it that reach less
of the memory bandwidth. A kernel written for it pads the rows to the tensor cores' minimum (16) and streams the
weights once (Step 78's `gemm_small`).

*Chapter 22.*

### Thread pool, rayon, work stealing

A **thread pool** keeps worker threads alive and hands them tasks, avoiding the start-up cost each time.
**Rayon** is Rust's standard parallelism library. With **work stealing**, the work is cut into many small
pieces; a thread that runs out of work takes pieces from a busy thread's queue.

*Chapters 10–11.*

### Threads, cores, hyper-threads

A **core** is one independent processor inside the CPU. **Threads** are streams of work; we split each
matmul across several threads. **Hyper-threading** runs 2 threads on one core, and they *share* that
core's math units.

*Chapter 5.*

### Throughput (tokens/s), latency, TTFT

- **Throughput:** how many tokens are produced per second (total, across all users).
- **Latency:** how long one user waits.
- **TTFT (time to first token):** the wait before the first word appears, mostly prefill time.

*Chapter 5.*

### Throughput vs latency trade-off, fairness

Batching raises **total** throughput and spreads waiting fairly (4 users all got their first word after
3.2 s instead of 1.2 / 8.4 / 15.1 / 22.3 s), but the first user waits a bit longer than if they had been
alone.

*Chapter 8.*

### Tied embeddings

Some models use one matrix for both ends: the embedding (token id → vector, reading one row per token) and the output
layer, lm_head (vector → a score for every token, reading the whole matrix every step). Qwen2.5-1.5B and SmolLM2 do.
Quantizing the output layer then means keeping two copies: the embedding as it was, lm_head in 4 bits (Step 65).

*Chapter 20.*

### Tiled prompt attention (query tiles)

Several consecutive rows of one prompt, with all the query heads that share a KV head, in one program: it loads each
key and value once for the whole tile and does the math as one small matrix multiply on the tensor cores. Causality
still comes from each row's own length. Tile shape and warp count must be measured on the GPU (one wrong warp count was
29× slower).

*Chapter 21.*

### Tiling / cache blocking

Splitting a big matmul into small tiles that fit in the CPU cache, so data is reused while it's still
close to the CPU instead of being fetched from RAM again. This is how BLAS libraries get their speed.

*Chapters 10–11.*

### Time per output token (TPOT) and p95

TPOT is how long a user waits for each token after the first: (time of the last token − time of the first) / (tokens
− 1). With many users the average hides the unlucky ones, so serving benchmarks report the **p95**: the value 95% of
users do better than. (With 8 users, the p95 is simply the slowest one.)

*Chapter 21.*

### Timing on the GPU's own clock (CUDA event timing)

A CUDA event put into the GPU's queue gets the GPU's timestamp when the GPU reaches it. Two events around some work
give the GPU's own time for it; an event at the end of one step and one at the start of the next give the time the
GPU sat **idle** in between. Read them later (after a sync that happens anyway), and the measuring costs nothing.
Zero idle means the host keeps the GPU fed and only GPU work can shorten the step.

*Chapter 24.*

### Timing small kernels where they run

A kernel of a few microseconds, called from Python in a loop, is timed by its launch (the host's work to start it),
not by its GPU work: Triton's launcher made a 1.3 µs kernel look like 32 µs. Inside a CUDA graph (as Ember serves),
launches cost almost nothing. Record many calls into one graph and time the replay.

*Chapter 24.*

### Token, tokenizer, vocabulary

Models don't read letters or words; they read **tokens**, which are chunks of text such as `"Hello"`,
`" world"`, `"ing"` or `"!"`. The **tokenizer** converts text → token IDs (integers) and back. The
**vocabulary** is the full list of tokens the model knows (151,936 for Qwen; 49,152 for SmolLM).
A rough rule: 1 token ≈ ¾ of an English word.

*Chapters 2–4.*

### Tool call

The text in which a model asks for a tool, in a form that differs from family to family. The server recognises it and hands it over as data; the agent runs the tool.

*Chapters 29 and 30.*

### Top-1 agreement, KL divergence

Two more ways to compare a changed model against the original. **Top-1 agreement:** how often both pick
the same most-likely token. **KL divergence:** how different the full probability distributions are
(0 = identical).

*Chapter 6.*

### TPOT vs inter-token latency (ITL), and mean / p50 / p95

- **TPOT** (time per output token) is one number per request: (time of last token − time of first token) /
  (tokens − 1). **ITL** is every single gap between two consecutive tokens of a request.
- **mean / p50 / p95:** the average, the middle value, and the value 95% of the samples are under. If a server is
  slower only in its tail, its p95 is far off but its p50 is not; if mean, p50 and p95 are all off by the same amount,
  the cost is paid on every round. A histogram of all ITL gaps shows which one it is at a glance.

*Chapter 24.*

### Transformer, layer

The architecture of all modern LLMs. It's a stack of identical **layers** (30 in SmolLM, 28 in
Qwen-1.5B). Each layer does two things: **attention** (look at other tokens) then an **MLP** (process
this token on its own).

*Chapters 2–4.*

### Triton: program, grid, block

Triton is a language (embedded in Python) for writing GPU kernels. Instead of writing what each of thousands of
threads does (CUDA), you write what one *program* does with whole blocks of data (`tl.load` a [16, 128] tile, multiply,
`tl.sum`), and Triton maps it onto threads. The *grid* is how many programs run, e.g. one per (user, KV head).
`tl.constexpr` sizes are fixed when the kernel is compiled and must be powers of two. `TRITON_INTERPRET=1` runs a
kernel on the CPU with numpy, slowly but exactly, which is how Chapter 18 was debugged without a GPU.

*Chapter 18.*

### Triton specialisation (why new shapes compile)

Triton compiles a kernel again for each new combination of compile-time constants and of *kinds* of integer argument:
equal to 1, a multiple of 16, or other. Compiling takes 0.5–2 s, so a server's warm-up must run every kind of shape it
will meet, or keep such integers fixed (e.g. rounded up to a multiple of 16).

*Chapter 21.*

### TTFT (time to first token)

Time from sending a request until the first token of the reply arrives. It includes queueing, reading the prompt and,
for a sleeping model, waking it.

*Chapter 31.*

### Unpack once, then a library matmul

For many rows (a prompt, a big batch) a matmul is limited by arithmetic, not by reading the weights, and a 4-bit
kernel that unpacks each tile of weights for every tile of rows repeats that work many times. Unpacking the whole
matrix once into a bf16 *scratch buffer* (memory kept and reused, here one per matrix shape) and calling the library's
matmul (cuBLAS) costs one extra write and read of the matrix but runs the arithmetic at full speed. For few rows the
fused kernel wins (it reads only 4 bits per weight); engines switch between the two by the number of rows (Step 64b).
The size of the matrix matters too: if the unpacked copy fits in the L2 cache, it is written to and read back from
the cache, almost for free (Step 64c: from 32 rows for such matrices, from 256 for bigger ones).

*Chapter 20.*

### unsafe

Rust's escape hatch: a block where *you* promise the compiler that raw pointer access or CPU-specific
instructions are valid. Kernels use a small `unsafe` core wrapped in a safe function that checks sizes
first, so the rest of the program can't misuse it.

*Chapters 10–11.*

### Verification, acceptance rate

**Verification** is the target model's single forward pass over the draft's guesses. The **acceptance
rate** is the fraction of guessed tokens the target agrees with. It decides the speed-up.

*Chapter 9.*

### Virtual addresses that are never given back
A range of GPU addresses costs no memory but stays taken until it is freed. A program that loads and unloads models for weeks should give
them back.

*Chapter 26.*

### VRAM (GPU memory)

The GPU's own memory: very fast (1–3 TB/s, ~50–150× this laptop's RAM) but small (16–80 GB). Weights and the KV cache
must be in it for the GPU to compute on them, so it is the scarce resource when serving several models or users.

*Chapter 31.*

### W4A8: integer dot products for 4-bit weights

Round the *input* row to int8 once per token (a scale per 32 values), then multiply it with the unpacked 4-bit
weights using integer instructions (`vpdpbusd`: 32 multiply-adds at once), applying the block scales once per
32 weights. Far less work than turning every weight into a float (Chapter 13: 106 → 54 ms per token).

*Chapters 12–16.*

### W8A16 vs W8A8

Shorthand for the bits used for **W**eights and **A**ctivations. **W8A16:** int8 weights, activations
kept in float (what we use). **W8A8:** both int8 (what FBGEMM did, and why it failed: Chapter 6).

*Chapter 6.*

### Warm and cold weights
A benchmark that repeats one layer finds its weights in the GPU's cache. A real step never does. Measure all layers in turn.

*Chapter 27.*

### Weight layout
The order in which a matrix's numbers lie in memory. Each kernel has an order it reads fastest. Keeping one copy per kernel costs memory; one order
for all kernels costs a little speed.

*Chapter 26.*

### Weight repacking / interleaving 8 rows (`Q4Kx8`)

Rearranging the weights once at load time into the order the kernel reads them. Here 8 weight rows are interleaved, so
one 256-bit register holds 4 values from each of 8 rows (one row per 32-bit lane). An input's 4 matching values are
*broadcast* (copied into every lane), so each lane computes a different output and the float work is shared by 8 rows.
llama.cpp does the same (`block_q4_Kx8`). Kept exactly as compact as the file (1152 bytes per 8 rows per 256 values), so
decode, which reads every byte once, is not slowed.

*Chapter 15.*

### Wheel (pip package)

A pre-built Python package file. A wheel with the Rust parts already compiled means `pip install ember-llm` works
without installing Rust.

*Chapter 29.*

### Work stealing

A way to share work among threads unevenly: fast threads that finish early "steal" chunks from slow ones,
instead of every thread getting an equal share. It would let the slow E-cores help without holding back
the P-cores. Planned for Chapters 10–11.

*Chapter 8.*

### YaRN
Stretches rotary positions for longer texts: pairs that turn slowly (long distances) are slowed down by the full factor, fast ones (neighbours)
not at all, those between partly.

*Chapter 27.*

### Zero-point / asymmetric quantization

Instead of mapping zero to zero (symmetric: w = scale · q), also store a **minimum** (offset):
w = scale · q − min. The 16 levels then cover the actual range of a block (e.g. −0.1…+0.5) instead of a range
symmetric around zero (−0.5…+0.5), which wastes levels. Q4_K is asymmetric; Q4_0, Q8_0 and Q6_K are symmetric.

*Chapters 12–16.*
