---
title: Every experiment and its results
summary: Every experiment script in Ember's repository - the question it asked, how it was set up, the headline result, and what was decided because of it - in the order they were run.
---

An **experiment** here is a script in `experiments/` that answers one question with a measurement. Tests (Appendix B)
check that something is correct. Experiments decide what to build next. This appendix lists all 21 scripts in the
order they were run, plus the GPU check scripts in `gpu/` (Part VI), with the question, the setup, the headline result and the decision it led to. The chapters have
the full tables.

A few measurements were made with short throwaway scripts that aren't in the repository. They're listed at the end.

## C.1 Part III: int8, caching, batching, speculation

### `int8_kernels.py`: which int8 matmul is actually fast on this CPU? (Chapter 6)

- **Setup:** three int8 approaches against float32 on Qwen's real matrix shapes, at 1 row (decode) and 256 rows
  (prompt), 4 threads.
- **Result:**
  - Naive "dequantize, then matmul" is 10× *slower* than float32.
  - PyTorch's `_weight_int8pack_mm` has no fast path for this CPU: slower than float32, and 38× slower for prompts on
    `lm_head` (13.6 s against 0.36 s).
  - FBGEMM W8A8 is fast (3.2× on `lm_head`) but rounds activations with one scale per vector: 2–12% error.
  - It also exposed a benchmark trap: a 4 MB matrix that fits in L3 looked 8× faster, more than byte-counting allows.
- **Decision:** judge on whole-model speed and perplexity; be ready to write a W8A16 kernel.

### `quant_error_source.py`: is the accuracy loss from rounding weights or activations? (Chapter 6)

- **Setup:** fake quantization (round to int8 and straight back) applied to weights, activations or both, on SmolLM2
  and Qwen2.5-0.5B.
- **Result:**

| Rounding applied | SmolLM2 | Qwen2.5-0.5B |
|---|---|---|
| none | 17.739 | 18.877 |
| weights only (W8A16) | 17.745 (+0.03%) | 18.893 (+0.08%) |
| activations only | 18.257 (+3%) | 19.584 (+4%) |
| both, carefully | 18.302 (+3%) | 19.608 (+4%) |

- **Decision:** weights in int8, activations in float (W8A16), with Ember's own kernel.

### `multi_turn_ttft.py`: what does a prefix cache do for a chat? (Chapter 7)

- **Setup:** a 6-turn conversation, time to first token per turn, cache off against on.
- **Result:** turn 6 went from 16.64 s to 1.05 s. In total, **53.7 s → 5.7 s (9.4×)**, because each turn computed only
  its 16–24 new tokens instead of the whole conversation.
- **Decision:** prefix caching on by default.

### `small_batch_kernel.py`: how much does a second, fourth or eighth row cost? (Chapter 8)

- **Setup:** Qwen-1.5B's fused gate+up matrix (27.5 MB int8, bigger than L3), 1–128 rows, three kernels.
- **Result:**
  - 1 row at **18.7 GB/s**, the RAM limit.
  - 4 rows cost barely more than 1 (1.97 against 1.47 ms); the cost per row falls 3.7× by 8 rows.
  - From ~16 rows the arithmetic becomes the limit, and from 32 MKL's float32 matmul does better.
- **Decision:** the small-batch kernel handles up to 16 rows, tile + BLAS above that. Benchmarks take the minimum of
  20 runs for kernels (disturbances only make runs slower).

### `concurrent_users.py`: what do users feel with continuous batching? (Chapter 8)

- **Setup:** 4 chat requests arriving at once, 64 tokens each, Qwen2.5-1.5B int8, `max_batch=1` against continuous
  batching.
- **Result:**
  - The fourth user's first token: **22.3 s → 3.2 s**.
  - All done in **28.5 s → 13.7 s (2.1×)**.
  - User 1 waits longer (1.2 s → 3.2 s), because the machine is shared.
- **Decision:** continuous batching is the server's default.

### `speculative_speed.py`: does speculative decoding pay off here? (Chapter 9)

- **Setup:** Qwen-1.5B int8 target, 0.5B draft model or n-gram drafter, k = 2–8, three tasks (chat, code, edit),
  greedy, 128 tokens.
- **First run: numbers that didn't add up**, measured on battery with a browser open. Re-run on AC:
  - 0.5B draft: code **1.33×** (13.7 against 10.3 tok/s), edit 1.26×, chat **slower at every k**.
  - n-gram: edit **2.0×** (21.1 against 10.4) because the answer copies the prompt; ~10% slower on chat and code.
  - Larger k isn't always better.
- **Decision:** an adaptive policy that picks k each round from measured costs, including k = 0. Measured interleaved,
  the n-gram policy met its goal; the draft-model policy guessed too much on chat (9.5 against 10.7 tok/s).

### `int8_attribution.py`: was int8's speed-up the bytes or the kernel? (Chapter 6, run later)

- **Setup:** Qwen2.5-0.5B, 2 threads, 64 tokens after a 128-token prompt, median of 3, one process: float32; int8
  rebuilt as float32 on every call; PyTorch's built-in int8 kernel; our C++ kernel; today's default (whole layers in
  Rust). Perplexity for float32 and int8. Run on 2026-12-16 on a busy laptop.
- **Result:** 8.29 / 1.01 / 3.31 / **25.14** tok/s; our kernel reads at the same ~16 GB/s as float32, so its 3.03× is
  the 3.1× fewer bytes. Perplexity +0.50%. The Rust default ran at 11.49 with 10 threads and 21–23 with 2–4.
- **Decision:** storage sets the ceiling, the kernel reaches it (Chapter 6, §6.10). The Rust result exposed
  oversubscription of the spinning pool on a busy machine (Chapter 14): to be fixed in a later step.

## C.2 Part IV: Rust and int8 prompts

### `rust_int8_kernel.py`: is a Rust port as fast as the C++ kernel? (Chapter 10)

- **Setup:** Rust int8 decode kernel (rayon work stealing) against the C++ kernel (static OpenMP), Qwen-1.5B matrices,
  2–12 threads.
- **Result:** same speed and agreement under 10⁻⁵ (`lm_head`: 11.10 ms C++ against 11.08 ms Rust at 2 threads). On tiny
  matrices, Rust's per-call cost made it slower (0.10 against 0.05 ms).
- **Decision:** Rust as the core language. Decode is at the memory roofline, so further speed must come from fewer
  bytes or more tokens per read.

### `w8a8_accuracy.py`: are int8 activations accurate enough with a finer scale? (Chapter 11)

- **Setup:** Qwen2.5-0.5B, 4,096 tokens, perplexity / KL / top-1 against W8A16, for different activation scale sizes
  and layer choices.
- **Result:** one scale per row costs +3.5%; **one scale per 128 values costs +0.49%** (KL 0.0056, top-1 94.5%); per
  32 values +0.20%.
- **Decision:** W8A8 with group-128 activation scales for prompts.

### `w8a8_kernel.py`: how fast is a Rust W8A8 kernel with AVX-VNNI? (Chapter 11)

- **Setup:** the four matmuls of a Qwen-1.5B layer for a prompt chunk, C++ W8A16 + MKL (before) against Rust W8A8 at
  1–12 threads.
- **Result:** **2.7× faster** per layer (45 against 123 ms): 1.5× from int8 arithmetic and 1.8× from using every core
  with work stealing (531 against 194 GOP/s).
- **Decision:** W8A8 prefill in Rust.

### `rust_layer_speed.py`: whole layers in Rust for prompts? (Chapter 11)

- **Setup:** Qwen-1.5B int8, 256- and 1,024-token prompts, three paths, interleaved, best of 3, on battery.
- **Result:**

| Path | 256 tokens | 1,024 tokens |
|---|---|---|
| W8A16 | 52 tok/s | 49 tok/s |
| W8A8, PyTorch glue | 86 | 77 |
| **W8A8, whole layers in Rust** | **112** | **90** |

- **Decision:** whole Rust layers for prompt chunks.

## C.3 Part IV: GGUF and 4-bit

### `gguf_weight_error.py`: how far are a GGUF file's weights from the original? (Chapter 12)

- **Setup:** every tensor of Qwen2.5-1.5B Q4_K_M unpacked and compared with the Hugging Face weights.
- **Result:**
  - Norms were off by a different factor per channel (×1.54, ×1.73, …) and the weights after them by 43%:
    **AWQ-style rescaling**.
  - With each norm folded into the next matrix, errors were 5–9%, normal for 4-bit.
- **Decision:** judge the file by the model's output, not weight by weight.

### `compare_llama_cpp.py`: does Ember compute the same thing as llama.cpp on the same file? (Chapters 12, 13, 15)

- **Setup:** llama.cpp (via `llama-cpp-python`, a reference only) and Ember on the same tokens and file, next-token
  distributions compared position by position, 512 tokens.
- **Result:**

| Comparison | KL | Same top token |
|---|---|---|
| 1.5B, Ember vs llama.cpp, 4-bit file | 0.028 | 94.3% |
| …imitating llama.cpp's rounding | 0.013 | 94.5% |
| **1.5B, both on float32 weights + float32 KV** | **0.00000** | **100%** |
| 3B | 0.025 | 95.5% |
| 7B | 0.0038 | 99.2% |
| 7B after the interleaved layout | 0.0036 | 98.6% |

- **Decision:** the remaining difference is llama.cpp's own extra rounding, so Ember's computation is exact.

### `gguf_to_f32.py`: a helper for the decisive test (Chapter 12)

- **What it does:** writes a copy of a GGUF file with every quantized tensor unpacked to float32 *by Ember's code*
  (7.1 GB for 1.5B, 26 s; deleted afterwards), so llama.cpp can run on exactly Ember's weights.

### `q4_decode_kernel.py`: how fast is decode with 4-bit weights? (Chapter 13)

- **Setup:** one decode token = all 197 weight matrices × one input row, Qwen2.5-1.5B.
- **Result:**

| Kernel | ms per token | GB/s |
|---|---|---|
| C++ int8, 2 threads | 82–86 | 18–19 |
| Rust 4-bit, unpacking to floats, 10 threads | 97–106 | 9–10 |
| **Rust 4-bit, integer W4A8, 6–10 threads** | **54** | **18.1** |

- **Decision:** never convert weights to floats; W4A8 integer dot products. 10 threads by default.

### `decode_speed.py`: whole Rust layers for decode? (Chapter 13)

- **Setup:** decode ms per token, Rust layers against the PyTorch path, alternating, Qwen2.5-1.5B, 64 tokens after a
  128-token prompt.
- **Result:** Q4_K_M **269 → 60 ms per token (16.7 tok/s, 4.5×)**; int8 108 → 104 ms (memory-bound either way). The
  PyTorch path was slow because OpenMP and Rust threads fought over the cores.
- **Decision:** every single-sequence forward pass uses the Rust layers when they qualify.

### `w4a8_prefill_speed.py`: why are 4-bit prompts slow? (Chapters 13, 15)

- **Setup:** one prompt-sized matmul (256 rows) on real weights, W4A8 against W8A8; later every matrix of a layer for
  1.5B, 3B and 7B (`--all --no-w8`).
- **Result:**
  - Decode kernel on prompts: 73–98 GMAC/s against W8A8's 205–324.
  - The blocked prompt kernel: 1.8× on whole prompts.
  - At 7B, the down projection slowed only ~20%, which rejected the cache hypothesis (Chapter 15).
- **Decision:** the blocked kernel (Chapter 13); look elsewhere than the cache (Chapter 15).

### `vs_llama_cpp_speed.py`: Ember against llama.cpp, fairly (Chapters 13–15)

- **Setup:** both engines (later three: Ember repacked, llama.cpp, Ember with the file layout) in one process,
  alternating, rotating which goes first, medians.
- **Result, final** (prompt 1,024 / decode tok/s):

| Model | Ember | llama.cpp |
|---|---|---|
| 1.5B | 89.4 / 16.4 | 73.5 / 17.0 |
| 3B | 46.0 / 9.4 | 37.0 / 9.0 |
| 7B | 20.7 / 3.9 | 15.7 / 4.2 |

- **Decision:** prompts 1.2–1.4× ahead; decode within noise.

### `q4k_x8_speed.py`: does the interleaved 8-row layout pay off? (Chapter 15)

- **Setup:** the x8 kernel against the Chapter 13 prompt kernel on real 7B layer-0 weights, m = 256 and 1,024,
  3 interleaved rounds.
- **Result:** **2.28–2.43×** (attn_q 125 → 303 GMAC/s; ffn_gate 131 → 313), over a pre-set bar of 1.3×.
- **Decision:** integrate it, with a layout exactly as compact as the file.

## C.4 Part V: serving many users

### `batched_decode.py`: does total speed grow with the number of users? (Chapter 17)

- **Setup:** B = 1, 2, 4, 8 users, each with its own 128-token prompt; 32 decode steps with all users in one forward
  pass per step, only those timed. llama.cpp gets the same work through its C API (one `llama_batch` per step, one
  sequence id per user, `n_seq_max = B`, as `llama-server -np B` does). `--unbatched` also times B separate one-user
  passes per step.
- **Result so far:** only a smoke run (2 steps, 1 round, laptop busy), **not a measurement**. 2 users: Ember batched
  3.3 tok/s total against 16.8 for 1 user; llama.cpp 20.9 → 36.2.
- **Decision:** the direction alone was clear: batching was 5× *slower* than one user, because 2+ users fell back to
  the per-layer Python path. All layers now run in Rust for several users. The real measurement, with a bar of at
  least 1.6× total at 2 users, is still to come.

## C.5 Part VI: onto the GPU

### `gpu/check_reference.py`: does the engine compute the same on a GPU, and how fast? (Chapter 18)

- **Setup:** runs on a rented NVIDIA L4 through `gpu/modal_app.py` (`modal run gpu/modal_app.py::check`), or locally
  on the CPU to test the script itself for free. Qwen2.5-1.5B-Instruct, a 75-token chat prompt; the reference is our
  CPU float32 model in the same container, and Hugging Face's own bf16 on the GPU is the yardstick for bf16. It
  checks greedy text (32 tokens), a batch of 4 against each alone, a shared 40-position start (copy-on-write), the
  attention kernel against the per-user path (4 users × 12 steps), and times decode for 1, 4 and 16 users (128-token
  prompt, 64 steps, best of 3) with the kernel on and off, and the kernel alone.
  Results are saved as `gpu/results/step55_*.json` and `step56_*.json`.
- **Results:**
  - GPU float32: KL 2e-10, same text.
  - bf16 at first KL 0.23 (scores of 1,676 rounded in bf16); after keeping scores in float32, KL 5.1e-3 and 97.3%
    top-1, the same as Hugging Face's bf16 (4.5e-3, 97.3%).
  - Kernel against the per-user path: float32 KL 3e-12; bf16 KL 3.4e-4.
  - Decode, 1 / 4 / 16 users: per-user path 25.7 / 47.1 / 62.1 tok/s; **kernel 33.1 / 126.8 / 463.9**.
  - Kernel alone: 243–256 GB/s with 16–64 users × 1,024 positions; 15–20 GB/s for one user (2 of 58 SMs busy).
- **Decision:**
  - scores in float32 for every dtype;
  - the kernel is on by default for decode on CUDA;
  - next: CUDA graphs (one user is launch-bound at a third of the ~97 tok/s ceiling), then the split over positions
    for long single conversations.
- **Cost:** ~2–2.5 minutes of L4 time per run, about $0.04.

Every later GPU step has its own check script, run with `modal run gpu/modal_app.py::<name>` (since
Chapter 24 with `gpu/ibox.sh run <name>`, on instabox). Each saves its results as `gpu/results/step<N>_*.json`, and each has its bars written in the build log before the run.

| Script | Question | Headline result | Chapter |
|---|---|---|---|
| `gpu/check_graphs.py` | do CUDA graphs give the same answers, and how much faster? | bit-identical to eager for 1–64 users; one user 33.6 → 65.3 tok/s | 19 |
| `gpu/profile_step.py` | where do one user's 15 ms go? (and the padding check) | matmuls 12.37 ms (84%), 1,078 small kernels 1.94 ms, idle 0.13; padding 3→4, 12→16, 40→64 users pass | 19 |
| `gpu/check_fused.py` | do the fused kernels match, and what do they save? | float32 ≤ 7.8e-5; kernels 1,220 → 261 per step; one user 73.4 tok/s | 19 |
| `gpu/check_gemv.py` | can our matrix-vector kernel beat cuBLAS? | slower alone on big matrices, faster in the step: 75.9 vs 73.4 tok/s | 19 |
| `gpu/check_q4.py` | 4-bit weights for one user: quality and speed | kernel at 73–98% of the bandwidth, 146.9 tok/s; plain rounding +11.8% perplexity (bar +8%: failed) | 20 |
| `gpu/check_q4_quality.py` | which quantizer? | weighted search +4.7% (passes); GPTQ +8.4% (overfits) | 20 |
| `gpu/check_q4mm.py` | 4-bit for several users with the tensor cores | 4 / 16 / 64 users at 0.77–0.81× bf16; a prompt 2.2× slower | 20 |
| `gpu/check_q4mm2.py` | was unpacking the cost? (profile, kernel v2) | v1's matmuls 78% of the step; v2 halves them; 4-bit beats bf16 up to 16 users | 20 |
| `gpu/check_q4b.py` | unpack once + cuBLAS; lm_head in 4 bits; the 4-bit file | crossover depends on L2 fit; lm_head +0.6% with calibration; file loads in 1.15 s, bit-identical | 20 |
| `gpu/check_q4c.py` | the per-matrix rule, and why prompts are slow | 4-bit ≥ bf16 for 1–64 users (174.3 tok/s for one); prompts 29.5 ms idle (launches) | 20 |
| `gpu/check_prompts.py` | prompts as rows through the fused, graph-recorded step | 512 tokens bf16 55.4 → 35.9 ms, kernels 1,950 → 322, idle 16.9 → 2.5 ms; 16 users + a new chunk 351 → 34 ms | 21 |
| `gpu/check_attention.py` | attention split over positions; the tiled prompt kernel and its tile sweep | one user after 8,192 positions: 4-bit 43.5 → 143.9 tok/s; 16 rows × 64 keys × 8 warps 1.8× faster, with 4 warps 29× slower | 21 |
| `gpu/scoreboard.py` | Ember against vLLM on the same L4, through HTTP (S1–S3) | first run: one user within 8%, 128 users 7–9× behind; after Steps 71–75 bf16 at 98% / 93% / 88% / 80% (1 / 8 / 32 / 128 users) | 21 |
| `gpu/check_q4_batch.py` | 4-bit at 16–256 rows: our kernel (two tile sets) vs unpack + cuBLAS vs bf16, timed as graph replays | at 128 rows lm_head 4,130 → 2,817 µs (bf16 2,244); unpacking loses on big matrices; small ones' first numbers were launch time | 21 |
| `experiments/host_overhead.py` (laptop) | what Ember's own Python adds per step, with the model replaced by a 10 ms sleep | 32 users: 2.3 ms engine alone, 5.2 ms through the server (the GIL), 3.3 ms with one hand-off per step | 21 |
| `gpu/check_q4_batch.py` (second try) | split-K and the int-to-float bit trick for 4-bit at 16–256 rows | w_down at 16 rows 91 → 46 µs; the bit trick alone and "scale after the dot" slower everywhere | 22 |
| `gpu/check_small.py` | a thin matmul for 2–16 rows vs cuBLAS; the decode step per user count | 8 users 13.13 → 12.83 ms; the GPU step already faster than vLLM's time per token | 22 |
| `gpu/diag128.py` + `modal_app.py::diag128` | why later 128-user runs were slower, with vLLM as the control | vLLM slowed down the same way: the test client's reused connections | 22 |
| `modal_app.py::ab80` | async scheduling on vs off; per-step traces; the switch interval; PyTorch's sync debug mode | the GIL guess was wrong; sync debug found `mask[rows, cols] = True`; fixed, +9–10% at every load | 22 |
| `gpu/scoreboard.py`, real-code test | Ember's own source as 6,000-token contexts, 32 users | 350 → 797 tok/s after holding requests for a shared prefix (vLLM 985) | 22 |
| `modal_app.py::sglang_score` | SGLang through the same tests | best on real code (1,060 tok/s); 2,656 tok/s at 128 users with its defaults | 22 |
| `gpu/check_marlin.py` + `modal_app.py::marlin82` | our CUDA 4-bit kernel per matrix, 16–256 rows, every configuration, against bf16 and the path before | big matrices 1.7–2.6× faster at 32–64 rows; loses at 256 rows; the timed choice keeps the faster path | 23 |
| `modal_app.py::ab80` (`nomarlin`) | 4-bit S3 with our kernel on vs off | 32 users 2,272 → 3,265 tok/s, 128 users 3,241 → 3,782 | 23 |
| `gpu/check_long.py` + `modal_app.py::long83` | decode attention for long shared contexts (splits × blocks per step × warps); the real-code prompt steps, profiled; the prompt kernel's tiles and loop | real-code shape 352 → 128 µs per layer; attention 41% of the last prompt step; the pipelined `for` loop slower everywhere | 23 |
| `gpu/scoreboard.py` (Step 83) | Ember with Steps 82–83 against vLLM | real code bf16 1,036 vs 996, 4-bit 1,315 vs 1,299 tok/s; 4-bit 32 users 3,155 vs 3,431 | 23 |
| `gpu/check_start.py` | a server's start from empty caches: bf16, 4-bit compiled at start, 4-bit prebuilt | 30.1 / 119.2 / 34.1 s | 24 |
| `gpu/ibox_volume.sh`, `gpu/first_token.py` | a fresh machine to its first token, from scratch and from a shared Volume | 463.9 → 111.8 s | 24 |
| `gpu/profile86.py`, `gpu/check_l2.py` | why 4-bit is no faster than bf16 at 128 users; kernels timed in and out of the L2 cache | unpack + cuBLAS on `down`: 87 µs repeated, 227 µs out of cache | 24 |
| `gpu/tune_step.py` | kernel choices timed by replaying the real decode step | 128 users 19.88 → 18.24 ms; after Step 89's kernel 17.15 → 15.61 ms | 24 |
| `gpu/round86c.py`, `gpu/loop86c.py`, `gpu/sample86c.py` | where a 128-user step goes, on the GPU's own clock | GPU idle 0.015 ms; sampling 5.0 ms, 4.15 of it the repetition penalty; now 0.75 | 24 |
| `gpu/prefill87.py` | FlashAttention-2's ideas in the prompt kernel, one at a time and together | 8.19 → 5.31 ms per layer; 31 → 49 TFLOPS | 24 |
| `gpu/round86c.py` (Step 88) | fused sampling, group sums, a cap on prompt tokens per step | ~4,360 → ~4,630 tok/s; the cap: longest pause ~480 → ~160–210 ms for ~4% throughput | 24 |
| `gpu/check_marlin89.py` | the 4-bit kernel with scales folded in, 8-warp tiles, loading ahead | lm_head at 128 rows 2,206 → 1,323 µs | 24 |
| `gpu/scoreboard.py` (Step 89) | Ember with Steps 84–89 against vLLM | bf16 128 users 4,379 vs 4,226; 4-bit 5,115 vs 5,216 tok/s | 24 |
| `gpu/sleep90.py` | the link's speed, memory exchanged behind the same address, what a model holds, vLLM's sleep mode | 12.3 GB/s; same address works, 1–3 ms; three 4-bit layouts; vLLM wakes in 0.22 s | 25 |
| `gpu/sleep91.py`, `gpu/sleep92.py` | weights, then conversations, through a sleep | 1.5B 4-bit 141 ms (vLLM 233); 8,000-token chat 170 ms (vLLM 784) | 25 |
| `gpu/spill93b.py`, `gpu/serve93c.py` | what sleep mode costs a server that never sleeps | −4.9% → 0.0% at 128 users | 25 |
| `gpu/pool94.py`, `gpu/serve94.py` | switching models, two busy models with room for one | switch 163 ms; −8% total speed | 25 |
| `experiments/cpu_sleep.py`, `gpu/sleep95.py` | sleep on a CPU; deep sleep on the GPU | laptop 246–292 ms; deep sleep 211–215 ms from the page cache, seconds from a cold disk | 25 |
| `gpu/wake95b.py` | the 7B's wake, and memory pieces of 64, 128 and 256 MB | 7B 527–530 ms (vLLM 708); 256 MB pieces win back 13–15 ms | 25 |
| `gpu/sleepboard.py` | S4–S7 against vLLM and Ollama | §25.7 | 25 |
| `gpu/leak99.py`, `gpu/streams99.py` | what stays on the GPU when a model is unloaded | one new GPU stream per recording, ~20 MB each, 32 of them; with one shared stream 0 MB after 11 unloads | 26 |
| `gpu/layouts100.py` | can one 4-bit layout serve every step? | yes: the CUDA kernel's, with split-K for few rows and one kernel that unpacks for the largest prompts | 26 |
| `gpu/round100.py` | rounding error of one product per kernel | scales after the product 0.17%, unpacked to bf16 0.21%, scales folded in 0.45% | 26 |
| `gpu/ab100.py`, `gpu/one101.py` | three layouts against one; one kernel that adds the parts, on and off | 7B 18.5 → 9.6 GB and 36.1 → 51.6 tok/s; the single sum 0.13 ms per step | 26 |
| `gpu/run102.sh` | the three large models on 72 GB of RAM, vLLM's sleep mode included | busy p95 3.2 s (vLLM 16.9); 32 users level | 26 |
| `gpu/ask104.py` | does the whole gpt-oss-20b give sensible answers? | 20 of 20 questions with known answers | 27 |
| `gpu/compile_check.py` (laptop) | do the Triton kernels compile for an L4? | finds mistakes and too much shared memory without a GPU | 27 |
| `gpu/speed104.py` | where gpt-oss's step goes; block sizes on real data | 32 users 93 → 55 ms per step | 27 |
| `gpu/parts105.py` | the expert kernel with one part taken out at a time | 9.87 ms; without unpacking 6.57, without reading weights 8.88 | 27 |
| `gpu/board105.py` | gpt-oss-20b against vLLM over HTTP | first 484 vs 655 tok/s for 32 users; with the CUDA kernel 680 vs 665 | 27 |
| `gpu/sweep106.py`, `gpu/tune106.py` | the CUDA kernel's configurations, one layer repeated and all layers in turn | one token: 0.17 ms repeated, 0.24 in turn (the old kernel 0.217) | 27 |
| `gpu/profile106.py` | the GPU kernels of one step, by time | sorting 22 → 2 ms per 1,024-token prompt; everything else slower at the 72 W limit | 27 |
| `gpu/spec108.py` | copying and a draft model for 1 to 32 users | 7B code, one user 52 → 160 tok/s; edit 51 → 310; the 1.5B loses up to 3.6% with 32 users | 28 |
| Steps 109, 110 | EAGLE-3 and P-EAGLE heads for gpt-oss-20b; what can be on by default | EAGLE-3 faster in all 15 cases (+17% to +161%); copying costs 2.1% at worst | 28 |
| `benchmarks/speculation.py` (Step 111) | Ember and vLLM, each with its own guessing | §28.5 | 28 |
| `gpu/warm111.py` | why the first 32 users wait | kernels timed for a step size the warm-up missed: 18.5 → 0.27 s for the slowest step | 28 |
| `gpu/docker_gpu.sh` (Step 117b) | the GPU image on an RTX 4090 | works; 534 tok/s for one user (1.5B, 4 bits), 10,599 for 32 | 29 |
| `gpu/agent120/run.py` | OpenCode's three tasks | gpt-oss-20b 3 of 3 (86,208 tokens sent, 7,644 read while fixing) | 29 |
| `gpu/check124.py` | Qwen3.5-0.8B on the GPU against the CPU | largest difference 1.0 × 10⁻⁴; 4 bits cost 7.7% perplexity | 30 |
| `gpu/session124.sh` | Qwen3.6-27B and Qwen3.5-9B: coding tasks, and speed beside llama.cpp | 3 of 3 each; writing 8–18% slower, reading 12–19% faster | 30 |

## C.6 Throwaway measurements (not in the repository)

These were short scripts in a scratch folder, run once for a specific question. Their results are in the build log
and the chapters:

| Measurement | Question | Result | Chapter |
|---|---|---|---|
| clock sampler (`scaling_cur_freq` every 10 ms) | why did a faster kernel make decode slower? | 920 MHz against 1,360–1,920 MHz: the CPU lowered the clock | 14 |
| decode step breakdowns (timing wrappers) | where does a 3B decode step go? | matmuls 87 ms, lm_head 12.9, Python ~6, attention 4, SiLU 1.8; later 5.4 ms of call overhead | 13, 14 |
| `prompt_profile.py` | where does a 7B prompt go? | matmuls 94%; 27% slower from heat alone on an immediate re-run | 15 |
| `m_sweep.py` | do 1,024 input rows overflow L2? | no trend from 128 to 1,024 rows | 15 |
| `x8_decode.py` | is the x8 layout fast enough for decode? | 0.95–0.96× first (5.6% more bytes), 1.03–1.04× once compact | 15 |
| `docker_ab.py` | does the portable Docker build cost speed? | 84.3 / 17.5 tok/s against 85.4 / 17.2 native: no | 16 |
| group-size switch | how coarse can input scales be? | group 128: +0.38%; group 256: +1.07% | 13 |
| group-128 kernel A/B | is the group-128 prompt kernel worth +0.44% perplexity? | 1.11–1.17×, under the 1.3× bar: dropped | 13 |
| bf16 diagnosis on Qwen2.5-0.5B (CPU) | why is bf16 50× worse than Hugging Face's? | scores up to 1,676; float32 scores: KL 0.017 → 0.007 (HF 0.004) | 18 |
| float32 kernel error vs score scale (GPU) | is the kernel's 1.1e-5 a bug? | 7e-7 / 4.7e-6 / 1.1e-5 at ×1 / ×4 / ×8; exact exp changed nothing: rounding, not a bug | 18 |
| Markdown render timing (this site) | why do chapters open slowly after a pause? | first chapter in a fresh process 3.3 s (Shiki start-up), then 15–45 ms each: now rendered at build time | B.21 (the site) |
| `OMP_WAIT_POLICY=PASSIVE` | are PyTorch's spinning threads stealing cores? | 4-bit PyTorch path 269 → 125 ms, but int8 110 → 173 ms: not a default | 13 |
