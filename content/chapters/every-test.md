---
title: Every test
summary: Every automated test in Ember - what each one checks, against what reference, with what threshold, and which chapter it comes from - plus how to run them and the testing principles behind them.
---

Ember has **51 Python test files with 229 tests** and **15 Rust unit tests**. This appendix lists all of them: what
each checks, against what reference, and with what threshold. The thresholds are the interesting part. Each one says
how close "correct" has to be, and the chapters explain why.

## B.1 How to run them

```bash
# Python suites, one file at a time
python -m pytest -q tests/kv/test_prefix_cache.py

# Rust unit tests
cd rust && cargo test --release
```

Since Step 121 the files lie in the same folders as the code they test: `tests/kv/`, `tests/gpu/`, `tests/server/` and so on. The tables below give the file's name only.

Tests that need a model that isn't downloaded, the Rust module (`pip install ./rust`) or a CPU with AVX-VNNI **skip
themselves** with a message rather than fail. Most run on SmolLM2-135M so they finish in seconds to a minute; a few
use Qwen2.5-0.5B/1.5B or a GGUF file when present.

GPU tests (Chapters 18–20) run on a rented GPU with `modal run gpu/modal_app.py::tests` (unit tests only) or
`::check` (the model checks too, ~2.5 min). Without a GPU, every GPU test runs the same kernels in Triton's
interpreter on the CPU, except for bf16 comparisons, which the interpreter gets wrong. On a GPU the tests use one fixed
kernel configuration (`EMBER_AUTOTUNE=0`): autotuning every shape once made a test run hit Modal's 20-minute limit
(Chapter 20).

## B.2 The principles

Four ideas run through every test below.

1. **Compare against a reference, not against expectations.** Hugging Face `transformers` for the model,
   llama.cpp's own reader and decoders for GGUF, a scalar implementation for every SIMD kernel, the C++ kernel for the
   Rust port.
2. **Exact where the math is exact; distributions where it isn't.**
   - Same operations in the same order → **bit-identical** (GGUF decoding, float16 conversion).
   - Same math in a different order → **float tolerance** (1e-5 relative, say).
   - Rounding inside (W8A8, W4A8) → compare **next-token distributions** (KL, top-1 agreement), because rounding is
     discontinuous and a last-bit difference can flip it (Chapter 11).
3. **Make sure the test can fail.** Several kernel tests were checked by planting a bug (a wrong lane order, a wrong
   nibble) and confirming the test caught it (Chapters 14 and 15).
4. **Losslessness is tested as equality.** Features that must not change the output (prefix caching, batching,
   speculative decoding, the KV cache) must give *identical* greedy text or logits to within float precision, not
   "similar".

## B.3 The model against Hugging Face: `test_correctness.py`

| Test | Checks | Threshold | Chapter |
|---|---|---|---|
| `test_logits_match_reference` | Ember's logits against Hugging Face on the same prompt, float32 | max \|diff\| < 1e-2, top-1 agreement 100% | 2 |
| `test_kv_cache_matches_full_pass` | one pass over the prompt against two halves through the KV cache | max diff < 1e-3 | 2 |
| `test_int8_close_to_float32` | int8 (W8A16) against float32 on 512 tokens of real text; decode path (via KV cache) against prefill path | top-1 ≥ 93%, KL < 0.01, decode-vs-prefill diff < 1e-2 | 6 |

The int8 test uses 512 tokens, not a short prompt. On 12 tokens, a single near-tie flipping its top choice swung the
percentage a lot, so the measurement was meaningless (Chapter 6).

## B.4 Prefix caching: `test_prefix_cache.py`

| Test | Checks | Chapter |
|---|---|---|
| `test_multi_turn_chat_matches_no_cache` | a multi-turn chat gives identical text with and without the cache, and reuses everything the previous turn cached | 7, 17 |
| `test_logits_identical_with_reuse` | logits after reusing a cached prefix equal a fresh pass (< 1e-3) | 7 |
| `test_branches_share_system_prompt_without_clobbering` | two conversations sharing a system prompt each reuse exactly the shared part, without overwriting each other (since Chapter 17: a partial match of a block, then copy-on-write) | 7, 17 |
| `test_cancelled_generation_leaves_valid_entry` | a cancelled generation leaves cached tokens that are still valid to reuse | 7 |
| `test_eviction_respects_budget` | unused cached blocks never exceed the budget, and the newest document stays fully cached | 7, 17 |
| `test_walk_stops_exactly_where_prompts_differ` | a prompt differing from a cached one at position 40 reuses exactly 40 (2 blocks by fingerprint + 8 positions), same logits (< 1e-3) | 17 |
| `test_running_requests_share_blocks` | a request arriving while another with the same 40-token start runs reuses 32 tokens from **the same physical blocks**, with unchanged text | 17 |

Since Chapter 17 the cache is made of fingerprinted KV blocks. The first five tests were adapted to it and give exactly
the same reuse numbers as before (33 and 62 tokens on turns 2 and 3, 10 and 34 for the branches, 41 after a cancel).

## B.5 Continuous batching: `test_batching.py`

| Test | Checks | Chapter |
|---|---|---|
| `test_batched_greedy_matches_sequential` | 4 requests run together give the same greedy text as each run alone, for float32 and int8, arriving together or staggered | 8 |
| `test_more_requests_than_slots` | 4 requests with `max_batch=2` all finish and the engine ends idle | 8 |
| `test_cancel_one_of_many` | cancelling one request mid-generation stops only that one | 8 |

The batching test pins prompt processing to exact W8A16 math. With W8A8, a prompt alone runs in the Rust layers and in a
mixed batch through PyTorch, and a last-bit difference can flip an int8 rounding (Chapter 11's batch-invariance
lesson). This test is about the scheduler, so the math is kept exact.

## B.6 Speculative decoding: `test_speculative_math.py` and `test_speculative.py`

| Test | Checks | Chapter |
|---|---|---|
| `test_output_distribution_equals_target` | over many samples on small random distributions, the accept/reject rule's output frequencies equal the target's: error < 0.006 (~3× the sampling noise), acceptance rate within 0.01 of theory | 9 |
| `test_point_mass_drafter_is_lossless` | the same for n-gram drafts, which have no distribution (a point mass on the guess): error < 0.006 | 9 |
| `test_greedy_reduces_to_exact_match` | with greedy sampling, acceptance is exact token match, plus the bonus token when all are accepted | 9 |
| `test_ngram_propose` | the n-gram drafter proposes what followed the last repeat, and nothing without one | 9 |
| `test_expected_tokens` | the expected-tokens-per-round formula: 1 at α = 0, k + 1 at α = 1, 1.75 at α = 0.5, k = 2, and against simulation | 9 |
| `test_acceptance_estimate_tracks_rate` | the running acceptance estimate follows a changing true rate | 9 |
| `test_choose_k_follows_costs` | the adaptive policy guesses a lot on code-like text, nothing on chat-like text with a model drafter, and follows measured costs | 9 |
| `test_greedy_is_lossless` (`test_speculative.py`) | greedy text with speculation equals greedy text without it, inside the real engine | 9 |
| `test_max_tokens_and_stop_respected` | speculation never overshoots `max_tokens` or runs past a stop condition | 9 |

## B.7 The Rust kernels: `test_rust_kernels.py`

| Test | Checks | Threshold | Chapter |
|---|---|---|---|
| `test_decode_kernel_matches_cpp` | Rust int8 decode kernel against the C++ kernel (same math, different summation order) | relative < 1e-5 | 10 |
| `test_w8a8_matches_simulation` | W8A8 kernel against a float simulation of "round activations to int8 per group, multiply by int8 weights" | relative < 1e-5 | 11 |
| `test_int8linear_w8a8_path` | the `Int8Linear` layer's W8A8 path against the reference, and its small-batch path against the C++ op | allclose 1e-4 | 11 |
| `test_model_w8a8_prefill` | W8A8 through the whole model, both PyTorch glue + Rust matmuls and whole Rust layers, each against exact W8A16 | KL < 0.05, top-1 > 90% | 11 |
| `test_rust_decode_matches_pytorch` | decode steps through whole Rust layers against the PyTorch path (W8A16 is continuous, so this is tight) | relative < 1e-4, same top tokens | 13 |
| `test_rust_batch_decode_matches_alone` | 5 users at different positions decoding in one Rust call against each alone, and against the PyTorch batched path; one cache passed twice is refused | relative < 1e-4 (measured 6.3e-7 and 1.6e-6) | 17 |
| `test_forward_layer_rejects_bad_shapes` | the Rust layer refuses wrong shapes with an error instead of reading out of bounds | — | 11 |
| `test_fallback_without_int8` | asking for W8A8 prompts on a float32 model (no int8 weights) warns and uses W8A16 instead | — | 11 |

## B.8 GGUF: `test_gguf.py`, `test_ggml_quants.py`, `test_gguf_model.py`

| Test | Checks | Threshold | Chapter |
|---|---|---|---|
| `test_type_sizes_match_llama_cpp` | Ember's table of 15 formats: same block sizes, bytes per block and names as llama.cpp's | equal | 12 |
| (per file) reader check | every metadata key and value, tensor name, shape, type, offset and **data byte** against llama.cpp's reader | equal | 12 |
| `test_split_model_reads_like_one_file` | llama.cpp's own writer splits a tiny model into 3 parts; it must read back exactly like the unsplit file. Opening part 2, or a set with a part missing, gives a clear error | equal | 12 |
| `test_formats_bit_exact` | Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K, Q6_K decoded from **random bytes** against llama.cpp's reference | bit-identical | 12 |
| `test_float_formats` | F32, F16, BF16 | bit-identical | 12 |
| `test_rust_unpacking_bit_exact` | Rust's unpacking against the Python decoder (= llama.cpp), on random blocks and every quantized tensor of real files | bit-identical | 13 |
| `test_rust_quant_linear` | Rust 4-bit matmul against a float64 matmul of the unpacked weights | relative < 1e-5 | 13 |
| `test_tokenizer_identical` | the tokenizer rebuilt from GGUF against Hugging Face's on real text, emoji, Japanese, code and special tokens; same chat template output | identical IDs | 12 |
| `test_config_matches` | config from GGUF metadata against `config.json` | equal (floats within 1e-9) | 12 |
| `test_packed_model_predicts_like_original` | the packed 4-bit model against the original float model on real text | KL < 0.3, top-1 > 75% (a wrong bit anywhere gives KL ≫ 1) | 13 |
| `test_rust_layers_match_pytorch` | packed weights in whole Rust layers against the PyTorch path, prompt and decode | KL < 0.02, top-1 > 95% | 13 |
| `test_rust_batch_matches_alone` | 3 decoding users in one call against each alone; then a 40-token prompt chunk with 2 decoding users | decode: **bit-identical**; mixed: prompt user bit-identical, others KL < 1e-3 (measured ≤ 1.8e-4) | 17 |

The last threshold comes from the **nudge test** (Chapter 13): nudging the PyTorch path's own input by 1e-6 moves it by
KL ~0.003–0.006, so the two paths can't be expected to agree more closely than that.

## B.9 The paged KV cache: `test_paged_kv.py`

| Test | Checks | Chapter |
|---|---|---|
| `test_blocks_come_back` | an empty cache takes no blocks; 3 caches of 37/57/77 positions hold exactly 12 blocks, and all come back when dropped | 17 |
| `test_copy_on_write` | B shares A's first 20 positions and writes different tokens: A's keys unchanged, only the written block copied, B's logits bit-identical to unshared blocks computed the same way | 17 |
| `test_tiny_pool_admission` | a 9-block pool and 4 requests of ≤ 4 blocks: at most 2 run at once, all give the same text as alone, all blocks free after | 17 |
| `test_oversized_request_refused` | a request bigger than the whole pool is refused at submit with a message naming `--kv-cache-mb` | 17 |

## B.10 The GPU attention kernel: `test_gpu_attention.py`

The kernel (`engine/gpu_attention.py`) and PyTorch's float32 version are both measured against the **exact** answer:
the same inputs in float64. One head's queries are scaled ×8 to mimic Qwen2.5's large attention scores, and each
user's blocks are scattered at random through the pool.

| Test | Checks | Threshold | Chapter |
|---|---|---|---|
| `test_error_grows_with_score_size` | 1,000 + 3 + 257 positions with the big head at ×1 and ×4 | float32: 2e-6 × score scale | 18 |
| `test_lengths_float32` | lengths 1, 15, 16, 17, 100 (around the 16-position block edge), 12/2 heads | as above (×8: 1.6e-5) | 18 |
| `test_long_and_mixed_float32` | 1,000, 3 and 257 positions in one batch | as above | 18 |
| `test_other_head_counts` | 14/2 heads (G = 7, padded to 16) and 16/16 (no GQA) | as above | 18 |
| `test_float16` | the 16-bit branch (16-bit products, float32 softmax), 1–1,000 positions | 1e-2 | 18 |
| `test_bfloat16` | the same in bf16, **GPU only** (Triton's interpreter computes bf16 `tl.dot` wrongly) | 1e-2 (measured 7.8e-3: one bf16 step) | 18 |
| `test_rejects_bad_input` | 64-bit tables or lengths, mismatched head size: refused | | 18 |
| `test_model_decode_matches_reference_path` | in the model (SmolLM2-135M), 3 users × 12 decode steps across block edges, kernel vs the per-user PyTorch path | logits < 1e-3, same tokens (measured 2.5e-5) | 18 |

The float32 threshold records a finding. On the GPU the kernel's error grows with the size of the scores (7e-7, 4.7e-6
and 1.1e-5 at ×1, ×4 and ×8): rounding in long sums, not a bug. Two earlier, fixed thresholds missed (Chapter 18,
§18.7).

The model-level GPU checks live in `gpu/check_reference.py` (Appendix C).

## B.11 The GPU decode step and 4-bit weights (Chapters 19 and 20)

Every kernel is checked against PyTorch or float64 on the same inputs, and every model-level test against the slower
path the kernel replaces. All of them run on the laptop through Triton's interpreter (float32) and on the L4 (float32
and bf16).

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_cuda_graphs.py` | `test_graph_path_matches` | the static-buffer graph step vs the eager kernel path vs per-user PyTorch, 1/3/5 users (padded to 1/4/8), across a block edge, with copy-on-write | same tokens, logits ≤ 1e-3 (measured ≤ 5.5e-5; on the L4 bit-identical) | 19 |
| | `test_sizes` | batch sizes round up to the recorded graphs (3 → 4, 17 → 32); since Chapter 21 up to 128 sequences per graph, 129 has none | exact | 19, 21 |
| `test_fused_ops.py` | `test_add_rms_norm`, `test_rope_kv_write`, `test_silu_mul` | each fused kernel against its PyTorch ops; KV writes land in the right block and slot and nothing else changes | float32 ≤ 1e-5 × scale; bf16 ≤ 1 step on < 1% of values (measured: bit-identical) | 19 |
| | `test_model_fused_step` | fused step vs the unfused graph step vs per-user PyTorch, 1/3/5 users | same tokens, ≤ 1e-3 | 19 |
| `test_gemv.py` | `test_matches_cublas` | our matrix-vector kernel vs float64, 9 shapes incl. lm_head and odd K, with and without bias | float32 ≤ 1e-5; bf16 ≤ 1.5× cuBLAS's error | 19 |
| | `test_rejects_bad_input`, `test_model_step` | bad shapes and dtypes refused; one user's step with and without the kernel | same tokens, ≤ 1e-3 | 19 |
| `test_q4.py` | `test_format` | groups of 32/64/128: q in 0..15, every weight within half a step, a constant group exact, even k in the low nibble | half a step + fp16 rounding | 20 |
| | `test_kernel`, `test_model_step` | the one-user 4-bit kernel vs float64 on the dequantized weights; the 4-bit graph step vs PyTorch on the same weights | as `test_gemv.py` | 20 |
| `test_q4_matmul.py` | `test_kernel` | the tensor-core kernel for 2, 3, 16, 64, 300 rows, groups 16/32/128, with bias | float32 ≤ 1e-5 relative; bf16 ≤ 1.5× cuBLAS | 20 |
| | `test_model` | a 300-token prompt and 3 users' decode steps in 4 bits vs PyTorch on the dequantized weights | same tokens, ≤ 1e-3 | 20 |
| `test_quantize4.py` | `test_methods` | the quantizers on a synthetic matrix with uneven inputs: search ≤ plain rounding in weight error; every calibrated method ≤ plain rounding in output error, GPTQ ≥ 20% better | the stated order | 20 |
| `test_q4_file.py` | `test_unpack` | unpacking to bf16 vs the reference dequantization | float32 ≤ 1e-6 relative; bf16 one step, ≥ 99% identical | 20 |
| | `test_many_rows` | the per-matrix rule (unpack from 32 rows if the matrix fits in the L2, else from 256) and both paths vs float64 | ≤ 1e-5 relative | 20 |
| | `test_lm_head` | `to_4bit(lm_head=True)`: lm_head becomes 4-bit, the tied embedding is untouched | logits ≤ 1e-3 vs the dequantized copy | 20 |
| | `test_file` | quantize → save → load: bit-identical q, scales, minimums and logits; a file for another model is refused | exact | 20 |

`test_quantize4.py` checks an order, not a number. On real text, GPTQ overfit its calibration data (Chapter 20), so
the test only says each calibrated method beats plain rounding on the inputs it was calibrated on.

## B.12 Serving many users on the GPU (Chapter 21)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_prompt_rows.py` | `test_rows_match_reference` | prompts and mixed batches as rows vs the old prompt path, 7 cases: two chunks, a shared prefix (copy-on-write), a chunk with 2 decoding users, all rows' logits, 70 rows padded to the 128-row graph, a tiled 130-row prompt, a 300-position conversation; eager and graph | same tokens, logits ≤ 1e-3 (measured ≤ 5.3e-5) | 21 |
| `test_gpu_attention.py` | `test_splits` | attention split over positions into 1, 2, 4 and 16 parts (empty parts included), lengths 1–3,000, vs float64 | float32 2e-6 × score scale; bf16 one step relative | 21 |
| | `test_prefill_tiled` | the tiled prompt kernel, every tile shape in use (8 × 16, 8 × 64, 16 × 32, 16 × 64), 1–300 rows, two sequences, GQA 6:1 and 7:1 | as above | 21 |
| `test_batch_sampler.py` | `test_distributions_match` | the batched distributions vs the per-user sampler, row by row, mixed settings (greedy, penalty, temperature, top-k/top-p/min-p) | ≤ 1e-6 (measured 0; 6e-8 on the top-k-only path) | 21 |
| | `test_greedy_tokens_and_valid_draws`, `test_seeded_rows_reproducible` | greedy tokens identical; every drawn token has probability > 0; seeded rows give the per-user sampler's tokens | exact | 21 |
| | `test_seen_tokens_incremental`, `test_engine_matches_per_sequence_sampler` | the repetition-penalty mask kept on the device, updated step by step; 4 requests through the engine = model + per-user sampler alone, token for token | exact | 21 |
| `test_cuda_graphs.py` | `test_fill_decode` | the fast decode-only input fill writes exactly the bytes of the general one, 1/3/40/128 users | exact | 21 |
| `test_autotune_cache.py` | `test_round_trip`, `test_table` | tuning choices and the timed 4-bit choices survive a restart; another GPU's section is kept apart; a choice past the end of the settings list is ignored | exact | 21 |
| `test_threads.py` | `test_quota`, `test_v1`, `test_detect` | the thread count respects a container's CPU quota (cgroup v2 and v1, fake files) and the CPU affinity | exact | 21 |
| `test_q4_file.py` | `test_default_path` | the 4-bit file goes in `ember/` (so vLLM doesn't load it); the old name still loads | exact | 21 |

The bf16 bars in `test_gpu_attention.py` are relative since Chapter 21: an error of one bf16 step for a value between
2 and 4 (2⁻⁶) failed a flat bar of 1e-2, although the kernel was right.

## B.13 Closing the gap on the GPU (Chapter 22)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_small_gemm.py` | `test_kernel` | the thin matmul for 2–16 rows (`gemm_small`) vs float64 | float32 ≤ 1e-5 relative; bf16 ≤ 1.5× the reference's own error | 22 |
| | `test_model` | decode steps of 3 and 5 users with it on vs off | float32: same tokens, ≤ 1e-3 (measured 3.1e-5 / 4.8e-5) | 22 |
| `test_q4_matmul.py` | `test_kernel`, `test_model` | now also the split-K 4-bit kernel (SPLIT 2) for float32 and fp16, groups 16/32/64, with and without bias | as before | 22 |
| `test_autotune_cache.py` | `test_defaults` | tuning choices shipped per GPU fill keys the user's own cache lacks; the user's own choices win; `EMBER_AUTOTUNE_DEFAULTS=0` ignores them | exact | 22 |
| `test_async.py` | `test_async_matches_sync` | async scheduling on vs off, 11 cases: greedy, sampled, mixed `max_tokens`, repetition penalty, stop strings, `ignore_eos`, arrivals at once and staggered | identical text and finish reasons (the GPU run in float32) | 22 |
| `test_q4_tinygemm.py` | `test_matrices` | tinygemm's pre-shuffled int4 layout vs the dequantised matrix in float64, every Qwen2.5-1.5B shape | ≤ 2.5× our kernel's error and < 1e-2 of max \|y\| (measured ~1.6×: its bf16 scales) | 22 |
| | `test_model` | SmolLM in 4 bits, 32 users × 8 tokens, tinygemm on vs off | logits diff < 1.0, ≥ 75% same tokens | 22 |
| `test_prefix_cache.py` | `test_admission_waits_for_shared_prefix` | three requests arrive together, two sharing 600 tokens: the second waits while the first reads them, then reuses them; the third (unrelated) is admitted at once; texts as when run alone | reuse ≥ 576 with the wait (measured 592), 0 without | 22 |

## B.14 Our own CUDA kernel, and long contexts (Chapter 23)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_q4_marlin.py` | `test_layout` | the shuffled weights decoded back with a map written from the PTX manual's fragment table (not by inverting the shuffle) | exact; a planted swap of a register's two halves fails | 23 |
| | `test_emulated_kernel` | a NumPy model of every thread (bit-trick unpacking, `mma`, scale after the dot), every configuration, split 1 and 2, against a plain matmul | float32 ≤ 1e-5 relative | 23 |
| | `test_gpu_matrices` | the CUDA kernel vs the dequantised matrix in float64: 7 Qwen shapes, 1–257 rows, with and without bias, every configuration and split | ≤ the unpack path's error and < 5e-3 of max \|y\| (measured 2.6–3.5e-3) | 23 |
| | `test_gpu_model` | SmolLM in 4 bits, 128 sequences, kernel on vs off, each against a float32 run of the same weights; graph vs eager | mean \|logit diff\| ≤ 1.1× off's (0.1289 vs 0.1312), same top token ≥ off's − 2%; graph = eager (0.000); the kernel must have run | 23 |
| `test_gpu_attention.py` | `test_splits` | decode attention now also with 2 and 4 KV blocks per loop step (NB) | as before | 23 |
| `test_q4_tinygemm.py` | `test_model` | each mode now records its own CUDA graph | as before | 23 |

## B.15 The rest of the decode step (Chapter 24)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_batch_sampler.py` | `test_penalty_kernel_exact` | the repetition penalty as one Triton kernel vs PyTorch's arithmetic, float32 and bf16, at the real vocabulary size (GPU only) | bit-identical | 24 |
| | `test_fused_greedy_same_tokens` | penalty and greedy choice in one kernel, straight from the bf16 output, ties included (GPU only) | the same tokens as `torch.argmax` | 24 |
| `test_fused_ops.py` | `test_group_sums` | the 4-bit kernel's sums of 32 inputs vs PyTorch in float32 | ≤ 1e-5 | 24 |
| `test_gpu_attention.py` | `test_prefill_fa2_switches` | the prompt kernel with packed slots, unmasked tiles and exp2, each alone and all together, float32 and bf16, three head layouts, vs float64 | the same bars as the kernel before | 24 |
| `test_q4_marlin.py` | `test_gpu_matrices` | now also the configurations that fold the scale into bf16 weights | < 1e-2 of max \|y\| for those (measured ~5.5e-3), 5e-3 for the rest | 24 |

## B.16 Models that sleep (Chapter 25)

These run on the laptop and on the L4. "Same text" means greedy replies, token for token.

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_sleep.py` | `test_arena` | memory taken away from behind an address range and given back | same addresses | 25 |
| | `test_shuffle_kernel` | the one-pass kernel that rebuilds the CUDA kernel's 4-bit layout vs the PyTorch version | exact | 25 |
| | `test_same_text_after_waking`, `test_refuses_while_running` | replies and weight bytes after a sleep; a model that is answering refuses to sleep | exact | 25 |
| | `test_q4_layouts_rebuilt` | the derived 4-bit layouts after waking; no graph recorded again (GPU only) | bit-identical | 25 |
| | `test_deep_sleep` | weights and conversations through files, for float, int8 and GGUF weights; then a full disk | same text and bytes; on a full disk the model stays as it was | 25 |
| | `test_failed_read_leaves_it_asleep` | a read error in the middle of a wake (GPU only) | still asleep, the next wake works | 25 |
| | `test_exact_pinned_ram` | a sleeping copy takes its own size in RAM, not the next power of two; with too little RAM it is a file (GPU only) | 1,100 MB asked, 1,000–1,300 taken | 25 |
| `test_kv_store.py` | `test_random_conversations_keep_their_bytes` | thousands of saves and restores between a small pool and a small store, with shared starts and sleeps | every reused block holds exactly what was written | 25 |
| | `test_next_turn_after_sleep`, `test_spill_while_awake` | the next turn reuses its tokens after a sleep; chats that don't fit on the GPU come back from RAM | same text | 25 |
| `test_lifecycle.py` | `test_sleeps_by_itself_and_wakes`, `test_api`, `test_off` | the idle clock, wake on arrival, the sleep/wake/unload API over HTTP, the off switch | states, headers, same text | 25 |
| | `test_deep_sleep_by_api_and_when_ram_is_short`, `test_unload_and_load_again` | deep sleep on request and under memory pressure; unloading gives everything back | 0 MB held | 25 |
| | `test_no_room_to_wake` | another program took the memory | 503, still asleep, later requests work | 25 |
| `test_pool.py` | `test_pause` | replies interrupted at any point continue | same text | 25 |
| | `test_least_recently_used_leaves`, `test_busy_models_take_turns`, `test_fair_steps`, `test_no_room_and_cancel` | who leaves; three busy models with room for one all answer; equal shares of time; cancelling while waiting | same text as alone | 25 |

## B.17 One layout, and mixture of experts (Chapters 26 and 27)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_q4_slices.py` | `test_unpack` | the kernel that unpacks the CUDA kernel's layout to bf16 | bit for bit | 26 |
| | `test_products` | the Triton kernel for 1–8 rows on that layout | only the final rounding to bf16 is lost (1.01 × 2⁻⁸ on a GPU) | 26 |
| `test_q4_single.py` (GPU only) | `test_back_to_the_file` | the file's own order rebuilt from the one layout | bit for bit | 26 |
| | `test_every_kernel` | every kernel that may read the layout, vs float64 | < 1e-2 | 26 |
| | `test_model` | the model's scores with one layout vs float32 | mean error < 1.15 × that of three layouts | 26 |
| `test_fused_ops.py` | `test_sum_parts` | one kernel that adds a split product's parts vs PyTorch's two | exact | 26 |
| `test_moe.py` | `test_logits_match_hugging_face` | Granite MoE, and a small random Qwen3-MoE | < 1e-3, same top token everywhere | 27 |
| | `test_pieces_and_batches` | a prompt in pieces, several users together, vs each alone | < 1e-3 | 27 |
| | `test_int8` | int8 experts vs float32 | ≥ 93% same top token, KL < 0.01 | 27 |
| | `test_sleep`, `test_chat` | text after a sleep; the capital of Japan | same text; "Tokyo" | 27 |
| `test_gpt_oss.py` | `test_values` | the 16 MXFP4 values and their scales | exact | 27 |
| | `test_experts_on_the_cpu` | the CPU's experts vs unpacked weights | < 1e-5 | 27 |
| | `test_plan` | the tiles, also when all tokens want the same experts | every pair in exactly one tile; the same plan from every sorter | 27 |
| | `test_expert_kernels` | the Triton expert kernels, with the scale bytes of the real file (115–136) | 1e-5 in float32, 2e-2 in bf16; bytes above 192 are refused | 27 |
| | `test_lanes` | the weight order the CUDA kernel reads | exact | 27 |
| | `test_cuda_kernels` | all configurations of the CUDA kernel (GPU only) | < 2e-2, and the same result twice | 27 |
| | `test_attention_with_sinks_and_window` | attention with sinks and a sliding window, vs a plain version | < 2e-5 | 27 |
| | `test_random_model_matches_hugging_face` | a small random gpt-oss | < 1e-3 | 27 |
| | `test_pieces_batches_and_kernels` | pieces, batches, and every kernel against the CPU path | < 2e-3 | 27 |
| | `test_sleep`, `test_harmony` | waking; channels split into answer and thinking | exact | 27 |
| | `test_real_layers_match_hugging_face` | the first four layers of gpt-oss-20b | < 1e-2, same top token everywhere (measured 7e-5) | 27 |
| `test_pool.py` | `test_joining_is_fair` | busy models get equal steps, whatever they used before and whoever starts first (no model needed) | 500 of 1,000 each, ± 1 | 26 |

## B.18 Guesses, the package, agents and running states (Chapters 28–30)

| File | Test | Checks | Threshold | Chapter |
|---|---|---|---|---|
| `test_speculative_math.py` | `test_sample_then_compare_is_lossless` | sampling first and comparing afterwards gives the big model's own frequencies | sampling noise (200,000 pairs) | 28 |
| | `test_plan_follows_costs`, `test_costs_forget_the_first_and_cap_outliers` | how many tokens are guessed, from measured costs | exact | 28 |
| `test_speculative.py` | `test_wrong_guesses_and_graph_steps` | guesses that are wrong at every third place, for several users | the same text as plain decoding | 28 |
| `test_eagle.py` | `test_eagle3`, `test_p_eagle` | the heads against a second version written from the published formulas | the same guesses, the same text | 28 |
| `test_settings.py` | `test_every_setting_in_every_way` | each setting by flag, file, model entry and environment | exact | 29 |
| | `test_errors_name_the_line` | a typo gets its line and the nearest right name | exact | 29 |
| `test_wheel.py` | `test_no_triton`, `test_old_cpu` | a server on a machine without Triton; a message on a CPU that is too old | runs; no crash | 29 |
| `test_access.py` | seven tests | keys, limits per minute and at once, no key in a message | 401 and 429 where they belong | 29 |
| `test_hub.py` | `test_only_what_is_needed` | which files are downloaded, the chat template among them | exact | 29 |
| `test_choose.py` | `test_choices`, `test_memory_plan` | device, number format and the memory plan for described GPUs | exact | 29, 30 |
| `test_families.py` | `test_families` | five families as small random models against `transformers` | same top token everywhere | 29 |
| `test_honest_errors.py` | `test_with_a_server` | eight kinds of request that cannot be served | status 400 with the reason | 29 |
| `test_tools.py` | nine tests | calls of each family, broken calls, what comes back when a call cannot be read | exact | 29, 30 |
| | `test_next_prompt_begins_like_the_last` | a reply sent back by an agent gives the same tokens again | exact | 30 |
| `test_report.py` | `test_causes`, `test_keys_are_apart` | why a prompt was read again; nothing about another key's prompts | exact | 29 |
| `test_room.py` | `test_they_step_back` | requests that run out of memory step back and go on | the same text word for word | 29 |
| `test_qwen3_5.py` | `test_random_weights` | the layer with a running state against `transformers` | a little more than `transformers` differs from itself | 30 |
| `test_qwen3_5_gpu.py` | `test_chunks_in_one_batch` | all chunks of a prompt solved together against one after the other | rounding | 30 |
| | `test_kernels_and_recorded_steps` | GPU kernels and recorded steps against the plain path | rounding | 30 |
| `test_saved_states.py` | eleven tests | tool loops, two agents in turns, one that waits, a summary of a long talk, sleep; each answer against an engine without a cache | the same text, and exactly the expected number of tokens from the cache | 30 |

## B.19 Rust unit tests (`cargo test`)

| Test | File | Checks | Chapter |
|---|---|---|---|
| `simd_dot_matches_scalar_for_all_tail_lengths` | `kernels.rs` | the AVX2 dot product against scalar code for every leftover length after the 8-wide loop | 10 |
| `linear_matches_naive` | `kernels.rs` | the int8 matmul against a naive triple loop | 10 |
| `rejects_wrong_shapes` | `kernels.rs` | wrong shapes are refused | 10 |
| `quantize_round_trip_error_is_within_half_a_step` | `w8a8.rs` | rounding to int8 and back is off by at most half a step | 11 |
| `w8a8_matches_reference_for_all_block_shapes` | `w8a8.rs` | the tiled W8A8 kernel against a reference for every edge-block shape | 11 |
| `attention_matches_reference` | `layer.rs` | Rust attention against a reference, including start > 0 and the 1- and 3-row decode paths | 11, 13 |
| `attention_parts_match_reference` | `layer.rs` | attention for several sequences in one call (contexts up to 1,500 keys, so the parallel path runs), with a prompt chunk among them | 17 |
| `batch_matches_one_at_a_time` | `layer.rs` | 4 sequences (decode rows, a 6-row prompt chunk, a 2-row step) through 2 layers in one call against each alone: outputs and caches | 17 |
| `paged_matches_plain` | `layer.rs` | sequences scattered over random blocks of a shared pool (block size 4) against plain caches: bit-identical outputs and keys/values; bad tables refused with nothing changed | 17 |
| `f16_conversion_is_exact_for_every_bit_pattern` | `kquants.rs` | float16 → float32 for all 65,536 bit patterns | 13 |
| `q8_kernel_matches_its_definition` | `kquants.rs` | the W4A8 kernels (Q8_0, Q4_K, Q6_K; 1–9 input rows) compute exactly Σ w·x̂ | 13, 14 |
| `linear_matches_dequantize_then_matmul` | `kquants.rs` | the float 4-bit kernel against unpack-then-matmul | 13 |
| `every_task_runs_exactly_once` | `spin.rs` | the spinning pool runs every task exactly once, over 50 rounds of 7 job sizes (0 to 1,000 tasks) | 14 |
| `workers_wake_up_after_sleeping` | `spin.rs` | workers that went to sleep wake for the next job | 14 |
| `x8_matches_the_q4k_definition` | `x8.rs` | the interleaved 8-row kernel against the Q4_K definition, m = 1, 3, 4, 7; repacked weights dequantize bit-identically | 15 |

## B.20 Tests that caught real bugs

Most tests passed the first time. The ones that didn't are the reason the principles above exist:

- **The 4-bit offset term** (Chapter 13): perplexity +1.3% instead of +0.1% led to the inconsistent-rounding bug. The
  kernel test was then tightened to require exactly Σ w·x̂, so it can't come back.
- **Batch invariance** (Chapter 11): W8A8 text changed depending on what else was in the batch. That led to the
  batching test pinning W8A16.
- **Aliasing** (Chapter 17): the test that passes one KV cache as two users expected an error and got none. Each
  `tensor.numpy()` is a new array object over the same memory, so numpy's borrow check didn't notice. The binding now
  compares memory ranges. (Two more problems in the same chapter, a finished request keeping its blocks and a possible
  hang, were found by reading the code, not by a test.)
- **A missing `.device`** (Chapter 18): the CPU tests, run before any GPU time was paid for, found that the model
  asked its embedding for its device, which the int8 and GGUF embeddings don't have.
- **Tests that autotuned everything** (Chapter 20): ~400 kernel compilations made a GPU test run hit the 20-minute
  limit after the tests had passed. Tests now use one fixed configuration.
- **bf16 attention scores** (Chapter 18): the GPU check's bf16 bar (KL < 1e-2) failed at 0.23. Qwen2.5's scores reach
  1,676, where bf16 rounds by up to ±4; they are now kept in float32.
- **A bar that assumed small values** (Chapter 21): the tiled prompt kernel's bf16 test failed by exactly one bf16
  step (2⁻⁶) for an output between 2 and 4, against a flat 1e-2. The bar was wrong, not the kernel: bf16 bars are now
  relative to the value. It only ran on the GPU, so the laptop never saw it.
- **A crash only without a GPU** (Chapter 21): `test_q4_matmul` on the laptop passed, then failed at exit. The new
  table of timed 4-bit choices asked for the GPU's name when saving. Saving now skips machines without a GPU.
- **A test that relied on timing** (Chapter 22): after async scheduling, `test_running_requests_share_blocks` found the
  second request not yet admitted. A chained step admits requests on the step after; nothing was wrong with the
  output. The test now steps until the request is admitted.
- **A near-tie in bf16** (Chapter 22): `test_async` on the L4 in bf16 gave different text for one case. A stopped
  sequence's wasted row made one step's batch a row bigger, which picked another matmul kernel and flipped a near-tie.
  The GPU run now uses float32, where it is exact.
- **A test that never ran the kernel** (Chapter 23): the 4-bit CUDA kernel's model test reported a difference of
  exactly 0.000. A call counter showed the kernel ran 0 times: a CUDA graph recorded with it off was replayed with it
  on. Each mode now records its own graph, and the test fails if the kernel's counter is zero.
- **A kernel that wasn't deterministic** (Chapter 23): the same step, eager and from a graph, differed by 0.38 in the
  logits with the new kernel. Split-K added partial sums with float32 atomics in an order that changes between runs.
  The splits now write separate slices, added in a fixed order: 0.000.
- **A test that counted a neighbour's memory** (Chapter 25): `test_deep_sleep` sometimes found 18 MB in RAM where 0 was
  expected. Linux had merged the unused end of the weights' range with a neighbouring one. The weights themselves held
  0 bytes; the test now counts only them.
- **What no test caught** (Chapter 25): pinned memory rounded up to powers of two. Small test models hide it. The
  scoreboard found it by loading three large models. There is a test for it now.
- **A kernel that was less exact than thought** (Chapter 26): with one layout, the model's mean error rose from 0.114 to 0.137. The
  scales folded into bf16 weights were the reason. Up to 16 rows only the exact kind is allowed now.
- **Two tests that could not fail** (Chapter 27). The tiny Qwen3-MoE gave scores near zero, so any code passed; it now has larger random
  weights. And the MXFP4 test used scale bytes from 119 to 124, while the real file has 115 to 136 and the first kernel overflowed
  above 128. Reading, not a red test, found both.
- **A test that fails every second time** (Chapter 26): `test_fair_steps` was not flaky. The order in which two requests arrive
  decided whether it met a real fault in the fairness rule. Fixed, with a test that tries every order.
- **A file from an older download** (Chapter 29): two published versions never downloaded gpt-oss's chat template. Every test passed, because
  our machines had the file already. The list of downloaded files has its own test now.
- **Tests with old versions** (Chapter 29): the newest PyTorch no longer cleans up memory before it records a CUDA graph, and recordings were lost at random. All
  our GPU tests had used an older one.
- **A renamed field** (Chapter 30): the work on Qwen3.5 broke the store for conversations in RAM for *every* model. The older tests found it the same day.
- **A planted fault nobody noticed** (Chapter 30): of two faults put into the saved states on purpose, one passed all tests. The test with an agent that waits was
  written because of it.
- **A planted wrong lane order** made the lean decode kernel's test fail (Chapter 14), and a **planted wrong nibble**
  made the x8 kernel's test fail (Chapter 15). Both confirm the tests cover what they claim to.

## B.21 This book's own site

The site you're reading has a test too, `scripts/test-access.mjs`, run before every deploy. It checks that nobody
without an allowed GitHub account can read anything:

- no cookie → redirected to sign-in;
- a forged cookie shows no chapter text;
- a signed-in stranger is refused;
- a stranger whose profile claims the owner's GitHub id is refused;
- the owner can read every written chapter, with no KaTeX errors, and reading progress saves and resumes.

Chapters are converted from Markdown to HTML when the site is built (`scripts/render-chapters.mjs`), not when a
reader opens them. Rendering on request made the first chapter opened on a fresh server instance wait ~3.3 s for the
code highlighter to start. So the access test also confirms that every chapter's pre-rendered file exists and renders.
