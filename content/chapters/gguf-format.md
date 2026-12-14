---
title: The GGUF format
summary: Reading llama.cpp's model files from scratch - the binary layout, memory mapping, the quantized block formats down to individual bits, rebuilding a tokenizer from metadata, a model whose weights turned out to be deliberately rescaled, and a decisive test showing Ember computes exactly what llama.cpp computes.
---

> **What you'll learn in this chapter**
>
> - Why the next speed-up had to come from fewer bytes, and why that meant reading other people's files
> - The GGUF layout: header, typed metadata, tensor table, aligned data, all little-endian
> - Memory mapping: why opening a 4 GB model takes milliseconds
> - How llama.cpp's block formats store weights in 4, 5, 6 and 8 bits, down to which bits of which byte
> - A test that is stronger than "looks right": bit-identical output on random bytes
> - Turning a GGUF file into a working model: config, tensor names, Llama's reordered rows, and a tokenizer rebuilt from metadata
> - AWQ: why comparing a quantized file's weights with the originals can be meaningless
> - How to prove two engines compute the same function, separating rounding from real differences
> - Models split across several files

> **Key concepts**
>
> - **GGUF:** llama.cpp's single-file model format: header, metadata (config and tokenizer), tensor list, raw
>   weights. Ollama uses it too.
> - **Little-endian:** the byte order of numbers in the file: least significant byte first.
> - **Memory-mapped file (mmap):** the operating system maps the file into memory and loads pages only when they're
>   touched.
> - **Block quantization:** one scale per block of 32 (or 16) weights instead of per row.
> - **Nibble:** 4 bits; two 4-bit weights packed in one byte.
> - **K-quants (Q4_K, Q6_K):** llama.cpp's formats with 256-weight super-blocks and compressed per-block scales.
> - **Zero-point / min:** an offset per block as well as a scale, so 16 levels can cover a range that isn't centred
>   on zero.
> - **AWQ (activation-aware quantization):** rescaling channels before quantizing so rounding hurts the important
>   ones less.

## 12.1 Why GGUF

Chapter 10 ended with a hard fact: decode is at the memory roofline, so it only gets faster with **fewer bytes per
weight**. Ember's int8 uses 8 bits plus a scale per row. llama.cpp's popular 4-bit "Q4_K_M" files use about 4.8–5
bits per weight. That is roughly **1.6× faster decode**, and it makes 3B and 7B models fit comfortably in 14 GB.

Ember could invent its own 4-bit format. It doesn't, for a practical reason: the 4-bit models people actually have
on their disks are GGUF files, downloaded from Hugging Face or pulled by Ollama. An engine that reads them runs those
models as they are, and can be compared directly against llama.cpp on the *same file*. That comparison turned out to
be the most valuable test in the second half of this book.

The stage plan (Step 37): read the file; decode its formats bit-exactly; run a GGUF model with everything unpacked to
float32 (slow, but it proves names, config and tokenizer separately from any new kernel); then 4-bit kernels (Chapter
13). The model: the official `Qwen/Qwen2.5-1.5B-Instruct-GGUF` Q4_K_M file, so it can be compared with the Hugging
Face version of the same model already used in Part III.

## 12.2 The file layout

A GGUF file is simple enough to describe in a docstring, and `engine/gguf.py` does:

```
magic "GGUF" | version u32 | tensor count u64 | metadata count u64
metadata:     key (string) | value type u32 | value          (repeated)
tensor infos: name (string) | n_dims u32 | dims u64 x n_dims | ggml type u32 | offset u64
padding to `general.alignment` (default 32)
tensor data:  each tensor at data_start + offset
```

All numbers are little-endian. A string is a 64-bit byte length followed by UTF-8 bytes. Metadata values come in 13
types (8-, 16-, 32- and 64-bit integers, signed and unsigned; 32- and 64-bit floats; booleans; strings; and arrays of
any of these), so the reader is a small table of `struct` formats plus two special cases:

```python
# Metadata value types -> (struct format, numpy dtype) for the fixed-size ones.
_SCALAR = {
    0: ("<B", np.uint8), 1: ("<b", np.int8), 2: ("<H", np.uint16), 3: ("<h", np.int16),
    4: ("<I", np.uint32), 5: ("<i", np.int32), 6: ("<f", np.float32), 7: ("<?", np.bool_),
    10: ("<Q", np.uint64), 11: ("<q", np.int64), 12: ("<d", np.float64),
}
_STRING, _ARRAY = 8, 9
```

The metadata holds everything `config.json` and the tokenizer files hold in a Hugging Face folder:
`qwen2.embedding_length`, `qwen2.block_count`, `qwen2.attention.head_count_kv`, `qwen2.rope.freq_base`,
`tokenizer.ggml.tokens` (an array of 151,665 strings), `tokenizer.ggml.merges`, `tokenizer.chat_template`, and so on.
Keys are prefixed with the architecture name.

Two details catch people out:

- **Dimensions are listed innermost first** (ggml's "ne" order). A weight matrix of 8,960 rows × 1,536 columns is
  stored with dims `(1536, 8960)`.
- **Tensor data starts at the next multiple of `general.alignment`** after the tensor table, and each tensor's offset
  is relative to that start, not to the beginning of the file.

### Memory mapping

The reader doesn't read the weights. It **memory-maps** the file: the operating system maps it into the process's
address space and loads a page only when something touches it. Opening a 4 GB model reads only the header and tensor
table, and takes milliseconds. Each tensor becomes a NumPy view straight into the mapping, `raw()`, with no copy.
Whatever the engine does next (unpack to float32, convert to int8, hand the bytes to Rust as they are) reads the
file's pages directly from the operating system's cache.

**The check** (`tests/test_gguf.py`): every metadata value, tensor name, shape, type and data offset must equal what
llama.cpp's own reader (the `gguf` Python package, installed only as a test reference) reads from the same file.
Before any model had finished downloading, a first test compared Ember's table of 15 formats with llama.cpp's: same
block sizes, same bytes per block. With the file: GGUF version 3, **339 tensors** (141 float32 norms and biases, 169
Q4_K, 29 Q6_K: the output layer and half of the `attn_v` and `ffn_down` layers), and all 26 metadata values and 339 tensors, *including every data byte*, identical to llama.cpp's
reader.

## 12.3 The block formats

With only 16 levels, one scale per row isn't enough: a single large weight would leave every other weight in the row
with two or three usable levels. So llama.cpp quantizes in **blocks** of 32 weights (or 16, inside larger
super-blocks), each with its own scale. Each format is a fixed byte layout per block:

| Format | Weights per block | Bytes per block | Bits per weight | Layout |
|---|---|---|---|---|
| Q8_0 | 32 | 34 | 8.5 | f16 scale, 32 × int8 |
| Q4_0 | 32 | 18 | 4.5 | f16 scale, 32 × 4 bits |
| Q4_1 | 32 | 20 | 5.0 | f16 scale, f16 min, 32 × 4 bits |
| Q5_0 | 32 | 22 | 5.5 | f16 scale, 32 fifth bits, 32 × 4 bits |
| **Q4_K** | 256 | 144 | **4.5** | f16 d, f16 dmin, 12 bytes of packed 6-bit scales and mins, 256 × 4 bits |
| Q5_K | 256 | 176 | 5.5 | as Q4_K, plus 32 bytes of fifth bits |
| **Q6_K** | 256 | 210 | **6.56** | 128 bytes of low 4 bits, 64 bytes of high 2 bits, 16 int8 scales, f16 d |

The "K-quants" are the clever ones. A **super-block** of 256 weights is split into 8 sub-blocks of 32. Each sub-block
has its own scale *and* its own minimum (a zero-point), but those are stored in just **6 bits** each, as multiples of
two float16 numbers shared by the super-block:

$$
w = d \cdot \text{scale}_j \cdot q - d_{\min} \cdot \text{min}_j, \qquad q \in \{0, \dots, 15\},\; j = \text{sub-block } 0 \ldots 7
$$

The minimum matters with 16 levels. A symmetric scheme wastes levels on values that don't occur; with a minimum, the
16 levels cover the sub-block's actual range.

The 8 scales and 8 mins, 6 bits each, are packed into 12 bytes, and the packing is the fiddliest part of the format:

```python
def _k_scales(s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Q4_K/Q5_K: 12 bytes -> 8 six-bit scales and 8 six-bit mins (one per sub-block).

    bytes 0-3:  scale j (low 6 bits),           top 2 bits = scale j+4's high bits
    bytes 4-7:  min j (low 6 bits),             top 2 bits = min j+4's high bits
    bytes 8-11: scale j+4 low 4 bits | min j+4 low 4 bits << 4
    """
    a, m, c = s[:, 0:4], s[:, 4:8], s[:, 8:12]
    scale = np.concatenate([a & 63, (c & 0x0F) | ((a >> 6) << 4)], axis=1)
    mins = np.concatenate([m & 63, (c >> 4) | ((m >> 6) << 4)], axis=1)
    return scale.astype(np.float32), mins.astype(np.float32)
```

The 4-bit values themselves are not stored in order either. The 128 bytes are 4 chunks of 32; chunk $c$ holds
sub-block $2c$ in the low nibbles of its bytes and sub-block $2c + 1$ in the high nibbles:

```python
def _q4_k(b):
    # d (f16) | dmin (f16) | 12 bytes scales/mins | 128 bytes: 4 chunks of 32 bytes,
    # chunk c holds sub-block 2c in its low nibbles and sub-block 2c+1 in its high nibbles.
    # w = d * scale_j * q - dmin * min_j
    n = len(b)
    sc, mn = _k_scales(b[:, 4:16])
    d = (_f16(b[:, 0:2]) * sc)[:, :, None]                      # [n, 8, 1]
    dm = (_f16(b[:, 2:4]) * mn)[:, :, None]
    lo, hi = _nibbles(b[:, 16:].reshape(n, 4, 32))
    q = np.stack([lo, hi], axis=2).reshape(n, 8, 32).astype(np.float32)
    return (d * q - dm).reshape(n, 256)
```

That layout isn't arbitrary: it lets a SIMD kernel unpack 32 low nibbles and 32 high nibbles from one 32-byte load
with an AND and a shift. Chapter 13 relies on it, and Chapter 15 goes further and changes the layout itself.

`engine/ggml_quants.py` decodes F32, F16, BF16, Q8_0, Q4_0, Q4_1, Q5_0, Q4_K, Q5_K and Q6_K, whole tensors at once in
NumPy (no Python loop per block): enough for the q4_0, q4_k_m, q5_k_m, q6_k and q8_0 files people actually download.

### A test stronger than "looks right"

How do you test a decoder for a format with dozens of bit fields? Not with a real model file, where most bit
patterns never occur. Step 38's test fills blocks with **random bytes**, so every bit pattern gets exercised (only the
float16 scales are set to sane values, since random bits can make NaN or infinity), decodes them with Ember and with
llama.cpp's Python reference, and requires **bit-identical** float32 results. The same float operations in the same
order give the same bits, so any difference means a wrong bit or byte somewhere.

All seven block formats were bit-identical on random blocks (672 values each for the 32-weight formats, 5,376 for the
K-quants), right the first time. The build log is fair about why: llama.cpp's source documents each format precisely,
as "which bits of which byte", and once that is written down and checked against a reference there is little room
left for mistakes.

## 12.4 From a file to a model

Step 39 loads a GGUF file with every weight unpacked to float32. Slow and memory-hungry, but it separates "did I read
the file right" from "are my 4-bit kernels right" (Chapter 13).

**Config** comes from metadata: `embedding_length` is the hidden size, `block_count` the number of layers,
`feed_forward_length` the MLP width, and so on. Whether the model has a Q/K/V bias, Q/K norms or a separate output
layer is read from which tensors exist. The vocabulary size comes from the embedding's rows: **151,936**, padded
beyond the 151,665 real tokens.

**Names** map one to one: `token_embd` → `model.embed_tokens`, `blk.N.attn_q` →
`model.layers.N.self_attn.q_proj`, `ffn_gate/up/down` → `mlp.*_proj`, `attn_norm`/`ffn_norm` → the two layer norms,
`output_norm`, `output`. After that, the existing loader takes over: each tensor is unpacked and then kept as float32
or converted to int8, exactly as a safetensors tensor would be.

**Llama files have reordered rows.** llama.cpp's converter permutes the rows of Q and K in Llama-architecture models,
because llama.cpp's RoPE pairs *neighbouring* values while Hugging Face's (and Ember's, Chapter 2) pairs value $i$
with $i + D/2$. Ember applies the inverse permutation on load. Rows are independent, so it works on the packed bytes
too, before any unpacking. Qwen2 files aren't reordered, which is one reason Qwen2.5 was the first GGUF model.

### Rebuilding the tokenizer from metadata

A GGUF file doesn't contain a `tokenizer.json`. It contains the pieces: the token strings, the merges, the token types
(normal, control, user-defined), the chat template, and a *name* for the pre-tokenizer, the regular expression that
splits text into words before BPE runs. Ember rebuilds a `tokenizers` specification from those pieces, with a small
table mapping each pre-tokenizer name to its rule:

```python
_PRE_TOKENIZERS = {
    "qwen2": (_split(_QWEN2_SPLIT), _byte_level(False)),
    "llama-bpe": (_split(_LLAMA3_SPLIT), _byte_level(False)),
    "smollm": ({"type": "Digits", "individual_digits": True}, _byte_level(True)),
    "gpt-2": (_byte_level(True),),
    "default": (_byte_level(True),),
}
```

The regular expressions are copied from the models' own `tokenizer.json` files. (This is where Chapter 3's
"one token per digit" lives: `\p{N}` in Qwen's rule, `\p{N}{1,3}` in Llama 3's.) An unknown pre-tokenizer name is
refused with a clear error rather than guessed.

**The check:** rebuilt from 151,665 tokens and 151,387 merges, the tokenizer gives the same token IDs as Hugging
Face's on the whole evaluation text (14,367 tokens), on emoji, Japanese, code and whitespace, and on special tokens,
with the same chat template and end-of-turn tokens. The config matched too, except one value: the norm epsilon,
stored as a float32 (9.99999997 × 10⁻⁷ instead of 10⁻⁶).

## 12.5 A surprise: not the same weights, quantized

The obvious test of a quantized file is to compare each unpacked weight with the original, expecting errors of a few
percent. `experiments/gguf_weight_error.py` did that, and found something odd. The biases and the final norm matched
exactly. But the layer norms were off by a *different factor in every channel* (×1.54, ×1.73, …) and the weights after
them by **43%**.

This is **AWQ-style rescaling** (activation-aware quantization). Before quantizing, channel $c$ of a norm is
multiplied by $s_c$ and column $c$ of the following matrix divided by $s_c$:

$$
W \cdot \operatorname{diag}(g) = \left(W \cdot \operatorname{diag}(s)^{-1}\right) \cdot \operatorname{diag}(s \odot g)
$$

The model computes exactly the same function. But the scales move "difficulty" away from the columns that matter
most, so 4-bit rounding hurts less. Folding each norm into the next matrix ($g_c \cdot W_{:,c}$) and comparing
*that* brought the Q, K and gate errors down to **5–9%**, normal for 4-bit. `ffn_up`'s rows carried a second factor
that `ffn_down`'s columns undo (down's error went from 0.82 to 0.11 after dividing it out).

So comparing weights one by one is meaningless for this file. **The test has to be the model's output.**

## 12.6 Is it right? Three levels of evidence

**Plausible: perplexity.** Evaluation text, 8,191 tokens, window 512 (`--prefill w8a16` everywhere, so only the
weights differ):

| Model | Weights in RAM | Perplexity | vs original |
|---|---|---|---|
| Hugging Face float32 (original) | 6.17 GB | 11.720 | — |
| Hugging Face → Ember int8 | 1.78 GB | 11.758 | +0.3% |
| **GGUF Q4_K_M → float32** | 7.11 GB | **12.406** | **+5.9%** |
| GGUF Q4_K_M → Ember int8 | 1.78 GB | 12.446 | +6.2% |

The file works: a wrong name, shape or bit gives perplexity in the hundreds or thousands, not 12.4. 4-bit costs 5.9%
on this 1.5B model; small models lose more than big ones, since each weight carries more of the model's knowledge.

**But "plausible" isn't "right".** A subtle mistake, such as a wrong epsilon or a slightly wrong scale in one format,
could hide inside +5.9%.

**Close: the same file in llama.cpp.** `experiments/compare_llama_cpp.py` runs **llama.cpp itself** (through
`llama-cpp-python`, built from source, as a reference only) on the same tokens with the same file, and compares its
next-token distributions with Ember's, position by position (first 512 tokens of the evaluation text):

| | Perplexity (512 tokens) |
|---|---|
| original Hugging Face, float32 | 3.793 |
| Ember, GGUF unpacked to float32 | 4.469 |
| llama.cpp, same GGUF | 4.536 |

| Comparison | KL | Same top token |
|---|---|---|
| 4-bit vs original (llama.cpp / Ember) | 0.195 / 0.178 | 83.0% / 84.4% |
| Ember vs llama.cpp | 0.028 | 94.3% |
| Ember imitating llama.cpp's int8 activations, vs llama.cpp with a float32 KV cache | 0.013 | 94.5% |

(The first 512 tokens are easy text, perplexity ~4, so 4-bit damage looks bigger here than over the whole file.)
Ember and llama.cpp differ 7× less than 4-bit differs from the original, and Ember's perplexity is slightly *better*.
That has an explanation: llama.cpp rounds activations to 8 bits inside its 4- and 6-bit dot products, and keeps its
KV cache in float16 by default. Imitating both halved the gap. But rounding can't be imitated exactly (it is
discontinuous, Chapter 11), so this kind of comparison can never reach zero.

**Exact: remove the rounding from both sides.** The decisive check wrote a temporary GGUF holding Ember's unpacked
weights as plain float32 (7.1 GB, deleted afterwards), and ran llama.cpp on it with a float32 KV cache. Then both
engines do pure float arithmetic on identical weights, and any remaining difference is a real difference in how the
model is computed: RoPE, attention, norms.

| | Perplexity (512 tokens) | KL vs llama.cpp | Same top token |
|---|---|---|---|
| llama.cpp, float32 weights + float32 KV cache | 4.469 | — | — |
| **Ember, same file** | **4.469** | **0.00000** | **100%** |

On the same weights, Ember computes the same function as llama.cpp to float precision, and its unpacking is
bit-identical to llama.cpp's. So the 0.028 KL on the 4-bit file is entirely llama.cpp's own extra rounding, which
Ember doesn't do.

> This three-step ladder (plausible → close → exact) is worth reusing for any "is my implementation right" question
> against a reference that rounds differently: first a coarse quality metric, then a direct comparison, then remove
> the known source of difference from *both* sides and demand identity.

## 12.7 Models in several files

Bigger models come split. The official Qwen2.5-7B-Instruct Q4_K_M download is two files,
`…-q4_k_m-00001-of-00002.gguf` (3.99 GB) and `…-00002-of-00002.gguf` (0.69 GB), made with llama.cpp's `gguf-split`.
Each part is a complete GGUF file holding some of the tensors (with offsets relative to its *own* data section); the
first also holds all the metadata, and every part has `split.no` (0-based), `split.count` and `split.tensors.count`.

Opening part 1 now opens the rest (Step 45). The reader recognises the name pattern, opens each sibling, and merges
their tensor tables; each tensor keeps its own part's memory map, so `raw()` stays zero-copy:

```python
_SPLIT_NAME = re.compile(r"^(?P<stem>.*)-(?P<no>\d{5})-of-(?P<count>\d{5})\.gguf$")
```

The checks are the kind that turn a confusing failure into a clear message: every part present ("missing part k of
n"), part numbers and counts consistent, no duplicate tensor names, and the total equal to `split.tensors.count`.
Opening part 2 directly is refused with "open part 1". The test has llama.cpp's own writer split a tiny model into
three parts, which must read back exactly like the same model written as one file. Nothing else in the engine
changed: model loading and the tokenizer already went through `GGUFFile`.

The 7B file: 339 tensors in 2 parts, 7.62 billion weights in 4.68 GB, **4.91 bits per weight**, all identical to
llama.cpp's reader. Its results (Chapters 13–15): KL against llama.cpp **0.0038** with the same top token 99.2% of
the time, perplexity **7.011** against 10.448 for 3B and 13.698 for 1.5B (on the full 14,366-token evaluation text, so not
comparable with the 8,191-token figures in 12.6), and **4.87 GB** of peak memory for the whole
process.

## Summary

- Decode only gets faster with fewer bytes; the 4-bit models people have are GGUF files, and reading them allows a
  direct comparison with llama.cpp on the same file.
- GGUF: magic, version, counts; typed metadata (config, tokenizer, template); tensor table (dims innermost first);
  aligned data. Memory-map it: opening is instant and tensors are zero-copy views.
- Block formats give each 32 (or 16) weights a scale; K-quants share two float16s per 256 weights and store 6-bit
  scales and mins per sub-block. Q4_K is 4.5 bits per weight, Q6_K 6.56.
- Test decoders on random bytes for bit-identical results against a reference.
- Loading: config from metadata, a name table, Llama's Q/K row permutation undone, the tokenizer rebuilt from tokens,
  merges and a named pre-tokenizer rule (identical IDs to Hugging Face).
- Qwen's GGUF is AWQ-rescaled; weight-by-weight comparison is meaningless. Test the output.
- Plausible (perplexity +5.9%), close (KL 0.028 against llama.cpp), exact (KL 0 with rounding removed from both
  sides): Ember computes the same function as llama.cpp.
- Split files: open part 1, merge the parts' tensors, check everything.

**Next:** Chapter 13 keeps the weights in 4 bits in memory and writes the kernels that use them, which turned out to
be much harder than unpacking them.
