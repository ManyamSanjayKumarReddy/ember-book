---
title: The transformer from scratch
summary: Reading a model's shape from config.json, writing every piece of the forward pass by hand (embedding, RMSNorm, RoPE, grouped-query attention, the KV cache, SwiGLU), and proving it matches the reference to five decimal places.
---

> **What you'll learn in this chapter**
>
> - How a model's `config.json` describes its shape, and the few switches that tell Llama, Qwen2 and Qwen3 apart
> - The whole forward pass of a decoder-only transformer, piece by piece, with the code Ember actually runs
> - Why attention needs positions, and how RoPE gives it them by rotating vectors
> - How grouped-query attention makes the KV cache 3–7× smaller without copying anything
> - The KV cache: the single most important optimisation in inference, and what it costs in memory
> - How to prove a hand-written transformer is right, number by number, before trusting it

> **Key concepts**
>
> - **Hidden size / residual stream:** the vector (576 numbers for SmolLM2-135M) that each token carries through the
>   model. Every layer reads it and *adds* its result back.
> - **Layer (block):** one round of attention, then MLP. Models stack 24–30 of them here.
> - **Query, key, value (Q, K, V):** three projections of each token. A query is compared with every earlier key; the
>   match scores decide how much of each value to mix in.
> - **Head:** attention is split into independent slices of 64 numbers, each free to look for something different.
> - **GQA (grouped-query attention):** several query heads share one key/value head.
> - **KV cache:** the saved keys and values of every token already processed.
> - **Logits:** one raw score per vocabulary entry; softmax turns them into probabilities.

## 2.1 The shape of a model

A model downloaded from Hugging Face is a folder. The weights are in `model.safetensors`: a header listing each
tensor's name, type and shape, then the raw numbers. On their own they are meaningless: a list of 28 million numbers
called `model.embed_tokens.weight` doesn't say how to use them. The instructions are in `config.json`.

Ember's first file, `engine/config.py`, reads that file into a small dataclass:

```python
@dataclass
class ModelConfig:
    vocab_size: int          # number of distinct tokens
    hidden_size: int         # width of the residual stream ("d_model")
    intermediate_size: int   # width of the MLP's hidden layer
    n_layers: int            # number of transformer blocks
    n_heads: int             # query heads
    n_kv_heads: int          # key/value heads (< n_heads means Grouped-Query Attention)
    head_dim: int            # width of a single head
    rms_norm_eps: float
    rope_theta: float        # base frequency for rotary position embeddings
    rope_scaling: dict | None
    max_position_embeddings: int
    tie_word_embeddings: bool  # True => output layer reuses the embedding matrix
    qkv_bias: bool             # Qwen2 adds a bias to the q/k/v projections
    qk_norm: bool              # Qwen3 normalises q and k per head
    eos_token_ids: list[int] = field(default_factory=list)
```

The two models used throughout Part I, as their config files describe them:

| | SmolLM2-135M-Instruct | Qwen2.5-0.5B-Instruct |
|---|---|---|
| `hidden_size` | 576 | 896 |
| layers | 30 | 24 |
| query heads / KV heads | 9 / 3 | 14 / 2 |
| `head_dim` | 64 | 64 |
| MLP width (`intermediate_size`) | 1536 | 4864 |
| vocabulary | 49,152 | 151,936 |
| `rope_theta` | 100,000 | 1,000,000 |
| tied embeddings | yes | yes |
| context length | 8,192 | 32,768 |
| stored as | bfloat16 | bfloat16 |

Ember supports the "Llama family": Llama, Mistral, Qwen2/2.5, Qwen3 and SmolLM. They share one skeleton and differ only
in small switches: Qwen2 adds a bias to the Q/K/V projections, Qwen3 normalises Q and K per head, and Llama 3 stretches
its rotary frequencies for long contexts. A config with any other `architectures` entry is refused with a clear error
rather than run wrongly.

One detail is worth knowing early: **a model can stop on more than one token, and different
files list different ones.** Qwen lists `151645` (`<|im_end|>`) in one file and `151643` (`<|endoftext|>`) in the
other. Ember collects stop tokens from *both* `config.json` and `generation_config.json`:

```python
eos: set[int] = set()
for source in (raw, _read_json(model_dir / "generation_config.json")):
    ids = source.get("eos_token_id")
    if isinstance(ids, int):
        eos.add(ids)
    elif isinstance(ids, list):
        eos.update(ids)
```

Miss one, and the engine can carry on generating after the model has signalled that its answer is over.

### Where 135 million parameters go

Counting the parameters of SmolLM2-135M by hand is a good check that you understand the shape:

| Piece | Shape | Parameters |
|---|---|---|
| Embedding table | 49,152 × 576 | 28.3 M |
| Attention, per layer: Q and O | 2 × (576 × 576) | 0.66 M |
| Attention, per layer: K and V (3 KV heads × 64) | 2 × (576 × 192) | 0.22 M |
| MLP, per layer: gate, up, down | 3 × (576 × 1536) | 2.65 M |
| **Per layer** | | **3.54 M** |
| **30 layers** | | **106.2 M** |
| **Total** (output layer shares the embedding table) | | **134.5 M** |

Two things stand out. The MLP holds three quarters of every layer. And in a small model the embedding table is a
fifth of everything; in Qwen2.5-0.5B, with its 152k-token vocabulary, it is 136 M of 494 M. Both facts matter later,
when we decide which matrices to make faster first.

## 2.2 The forward pass in eight lines

A forward pass turns a list of token IDs into a score for every possible next token. For a decoder-only transformer
it is short enough to write in full:

```
token id ─► embedding lookup ─► vector of size hidden_size
   repeat for each of N layers:
      x = x + Attention(RMSNorm(x))   # look at earlier tokens
      x = x + MLP(RMSNorm(x))         # work on this token on its own
final RMSNorm ─► multiply by output matrix ─► logits[vocab_size]
```

That is the plan written into the build log before any code (Step 4), and it is still the shape of
`Transformer.forward_batch` in `engine/model.py` today:

```python
x = self.embed[tokens].to(self.dtype)               # [sum(lens), d]
for i, L in enumerate(self.layers):
    x = x + self._attention(rms_norm(x, L.attn_norm, eps), L, i, seqs, lens, cos, sin)
    x = x + self._mlp(rms_norm(x, L.mlp_norm, eps), L)
...
x = rms_norm(x, self.final_norm, eps)
return linear(x, self.lm_head).float()
```

The `x = x + ...` pattern is the **residual stream**. Each layer doesn't replace the token's vector; it adds a
correction to it. That is why a 30-layer model trains at all (the signal has a direct path from bottom to top), and
why each sub-block normalises its *input* but not the stream itself ("pre-norm").

The sections below take each piece in turn.

## 2.3 Embedding

The first step is a table lookup. The embedding matrix has one row per vocabulary entry; token 504 becomes row 504,
a vector of 576 numbers. `self.embed[tokens]` does exactly that. There is no arithmetic, and for one token it reads a
single row, 2.3 KB, out of a 113 MB table.

Both models here have **tied embeddings**: the same matrix is used again at the very end, multiplied against the
final vector to score every vocabulary entry. Reading row *i* to enter the model and comparing with row *i* to leave
it is a neat symmetry, and it saves 28 M parameters. It also means the output layer is a big matmul: for Qwen2.5-0.5B
it is 151,936 × 896, a quarter of the whole model, run once for every generated token.

## 2.4 RMSNorm

Without normalisation, the numbers in the residual stream drift: some layers push them up, and after 30 additions
they can be large enough to lose precision. **RMSNorm** divides each vector by its root-mean-square, then multiplies
by a learned per-channel weight:

$$
\operatorname{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \varepsilon}} \cdot w_i
$$

```python
def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # Computed in float32 even if the model runs in a lower precision,
    # because squaring small/large numbers loses accuracy in 16-bit.
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return xf.to(x.dtype) * weight
```

Unlike LayerNorm it doesn't subtract the mean first, which saves a pass over the data and works just as well. The
comment about float32 isn't decoration: squaring a bfloat16 number with 8 bits of mantissa and summing 576 of them
loses enough precision to change the model's output. Every implementation that matches the reference does this sum
in float32.

## 2.5 Attention

Attention is how a token uses the ones before it. Each token's normalised vector is projected three ways:

- a **query**: what this token is looking for;
- a **key**: what this token offers, to be matched against later queries;
- a **value**: what this token passes on if it is chosen.

The match between query $q_i$ and key $k_j$ is their dot product. Softmax over all earlier positions turns the
scores into weights that sum to 1, and the output is the weighted mix of values:

$$
\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}} + M\right) V
$$

The division by $\sqrt{d}$ (with $d = 64$, the head width) keeps the dot products from growing with the width, which
would make softmax pick a single winner too eagerly. $M$ is the **causal mask**: $-\infty$ wherever key $j$ comes
after query $i$, so a token can't look at the future. In the code:

```python
scores = (q @ keys.transpose(-1, -2)) / math.sqrt(D)  # [KVH, G, T, S]

# Causal mask: the token at absolute position (start+i) must not
# see keys at positions > start+i. When decoding (T == 1) the single
# new token may see everything, so no mask is needed.
if T > 1:
    q_pos = torch.arange(start, S).unsqueeze(1)     # [T, 1]
    k_pos = torch.arange(S).unsqueeze(0)            # [1, S]
    scores = scores.masked_fill(k_pos > q_pos, float("-inf"))

probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
out = probs @ values                                # [KVH, G, T, D]
```

The mask is built from *absolute* positions (`start` onwards), not from 0. That matters as soon as a prompt is
processed in pieces: the second half of a prompt sits at positions 6–11, and must see keys 0–11, not 0–5.

Attention is computed in parallel by several **heads**: the 576-wide query is cut into 9 slices of 64, each with its
own scores and its own softmax. Different heads learn to look for different things (the previous word, the subject of
the sentence, a matching bracket). Their outputs are put back side by side and mixed by one more matrix, the output
projection `wo`.

## 2.6 RoPE: telling attention where things are

Nothing in the attention formula knows about order. Shuffle the earlier tokens and every dot product stays the same.
Yet "dog bites man" and "man bites dog" must mean different things. The model needs positions.

**Rotary position embeddings (RoPE)** encode position by rotating. Each 64-wide query and key vector is treated as
32 pairs of numbers, each pair a point in a plane. At position $m$, pair $i$ is rotated by the angle $m\,\theta_i$:

$$
\theta_i = \text{base}^{-2i/d}, \qquad
\begin{pmatrix} x'_1 \\ x'_2 \end{pmatrix} =
\begin{pmatrix} \cos m\theta_i & -\sin m\theta_i \\ \sin m\theta_i & \cos m\theta_i \end{pmatrix}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

Both the query (at position $m$) and the key (at position $n$) are rotated. The dot product of two rotated vectors
depends only on the *difference* of their angles, so the score between them depends on $m - n$, the distance, and not
on where in the text the pair sits. Low $i$ means a high frequency: those pairs spin fast and tell nearby tokens apart.
High $i$ spin slowly and carry long-range position. The `base` is `rope_theta` from the config: 100,000 for SmolLM2,
1,000,000 for Qwen2.5, whose slower rotations are part of what lets it handle a 32k context.

The angles depend only on position and pair, so Ember computes their cosines and sines once at load time:

```python
def build_rope_tables(cfg: ModelConfig, max_seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    D = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, D, 2, dtype=torch.float64) / D))
    inv_freq = _apply_rope_scaling(inv_freq, cfg.rope_scaling)
    positions = torch.arange(max_seq, dtype=torch.float64)
    angles = torch.outer(positions, inv_freq)            # [max_seq, D/2]
    return angles.cos().float(), angles.sin().float()
```

The angles are computed in float64. At position 30,000 the angle of the fastest pair is 30,000 radians, and float32 can
only hold numbers that size to about $\pm 10^{-3}$. Taking the cosine in float64 and *then* converting keeps the
error at the level of the final float32 rounding.

Which numbers form a pair is a convention, and getting it wrong is the classic RoPE bug. Hugging Face's Llama-family
code pairs element $i$ with element $i + 32$ (the two halves of the head), not with its neighbour $i + 1$:

```python
def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [T, heads, D]; cos/sin: [T, D/2] for the positions of these T tokens."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    cos, sin = cos[:, None, :], sin[:, None, :]          # broadcast over heads
    # 2D rotation of each (x1, x2) pair:
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)
```

Pair the wrong elements and the model still produces fluent-looking text for a sentence or two, because the nearest
positions are only mildly wrong. That is exactly the kind of bug that only a number-by-number comparison catches
(Section 2.10).

## 2.7 Grouped-query attention

In the original transformer every query head had its own key and value heads. Modern models share them: SmolLM2 has
9 query heads but only 3 key/value heads, so each KV head serves a **group** of 3 queries. Qwen2.5-0.5B goes further:
14 query heads share 2 KV heads, groups of 7.

The point is memory. Keys and values are what the KV cache stores (next section), and fewer KV heads means a cache
3× (SmolLM2) or 7× (Qwen) smaller, at a small cost in quality that training makes up for.

The obvious implementation copies each KV head 3 or 7 times so the shapes line up with the queries. Ember doesn't. It
reshapes the *queries* into groups and lets broadcasting do the rest:

```python
# Grouped-Query Attention: query heads h = kv*G + g share KV head kv.
# Reshape queries into [KVH, G, T, D] so one KV head serves its G queries
# by broadcasting (no copying of K/V).
q = q.reshape(T, KVH, G, D).permute(1, 2, 0, 3)     # [KVH, G, T, D]
keys = keys.permute(1, 0, 2).unsqueeze(1)           # [KVH, 1, S, D]
values = values.permute(1, 0, 2).unsqueeze(1)       # [KVH, 1, S, D]
```

The `1` in the keys' shape broadcasts against the `G` in the queries', so one stored key head is read by all the
queries in its group. No copy, no extra memory. The same idea comes back in Chapter 11, where the Rust attention
kernel loads each key once for its whole group of queries (1.4–1.8× faster attention on prompts).

## 2.8 The KV cache

Here is the most important optimisation in inference, and it is in the very first version.

To generate token 501, the model needs attention over tokens 1–500. Their queries don't matter any more (only the
new token asks questions), but their **keys and values** do. Without a cache, each new token would recompute the keys
and values of every earlier token through every layer: token 500 would cost 500 times as much as token 1, and a
long answer would get slower and slower. With a cache, each layer saves the keys and values of every token it has
processed, and a new token only computes its own:

```python
class KVCache:
    def __init__(self, cfg: ModelConfig, max_seq: int, dtype: torch.dtype):
        shape = (cfg.n_layers, max_seq, cfg.n_kv_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype)
        self.v = torch.zeros(shape, dtype=dtype)
        self.max_seq = max_seq
        self.length = 0  # how many positions are filled
```

At every layer, `_attend` writes the new keys and values at their positions, then reads back everything so far:

```python
S = start + T
cache.k[layer_idx, start:S] = k
cache.v[layer_idx, start:S] = v
keys = cache.k[layer_idx, :S]                       # [S, KVH, D]
values = cache.v[layer_idx, :S]
```

This is why a forward pass takes a `start` position. Prefill runs the whole prompt with `start=0`; each decode step
then runs **one** token with `start` = the number of tokens so far.

What it costs is easy to work out: two tensors (K and V), per layer, per KV head, per position, of `head_dim` numbers.

$$
\text{bytes per token} = 2 \times \text{layers} \times \text{KV heads} \times \text{head\_dim} \times \text{bytes per number}
$$

| | per token (float32) | 2,048-token conversation | without GQA |
|---|---|---|---|
| SmolLM2-135M | 2 × 30 × 3 × 64 × 4 = **45 KB** | 94 MB | 283 MB |
| Qwen2.5-0.5B | 2 × 24 × 2 × 64 × 4 = **24 KB** | 50 MB | 352 MB |

For small models on one machine this is modest. With many users, long contexts and bigger models it becomes the
largest thing in memory: a 7B model with a 32k context needs gigabytes per conversation. That is why Part III spends
two chapters on managing the cache (sharing it between requests with the same prefix in Chapter 7, packing many
users' caches into one batch in Chapter 8), and why Ember's plan for GPUs keeps sleeping conversations' caches in CPU
RAM (Chapter 26). Chapter 17 then splits the cache into blocks that users can share, and Chapter 18 reads those
blocks from a GPU kernel.

The cache starts small and grows when needed. Growing to at least double the old size means a long conversation
pays for a few copies, not one per token:

```python
def ensure_capacity(self, n: int, limit: int) -> None:
    if n <= self.max_seq:
        return
    new = min(max(n, 2 * self.max_seq), limit)
    if new < n:
        raise ValueError(f"Context full: need {n} positions, limit is {limit}")
    ...
```

## 2.9 The MLP: SwiGLU

After attention has mixed in information from other tokens, the MLP works on each token alone. Llama-family models
use **SwiGLU**: two projections up to the wider MLP size, one of them passed through the SiLU function and used as a
gate on the other, then one projection back down:

$$
\operatorname{MLP}(x) = W_{\text{down}}\big(\operatorname{SiLU}(W_{\text{gate}}\,x) \odot W_{\text{up}}\,x\big),
\qquad \operatorname{SiLU}(z) = \frac{z}{1 + e^{-z}}
$$

```python
@staticmethod
def _mlp(x: torch.Tensor, L: LayerWeights) -> torch.Tensor:
    # SwiGLU: a "gate" decides, per hidden unit, how much of "up" passes.
    gate, up = linear(x, L.w_gate_up).chunk(2, dim=-1)
    return linear(F.silu(gate) * up, L.w_down)
```

The code reads `w_gate_up`, one matrix, not two. In the first version these were separate; Chapter 6 stacks gate and
up into one matrix (and Q, K and V into another), because one big matmul runs faster than two smaller ones reading
the same input. It is a small change with no effect on the result, and the kind that is easy to make once a
correctness test exists.

## 2.10 The end of the pass: only the last token's scores

After the last layer, a final RMSNorm and the output matrix turn each token's vector into 49,152 (or 151,936) logits.
During generation only the **last** token's logits are needed: those are the scores for what comes next. The earlier
positions' logits would be thrown away, so Ember doesn't compute them:

```python
if all_logits:
    assert len(seqs) == 1, "all_logits is only supported for a single sequence"
else:
    # Row index of each sequence's last token in the stacked matrix.
    last = torch.tensor(lens).cumsum(0) - 1
    x = x[last]
x = rms_norm(x, self.final_norm, eps)
return linear(x, self.lm_head).float()
```

For a 500-token prompt on Qwen2.5-0.5B, the full logits would be a 500 × 151,936 matmul, about 136 GFLOP and 300 MB
of output, to keep a single row. Skipping it is free speed. `all_logits=True` remains for the tests, which compare
every position.

## 2.11 Proving it right

A hand-written transformer can be subtly wrong and still produce plausible text: a sign flip in RoPE, the wrong
pairing of RoPE elements, query heads mapped to the wrong KV group, a missing bias. Reading the output and judging
whether it "sounds right" catches none of these. So before any optimisation, the build log set a plan (Step 5) to
compare Ember against the reference implementation, Hugging Face `transformers`, number by number:

1. Feed the same prompt to both and compare the **logits at every position**. Float rounding should give a maximum
   difference around $10^{-4}$, not $10^{-1}$.
2. Check that the **top-1 predicted token** matches at every position.
3. Check that the **KV cache works**: process the prompt in two halves (the second half reading the cache the first
   half wrote) and confirm the result equals one big pass.

The test is `tests/test_correctness.py`. Its core:

```python
def test_logits_match_reference():
    ours, tokens, ref_logits = _ours_and_ref()
    our_logits = ours.forward(tokens, ours.new_cache(), start=0, all_logits=True)
    diff = (our_logits - ref_logits).abs().max().item()
    agree = (our_logits.argmax(-1) == ref_logits.argmax(-1)).float().mean().item()
    assert diff < 1e-2, diff
    assert agree == 1.0


def test_kv_cache_matches_full_pass():
    ours, tokens, _ = _ours_and_ref()
    full = ours.forward(tokens, ours.new_cache(), start=0)          # one pass
    cache = ours.new_cache()
    half = len(tokens) // 2
    ours.forward(tokens[:half], cache, start=0)                     # first half
    split = ours.forward(tokens[half:], cache, start=half)          # uses cache
    diff = (full - split).abs().max().item()
    assert diff < 1e-3, diff
```

The prompt is short and checkable, "The capital of France is Paris. The capital of Japan is", and both models load in
float32 so the only differences left are in the order of floating-point additions.

**Results** (Step 5, and Step 6 for Qwen):

| Model | Max logit difference vs reference | Top-1 agreement | One pass vs two halves via the cache |
|---|---|---|---|
| SmolLM2-135M | **3.1 × 10⁻⁵** | 100% at every position | 3.05 × 10⁻⁵ |
| Qwen2.5-0.5B | **3.19 × 10⁻⁵** | 100% at every position | |

A difference of $3 \times 10^{-5}$ on logits whose values run into the tens is rounding noise: the two
implementations add the same numbers in a slightly different order. Qwen matters as a second model because it
exercises code SmolLM2 doesn't have: the Q/K/V bias, the 7-way query grouping and the larger RoPE base.

The threshold in the test is looser ($10^{-2}$) than the measured result, on purpose. The test has to keep passing
for the same model run through int8 and 4-bit paths later, which can't match to $10^{-5}$. Those paths get their own
stricter measures (top-1 agreement and KL divergence over 512 tokens, Chapter 6).

> **The lesson from Step 5:** build the reference check *before* optimising. Every later speed-up in this book, from
> int8 weights to the Rust kernels to the interleaved 4-bit layout, was re-checked with this same comparison before
> it was allowed in. Several of them failed it the first time.

## 2.12 How fast is it?

The finished Python model, in float32 on the laptop (Step 6, measured with the generation loop of Chapter 3):

| Model | Weights | Prompt processing | Generation | Time to first token |
|---|---|---|---|---|
| SmolLM2-135M | 0.54 GB | 363 tok/s | 19.8 tok/s | 94 ms |
| Qwen2.5-0.5B | 1.98 GB | 149 tok/s | 6.7 tok/s | 269 ms |

Generation is 18–22× slower per token than prompt processing, as Chapter 1 predicted: a prompt reads the weights once
for many tokens, generation reads them once per token. One decode step of SmolLM2 took 41.5 ms, and profiling found
2,682 separate PyTorch operations in it, each with a few microseconds of Python and dispatch overhead. For a model this
small that overhead is a large share of the time. For bigger models the matmuls dominate. Both observations come back:
the first motivates the Rust core of Part IV, the second tells us where to aim it.

## Summary

- `config.json` gives a model's shape; Llama, Mistral, Qwen2/2.5/3 and SmolLM differ only in a few switches. Collect
  stop tokens from both config files.
- The forward pass is: embedding lookup; N layers of `x += Attention(RMSNorm(x))` and `x += MLP(RMSNorm(x))`; final
  RMSNorm; output matrix.
- Attention is softmax of scaled query–key dot products, masked so no token sees the future, mixing values.
- RoPE rotates pairs of query and key elements by position-dependent angles, so attention scores depend on distance.
  Compute the angles in float64, and pair element $i$ with $i + d/2$.
- GQA shares KV heads between groups of query heads; reshaping the queries avoids copying keys and values.
- The KV cache saves every processed token's keys and values: 45 KB per token for SmolLM2, 24 KB for Qwen2.5-0.5B in
  float32.
- Only the last token's logits are needed for generation; skipping the rest saves a large matmul.
- Ember matches Hugging Face to $3 \times 10^{-5}$ with 100% top-1 agreement, and the cached path matches the
  one-pass path. That test guards every later change.

**Next:** Chapter 3 turns text into tokens and scores back into text: the tokenizer, sampling, chat templates and the
generation loop.
