---
title: Tokenizer, sampling and chat templates
summary: Everything around the model that turns it into something you can talk to - text to tokens and back, the chat template each model was trained on, choosing the next token, stopping at the right place, and streaming text that never shows half a character.
---

> **What you'll learn in this chapter**
>
> - How text becomes token IDs (byte-level BPE) and why the same sentence costs different numbers of tokens in different models
> - What a chat template is, why it is a small program shipped with the model, and why getting it wrong makes a model dumber
> - How a sampler turns 151,936 scores into one token: greedy, temperature, top-k, top-p, min-p and repetition penalty, in the order that matters
> - The generation loop: prefill in chunks, decode one token at a time, and the four ways a reply ends
> - Why streaming text one token at a time shows broken characters, and the small sliding-window fix
> - Stop strings that never leak into the output

> **Key concepts**
>
> - **Token:** the unit a model reads and writes; a word, part of a word, a punctuation mark or a byte.
> - **BPE (byte-pair encoding):** a tokenizer built by repeatedly merging the most common adjacent pair of symbols.
> - **Special token:** a token with a job rather than a meaning, like `<|im_start|>` or `<|im_end|>`.
> - **Chat template:** the exact text format a chat model was trained on, written as a Jinja program.
> - **Sampling:** choosing the next token from the model's scores, either always the best one (greedy) or at random
>   in proportion to probability.
> - **TTFT (time to first token):** how long a user waits before anything appears; for a fresh request it is the
>   prefill time.

## 3.1 The model only speaks in numbers

Chapter 2 built a function from token IDs to scores. To chat with it, four more things are needed, and the build log
listed them before writing any of them (Step 6):

1. **A tokenizer** to turn text into IDs, and IDs back into text.
2. **The chat template** to format a conversation exactly as the model saw conversations in training.
3. **A sampler** to pick one token from the scores.
4. **A generation loop** to run prefill, then decode one token at a time until something says stop.

None of these does heavy arithmetic, and none of them shows up in a profile. Every one of them can still quietly
ruin the output.

## 3.2 Tokenizing: byte-level BPE

All the models in this book use **byte-level BPE**. The idea fits in a paragraph. Start from the 256 possible bytes,
so any text at all can be written down. Scan a large training corpus, find the most frequent adjacent pair of symbols,
and add their merge as a new symbol. Repeat tens of thousands of times. Common words end up as single tokens, rare
words as a few pieces, and anything unusual (an emoji, a word in an unfamiliar script) falls back to individual bytes.
The file `tokenizer.json` holds the vocabulary and the ordered list of merges; encoding a text replays the merges in
that order.

Ember uses the Rust `tokenizers` library to run the merges. Writing BPE by hand is a good exercise but not an
inference problem; the interesting engine work is around it. Here is what the two Part I models make of a few inputs
(the `Ġ` is how byte-level BPE writes a leading space):

| Text | SmolLM2-135M (49k vocabulary) | Qwen2.5-0.5B (152k vocabulary) |
|---|---|---|
| `The capital of Japan is Tokyo.` | 7: `The` `Ġcapital` `Ġof` `ĠJapan` `Ġis` `ĠTokyo` `.` | 7, the same |
| `unbelievably` | 4: `un` `belie` `v` `ably` | 3: `un` `belie` `vably` |
| `KV cache` | 3: `K` `V` `Ġcache` | 2: `KV` `Ġcache` |
| `1234567` | 7, one per digit | 7, one per digit |
| `Héllo 👋🏽` | 9 | 6 |

Three things to notice:

- **Common English costs about one token per word** in both. The bigger vocabulary pays off on rarer words, code and
  other languages: fewer tokens means a shorter sequence, so less compute and a smaller KV cache for the same text.
- **Both split numbers into single digits.** That is a deliberate choice by the model makers (it makes arithmetic
  easier to learn) and a rule the tokenizer has to reproduce exactly. Chapter 12 has to rebuild it from a GGUF file,
  where it is stored as a name, not as code.
- **An emoji can take several tokens**, and none of them is a whole character on its own. Section 3.6 deals with what
  that does to streaming.

`Tokenizer.encode` and `decode` are thin wrappers. The one subtle line is in `encode_chat`:

```python
def encode_chat(self, messages: list[dict]) -> list[int]:
    # The template already inserts any BOS/special tokens as text, so we
    # must not add them a second time here.
    return self.encode(self.apply_chat_template(messages), add_special_tokens=False)
```

Models with a beginning-of-sequence token (Llama has one) would otherwise get it twice: once written by the template
and once added by the tokenizer. A doubled BOS is a classic, silent quality loss.

## 3.3 The chat template

A chat model wasn't trained on "a list of messages". It was trained on text, with the turns marked by special tokens
in one exact layout. For SmolLM2 and Qwen2.5 that layout is ChatML. A system message and the user's "Hi" become:

```
<|im_start|>system
You are helpful.<|im_end|>
<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant

```

The text ends with the start of an assistant turn: that is the **generation prompt**, and the model continues from
it. It writes its answer, then `<|im_end|>`, which is one of the stop tokens from Chapter 2.

The layout isn't fixed in the engine. Each model ships its own as a small **Jinja** program, in
`tokenizer_config.json` (or, in newer models, a separate `chat_template.jinja`), and engines run it. Ember runs it in
a sandboxed Jinja environment, because a template is code that came from a download:

```python
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                    extensions=["jinja2.ext.loopcontrols"])
env.globals["raise_exception"] = _raise
env.globals["strftime_now"] = lambda fmt: datetime.now().strftime(fmt)
self._template = env.from_string(template)
```

The two extra globals are functions real templates call: `raise_exception` to reject a conversation the model can't
handle (two user messages in a row, say), and `strftime_now` so Llama 3's template can write today's date into its
system prompt.

Templates do more than add markers. Qwen2.5's inserts a default system message when the conversation has none. Give
it only "Hi" and the model sees:

```
<|im_start|>system
You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
<|im_start|>user
Hi<|im_end|>
<|im_start|>assistant

```

An engine that formats chats itself, with its own idea of the layout, would drop that line and change the model's
behaviour without anyone noticing.

**The check:** Ember's rendered templates were compared against Hugging Face's `apply_chat_template` for both models:
**token-for-token identical**. Using the wrong format doesn't produce an error. It produces a model that is noticeably
worse at following instructions, which is far harder to spot.

## 3.4 Sampling: from scores to one token

The forward pass ends with one logit per vocabulary entry. Softmax turns logits $z$ into probabilities:

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

The sampler's job is to pick one token from that distribution. `engine/sampler.py` is 91 lines and does it in the
order most engines (Hugging Face, vLLM, llama.cpp) use, because the order changes the result:

> repetition penalty → temperature → top-k → top-p → min-p → random draw

```python
@dataclass
class SamplingParams:
    temperature: float = 0.7      # 0 => greedy (always pick the most likely token)
    top_k: int = 0                # keep only the k most likely tokens (0 = off)
    top_p: float = 1.0            # keep the smallest set whose probability sums to p
    min_p: float = 0.0            # drop tokens less likely than min_p * P(best token)
    repetition_penalty: float = 1.0  # >1 discourages repeating earlier tokens
    max_tokens: int = 512
    stop: list[str] = field(default_factory=list)  # stop when any of these strings appear
    seed: int | None = None
```

Each knob, and what it does to the distribution:

- **Greedy (temperature 0):** always take the highest score. Deterministic, which is what the tests and benchmarks
  use. It also tends to repeat itself in long answers.
- **Temperature $T$:** divide the logits by $T$ before softmax. $T < 1$ sharpens the distribution towards the top
  tokens; $T > 1$ flattens it. $p_i \propto e^{z_i / T}$.
- **Top-k:** keep only the $k$ highest-scoring tokens.
- **Top-p (nucleus):** sort by probability and keep the smallest set whose total reaches $p$. Unlike top-k, the size
  of the set adapts: one obvious next word keeps one token, an open choice keeps many.
- **Min-p:** drop any token less likely than `min_p` × the probability of the best one. A newer, simpler alternative
  to top-p that behaves well at high temperatures.
- **Repetition penalty:** make tokens that have already appeared less likely.

The top-p implementation has one detail worth reading slowly:

```python
sorted_probs, order = torch.sort(probs, descending=True)
cumulative = torch.cumsum(sorted_probs, dim=-1)
# Remove a token if the tokens *before* it already reach top_p.
remove = (cumulative - sorted_probs) > p.top_p
```

The test is on the total *before* each token, not including it. So the token that crosses the threshold is kept, and
the top token is always kept, even if its probability alone exceeds $p$. Get this off by one and `top_p=0.1` can
remove every token.

The repetition penalty also has a trap. The usual description is "divide the logit by the penalty", but dividing a
*negative* logit makes it larger, so the token becomes *more* likely. The fix, used by Hugging Face and the
major engines, is to divide positive logits and multiply negative ones:

```python
# Positive scores are divided, negative ones multiplied:
# both make the token less likely.
logits[seen] = torch.where(vals > 0, vals / self.p.repetition_penalty,
                           vals * self.p.repetition_penalty)
```

The sampler exposes the full distribution it draws from (`distribution()`), not just the token it picks. That looks
like an unnecessary extra at this point. Chapter 9 needs it: speculative decoding decides which guessed tokens to keep
by comparing two models' exact sampling distributions, and it is only correct if those are the distributions the
sampler really uses, after every knob above.

## 3.5 The generation loop

The loop itself is short. Prefill the prompt, then repeat: feed the last token, sample, check for the end.

```
prompt ids ──► PREFILL (many tokens per forward pass, fills KV cache)
                   │
                   ▼
           ┌─► logits ─► sampler ─► new token ─► stop? ─► done
           │                              │
           └──── DECODE (1 token per forward pass) ◄┘
```

Two decisions in it are worth explaining.

**Prefill runs in chunks of 256 tokens**, not the whole prompt at once. A 4,000-token prompt in one pass would build a
4,000 × 4,000 attention score matrix per head and hold large intermediate activations. In chunks, memory stays
bounded and the speed per token is almost the same. The KV cache makes chunking free: chunk two simply starts at
position 256 and reads the keys chunk one wrote, which is the split-prompt test from Chapter 2.

**The first generated token comes from prefill.** The logits after the last prompt token are the scores for the first
token of the answer, so there's no extra forward pass to start decoding. That is why the time to first token (TTFT)
for a new request is essentially the prefill time, and why the decode speed is counted over the *remaining* tokens:

```python
@property
def decode_tps(self) -> float:
    # The first completion token comes from prefill, so decode produced n-1.
    n = self.completion_tokens - 1
    return n / self.decode_seconds if self.decode_seconds and n > 0 else 0.0
```

Today the loop lives in `engine/batch.py` and is driven by the scheduler of Chapter 8, which runs many sequences in
one step. The per-sequence logic hasn't changed. Each step, a sequence hands over the tokens to feed (a prompt chunk,
or the one token sampled last time), and gets back its logits:

```python
def next_tokens(self, budget: int) -> list[int]:
    """Tokens to feed this step: a prompt chunk, or the last sampled token."""
    if self.prefilling:
        return self.prompt[self.computed:self.computed + budget]
    return [self.history[-1]]          # sampled last step, not yet in the cache

def advance(self, n_fed: int, logits: torch.Tensor) -> None:
    """Called after the forward pass with this sequence's last-token logits."""
    self.computed += n_fed
    if self.prefilling:
        return                         # mid-prompt chunk: logits aren't needed yet
    if self.t_first is None:
        self.t_first = time.perf_counter()
        self.stats.prefill_seconds = self.t_first - self.t_arrival
    self._accept(self.sampler(logits, self.history))
```

A reply ends in one of four ways:

1. **A stop token** (from both config files, Chapter 2): `finish_reason = "stop"`. The token itself is never shown.
2. **A stop string** the caller asked for, like `"\n\nUser:"`: also `"stop"`, with the text cut just before it.
3. **`max_tokens`** reached: `finish_reason = "length"`.
4. **The context is full.** A sequence's answer is capped at `max_tokens` or the room left in the context, whichever
   is smaller (`self.max_new = min(params.max_tokens, max_seq - len(prompt_ids))`), so reaching the end of the
   context also ends with `"length"`. A prompt that doesn't fit at all is refused before it starts (HTTP 400 from the
   server). Ember never silently drops the start of a conversation to make room.

## 3.6 Streaming without broken characters

Streaming means sending text as it is generated, token by token. The obvious way, decoding each new token on its own
and printing it, breaks on two kinds of input. Here is Qwen2.5 tokenizing `"Hi 👋🏽 there"`, and what each token
decodes to on its own:

| Token | BPE piece | Decoded alone | Ember's stream emits |
|---|---|---|---|
| 13048 | `Hi` | `Hi` | `Hi` |
| 61804 | `ĠðŁĳ` | ` �` | *(nothing yet)* |
| 233 | `ĭ` | `�` | ` 👋` |
| 145375 | `ðŁı½` | `🏽` | `🏽` |
| 1052 | `Ġthere` | ` there` | ` there` |

The waving hand is four bytes in UTF-8, and BPE split them across two tokens. Each half on its own is an incomplete
UTF-8 sequence, which decodes to the replacement character `�`. Print token by token and the user sees two `�`
instead of a hand. The second problem is quieter: some tokenizers decide how to render a space from the neighbouring
tokens, so `decode([a]) + decode([b])` isn't always `decode([a, b])`.

The fix, used by Hugging Face's text-generation server and vLLM in much the same form, is to decode a small sliding
window and only emit text once it is complete:

```python
class StreamDecoder:
    def __init__(self, tokenizer: Tokenizer):
        self.tk = tokenizer
        self.ids: list[int] = []
        self.prefix_offset = 0   # start of the window used as left context
        self.read_offset = 0     # tokens up to here have been emitted as text

    def push(self, token_id: int) -> str:
        self.ids.append(token_id)
        prefix = self.tk.decode(self.ids[self.prefix_offset:self.read_offset])
        full = self.tk.decode(self.ids[self.prefix_offset:])
        if full.endswith("�") or len(full) <= len(prefix):
            return ""  # incomplete character: wait for more tokens
        self.prefix_offset = self.read_offset
        self.read_offset = len(self.ids)
        return full[len(prefix):]
```

Each call decodes the window twice, with and without the new tokens, and emits the difference. If the window ends in
`�`, the character isn't finished, so nothing is emitted and the next token tries again. The window only ever covers
the last few tokens, so the cost doesn't grow with the length of the answer.

**The check:** the decoder streams `"Héllo 👋🏽 世界 — naïve café"` one token at a time and reproduces it exactly,
including the multi-token emoji and the skin-tone modifier.

## 3.7 Stop strings that don't leak

A stop string has the same problem at a larger scale. Say the caller stops on `"User:"`. The model writes `"Us"` in
one token and `"er:"` in the next. If `"Us"` was already streamed to the user, the stop string has leaked half of
itself before it was recognised.

So when stop strings are set, a sequence holds back the last few characters of its text, as many as the longest stop
string minus one, until it knows they are not the start of one:

```python
self.stops = [s for s in params.stop if s]
self.hold = max((len(s) for s in self.stops), default=1) - 1
...
# Stop strings: if one appears, cut the text right before it.
if self.stops:
    window = max(0, self.sent - self.hold)
    hits = [i for i in (self.text.find(s, window) for s in self.stops) if i != -1]
    if hits:
        self.text = self.text[:min(hits)]
        return self._finish("stop")
# Hold back the last few characters: they might be the start of a stop string.
safe = len(self.text) - self.hold if self.stops else len(self.text)
if safe > self.sent:
    self._emit(Chunk(self.text[self.sent:safe], token_id=token))
    self.sent = safe
```

The search only looks at the new text plus the held-back tail (`window`), so it stays cheap however long the answer
gets. When the reply finishes for any reason, whatever was held back is sent with the final chunk.

## 3.8 First conversations

With the four pieces in place, `python -m engine chat --stats` gives an interactive chat, printing the speed after
each reply. The first measurements, float32 and greedy (Step 6):

| Model | Weights | Prefill | Decode | Time to first token |
|---|---|---|---|---|
| SmolLM2-135M | 0.54 GB | 363 tok/s | 19.8 tok/s | 94 ms |
| Qwen2.5-0.5B | 1.98 GB | 149 tok/s | 6.7 tok/s | 269 ms |

The build log made three observations at this point:

- **Prefill is ~20× faster per token than decode**, exactly the split Chapter 1 predicted: the same weights, reused
  for many tokens in prefill, read again for every single token in decode.
- **Qwen's decode is slow.** 6.7 tok/s reads 13 GB/s of weights, below what the laptop's memory can deliver. Two
  causes: float32 doubles the bytes compared with the bfloat16 the model was stored in, and Python overhead adds to
  every step. Both are targets for Parts III and IV.
- **The 0.5B model is sometimes simply wrong.** The build log quotes one wrong answer, "KVS = Key-Value Store". That
  is the model's knowledge, not an engine bug; the logits match the reference to $3 \times 10^{-5}$. Better answers
  need a bigger model, and a bigger model needs quantization to fit (Chapter 6).

That last point is a habit worth keeping: when output looks bad, the correctness test says whether to look in the
engine or in the model.

## Summary

- Byte-level BPE turns any text into tokens by replaying learned merges; bigger vocabularies give shorter sequences.
  Don't add special tokens twice.
- The chat template is a Jinja program shipped with the model. Run the model's own template (sandboxed), and check it
  token for token against the reference. Templates can add content, like Qwen's default system prompt.
- The sampler applies repetition penalty, temperature, top-k, top-p and min-p in that order. Keep the token that
  crosses the top-p threshold; penalise negative logits by multiplying.
- Prefill runs in 256-token chunks; the first answer token comes from prefill, so TTFT ≈ prefill time.
- A reply ends on a stop token, a stop string, `max_tokens`, or a full context.
- Stream by decoding a sliding window and holding back incomplete characters; hold back possible stop-string prefixes
  too.
- First results: 19.8 tok/s (SmolLM2-135M) and 6.7 tok/s (Qwen2.5-0.5B) decode in float32.

**Next:** Chapter 4 puts the engine behind an OpenAI-compatible HTTP API, so any existing client can talk to it.
