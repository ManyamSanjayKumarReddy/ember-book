---
title: Prefix caching
summary: Keeping finished requests' KV caches and reusing them when a new prompt starts the same way - why it is exactly correct, the simplest design that works, the tests (and the three bugs that were in the tests), and a six-turn conversation that went from 54 seconds of waiting to under 6.
---

> **What you'll learn in this chapter**
>
> - Why every chat engine without prefix caching gets slower with each turn of a conversation
> - The one property of causal attention that makes reusing another request's KV cache exactly correct
> - A complete prefix cache in about 100 lines: longest common prefix, reuse in place or copy, LRU eviction
> - Why the last prompt token is always recomputed
> - A subtle risk (re-tokenized replies) that turned out not to happen, and how that was measured
> - Testing lessons from three failed test runs that were all bugs in the tests
> - The measured result: waiting time per turn that stays flat instead of growing

> **Key concepts**
>
> - **Prefix / longest common prefix (LCP):** the start of a token list; how many tokens two lists share before
>   they first differ.
> - **Prefix caching:** keeping a finished request's KV cache and reusing it when a new prompt starts the same way.
> - **Causality:** a token's keys and values depend only on the tokens before it.
> - **Cache hit / cached tokens:** a stored entry matched; how many prompt tokens were reused instead of computed.
> - **LRU eviction:** when the cache is over its memory budget, drop the least recently used entry.

## 7.1 The problem: every turn starts from zero

In a chat, the prompt for turn $N$ is the prompt for turn $N - 1$, plus the model's reply, plus the new user
message. Chapter 6 ended with Qwen2.5-1.5B prefilling at about 45 tokens per second, and an engine that threw away
the KV cache after every reply. Each turn re-processed the whole conversation from token 0. A 2,000-token conversation
meant ~45 s of waiting before every reply, almost all of it recomputing work the engine had already done one turn
earlier.

That isn't a quirk of Ember. Any engine that treats each request independently behaves this way, and since an
OpenAI-style API is stateless (the client resends the whole conversation every time), the engine has to *notice*
that it has seen most of the prompt before.

## 7.2 Why reuse is exactly correct

The fact that makes it possible is the causal mask from Chapter 2. The key and value stored for position $p$ depend
only on tokens $0 \ldots p$: a token never looks ahead. So if a new prompt starts with exactly the same tokens as
something already processed, the cache entries for that shared start are not approximately right, they are *the same
numbers* the new request would compute. They can be reused as they are.

```
new prompt:   [system][user 1][reply 1][user 2]
cached entry: [system][user 1][reply 1]            ← longest common prefix (LCP)
                                       └── only this part needs prefill
```

Prefill then runs only on the tokens after the shared part, starting at the position where it ends. That is the
split-prompt test from Chapter 2, across requests instead of within one: the second half of a prompt reading the
cache the first half wrote.

## 7.3 The design

The plan (Step 18), written before coding:

1. **After each generation, keep its KV cache** together with the exact list of tokens it holds: prompt plus reply.
2. **On a new request, find the stored entry with the longest common prefix** with the new prompt, and prefill only
   the tokens after it.
3. **Reuse in place or copy.** If the new prompt continues most of an entry (the usual chat turn), take that cache
   over and overwrite its tail. If it only shares a short start, such as two different conversations with the same
   system prompt, *copy* the shared part into a new cache, so the other conversation's entry stays usable.
4. **Always recompute the last prompt token.** Sampling needs its logits, and only K/V are cached, not logits.
5. **A memory budget with LRU eviction**: 512 MB by default. Qwen2.5-1.5B's KV cache is 57 KB per token in float32
   (2 × 28 layers × 2 KV heads × 128 × 4 bytes), so 512 MB holds at most about 9,000 tokens of conversations (fewer in practice: the budget counts each cache's
   allocated room, not just its filled positions).
6. **Caches that grow.** A reused cache may need more room than it was created with; `ensure_capacity` from
   Chapter 2 doubles it when needed.

The implementation, `engine/prefix_cache.py`, is the simplest form of the idea: a short list of entries, least
recently used first. Finding the best entry is a linear scan:

```python
def acquire(self, prompt: list[int], capacity: int) -> tuple[KVCache, int]:
    """Return (cache, n_reused): a cache whose first n_reused positions already
    hold correct K/V for prompt[:n_reused], with room for `capacity` positions."""
    self.lookups += 1
    best, best_len = None, 0
    for e in self.entries:
        n = common_prefix_len(e.tokens, prompt)
        if n > best_len:
            best, best_len = e, n
    # Sampling needs logits for the last prompt token, and logits aren't
    # cached, so that token is always recomputed.
    reuse = min(best_len, len(prompt) - 1)
    if best is None or reuse == 0:
        return self.model.new_cache(capacity), 0

    self.hits += 1
    if 2 * best_len >= len(best.tokens):
        # The prompt continues most of this entry (typical chat turn):
        # take its cache over; the part after `reuse` will be overwritten.
        self.entries.remove(best)
        cache = best.cache
        cache.length = reuse
        cache.ensure_capacity(capacity, self.model.max_seq)
    else:
        # Only a short shared start (e.g. the same system prompt in another
        # conversation): copy that part so the other entry stays usable.
        cache = best.cache.copy_prefix(reuse, max(capacity, reuse + 1))
        self.entries.remove(best)
        self.entries.append(best)            # mark as recently used
    return cache, reuse
```

The rule for "in place or copy" is a single comparison: if the shared part is at least half of the entry, the new
request is taken to be a continuation of that conversation, and owns the cache from now on. Otherwise the entry is
someone else's conversation that happens to start the same way.

Taking a cache over needs no copy at all: setting `cache.length = reuse` is enough, because the positions after it
will simply be overwritten by the new prefill. The old tail is never read: attention only reads positions below the
current length.

Storing a finished request is the other half:

```python
def release(self, cache: KVCache, tokens: list[int]) -> None:
    """Store a finished cache. `tokens` must be exactly the tokens in cache[:, :len]."""
    if not self.enabled or not tokens:
        return
    # An entry that is a prefix of the new one is now redundant.
    self.entries = [e for e in self.entries
                    if common_prefix_len(e.tokens, tokens) < len(e.tokens)]
    self.entries.append(Entry(list(tokens), cache))
    while self.entries and self.nbytes() > self.max_bytes:
        self.entries.pop(0)                  # evict least recently used
```

When turn 3 is stored, turn 2's entry is a prefix of it and is dropped: everything it could match, turn 3's entry
matches too.

### Consistency, even when things go wrong

The one invariant that matters: **an entry's token list must be exactly the tokens whose K/V are in its cache.** If
the two ever disagree, a later request reuses keys and values computed for different text, and the model's output is
silently wrong. Nothing would crash.

Two decisions guard it. The generation loop returns the cache in a `try/finally`, so it is stored even when the
client disconnects mid-reply. And the tokens stored are `history[:cache.length]`, the history cut at exactly the
number of positions the cache holds, not "the prompt plus whatever was generated", which can be one token longer than
what was fed back through the model when a request stops. A stored entry is consistent after a normal finish, an
error or a cancellation.

### What production engines do

The build log noted where this design sits. vLLM splits the cache into fixed-size blocks and hashes each block's
tokens, so any request can share any block with matching contents. SGLang keeps a radix tree of every cached prefix.
Both scale to thousands of entries and share memory without copying, which paged KV caches make possible. Ember's
"list of entries plus LCP" is the same idea in its simplest form, enough for a handful of conversations on one
machine.

> **Later:** Chapter 17 replaced the list with vLLM's approach on a paged KV cache: fingerprinted blocks, shared by
> requests running at the same time, plus an exact partly filled last block so chat turns still reuse every token.

## 7.4 A risk that didn't happen

There was one subtle risk, written down before measuring. The tokens of a reply *as generated* might not equal the
tokens the chat template produces when it *re-encodes* the reply text next turn. BPE can split the same text in more
than one way, and a model sampling token by token doesn't always choose the split the tokenizer would. If that
happened, the two token lists would diverge partway through the reply, and the cache hit would stop there.

Measured: it didn't happen. For Qwen and SmolLM2, the template re-encodes each reply to *exactly* the tokens that
were generated, and 100% of the cache is reused each turn. Both use byte-level BPE with the special tokens
(`<|im_end|>`) acting as hard boundaries, so a reply's tokenization can't merge with what follows it. It's still the
first thing to check with a new model family.

## 7.5 The tests, and the bugs in them

`tests/test_prefix_cache.py` has five tests:

| Test | Result |
|---|---|
| 3-turn chat, greedy, cache on vs off | **identical text**; turns 2 and 3 reused **33/33** and **62/62** cached tokens |
| Logits with reuse vs without | difference 2.5 × 10⁻⁵ (float rounding only) |
| Two conversations sharing a system prompt | the second *copies* the shared 10 tokens; the first's entry stays intact (34 reused later) |
| Client cancels after 5 tokens | the stored entry is consistent; reusing it gives the correct logits |
| 10 documents, 3-entry budget | keeps 3 entries, 20.7 MB of a 26.4 MB budget |

The first test is the important one: **greedy output with the cache must be identical to output without it.** A cache
that changes the answer, however slightly, is a bug.

Getting there took three failed test runs, and all three failures were bugs in the *tests*:

1. **"At least 70% of the prompt is cached" was wrong for short chats.** The new tokens in each turn (`<|im_end|>`,
   the next user message, `<|im_start|>assistant`) can be 30% or more of a short prompt. The better assertion is the
   exact thing that should hold: *everything in the cache is reused*.
2. **Two prompts were assumed to share exactly the system prompt.** They also shared the next word (" Question").
   Compute expected values; don't assume them.
3. **Token counts were guessed instead of measured.** Printing them would have taken two seconds.

The rule the build log drew from it: when a test fails, first ask whether the test or the code is wrong, and print
real values before changing either.

## 7.6 In the server

The option is `--prefix-cache-mb` (default 512; 0 turns it off). The server reports reuse the way OpenAI reports its
own prompt caching, in `usage.prompt_tokens_details.cached_tokens`, and `/health` shows the number of entries, their
size, hits and lookups:

```python
def usage(stats):
    return {"prompt_tokens": stats.prompt_tokens,
            "completion_tokens": stats.completion_tokens,
            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
            # Same field OpenAI uses for its own prompt caching.
            "prompt_tokens_details": {"cached_tokens": stats.cached_tokens}}
```

Through the API server, two consecutive turns reused 53 of 68 and 87 of 102 prompt tokens. And after a client
cancelled a stream partway through a reply, the next request in that conversation reused **135 of 136** tokens: the
cancelled reply's cache had been stored consistently, as the `try/finally` intended.

## 7.7 The measurement: a six-turn conversation

Step 19 measured the effect on a real conversation: Qwen2.5-1.5B int8, 2 threads, a system prompt and six questions,
replies up to 150 tokens, run once with the prefix cache and once without, on identical prompts
(`experiments/multi_turn_ttft.py`):

| Turn | Prompt tokens | TTFT, cache off | TTFT, cache on | Tokens actually computed | Speed-up |
|---|---|---|---|---|---|
| 1 | 38 | 1.13 s | 1.29 s | 38 | (same; noise) |
| 2 | 211 | 4.01 s | 0.71 s | 24 | 5.6× |
| 3 | 382 | 7.12 s | 0.91 s | 22 | 7.8× |
| 4 | 550 | 10.21 s | 0.94 s | 19 | 10.8× |
| 5 | 715 | 14.60 s | 0.80 s | 16 | 18.2× |
| 6 | 887 | 16.64 s | 1.05 s | 23 | 15.9× |
| **total** | | **53.7 s** | **5.7 s** | | **9.4×** |

Without the cache, the wait grows with the conversation, about 19 ms per token of history: by turn 6 the user waits
16.6 seconds for the first word. With the cache, the wait is **flat**, around a second, and depends only on the size
of the new message. The longer the conversation, the bigger the win.

The build log's summary of the stage: the per-turn cost of a chat went from O(whole conversation) to O(new message).
It is the same idea as the KV cache itself, applied *across* requests instead of across tokens.

## 7.8 The next bottleneck: small prefills

The table hides one more finding. With the cache on, each turn computed only 16–24 new tokens, and that still took
0.7–1.0 s, about as long as *generating* 8–10 tokens one at a time. A prefill of 20 tokens should be much cheaper
than that.

Two costs explain it. Any forward pass reads all 1.78 GB of weights at least once, about 90 ms at 20 GB/s, whatever
the number of tokens. And for more than 4 rows, the int8 kernel of Chapter 6 took its prompt path: *convert every
weight tile to float32*, then call the float matmul. That conversion is about 1.5 billion operations on 2 threads, the
same cost for 20 tokens as for 256. Fine for long prompts, wasteful for short ones.

The fix is a kernel for **small batches of rows**: read each int8 weight once and apply it to all $M$ rows while it is
in registers. And there was a second, bigger reason to write it: running several users' decode steps together, one
row per user, needs exactly the same kernel. That is the subject of Chapter 8.

## Summary

- Without prefix caching, each chat turn re-processes the whole conversation; the wait grows with every turn.
- A position's keys and values depend only on earlier tokens, so a shared prefix's KV cache is exactly reusable.
- Design: keep finished caches with their token lists; find the longest common prefix; take the cache over when the
  prompt continues it, copy the shared part otherwise; always recompute the last prompt token; LRU eviction under a
  memory budget.
- Invariant: an entry's tokens are exactly what its cache holds. Store caches in `finally`, with
  `history[:cache.length]`.
- Tests: cached output identical to uncached; the failures on the way were test bugs. Print real values before
  changing anything.
- Six turns on Qwen2.5-1.5B int8: 53.7 s of total waiting became 5.7 s (9.4×); per-turn TTFT flat at about a second.
- Next bottleneck: small prefills pay full-matrix costs; a small-batch kernel fixes it and enables batching.

**Next:** Chapter 8 runs many users at once in one forward pass: continuous batching.
