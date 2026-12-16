---
title: "Many users at once: batched decode, a paged KV cache and a block prefix cache"
summary: Why two users decoding together were 5× slower than one, all layers in Rust for several users in one pass over the weights, a hole in a safety check found by a test, the KV cache split into blocks of 16 positions with copy-on-write sharing, admission control, and a prefix cache of fingerprinted blocks that running requests share - all checked for correctness, with the speed measurements still to come.
---

> **What you'll learn in this chapter**
>
> - Why reading the code before measuring can point straight at the problem, and why you still measure
> - Running several users through every layer in one call: what is shared and what stays per user
> - How "bit-identical" becomes a test you can actually pass, and when it can't be
> - A safety check that looked automatic and wasn't (aliasing)
> - The paged KV cache: a pool of blocks, block tables, reference counts and copy-on-write
> - Admission control: never letting a step run out of memory halfway
> - A prefix cache made of fingerprinted blocks, shared even by requests running at the same time
> - Isolating the thing being tested, from a test that failed by 5e-5

> **Key concepts**
>
> - **Batched decode (many users):** several users' next tokens computed in one pass over the weights. Each user
>   (*sequence*) keeps its own KV cache and position; only the matmuls are shared.
> - **Bit-identical:** two results equal in every bit, not just close. Expected when the same arithmetic runs in the
>   same order.
> - **Aliasing:** two names (here two arrays) for the same memory. Writing through both at once corrupts it.
> - **Paged KV cache, block (page), block table, pool:** the KV cache split into fixed blocks of 16 positions from
>   one shared pool. Each request lists its blocks in a *block table*, like an operating system's page table.
> - **Fragmentation:** free memory cut into pieces too small to use. Equal-size blocks avoid it.
> - **Reference count, copy-on-write:** how many requests use a block; a shared block is copied only when someone
>   must write into it.
> - **Block fingerprint, automatic prefix caching:** a short code for a block's tokens and everything before them;
>   equal codes mean equal keys/values, so blocks can be found and shared by code.
> - **Admission control:** deciding when a waiting request may start, so running ones never run out of memory.

This chapter covers engine Steps 50–54, the CPU half of Stage 9 after the prompt work of Chapter 15. It is written
the day the code was finished, on a laptop busy with other work, so **every result here is about correctness.** The
speed measurements need an idle, cool, plugged-in laptop (Appendix D) and are listed at the end as still to do. Where
a number would be tempting to guess, the chapter says "not measured".

## 17.1 The question: does total speed grow with users?

Chapter 8 showed the principle with int8 weights. Decode reads every weight once per step and is limited by memory
speed, so a step for 4 users reads the same weights as a step for 1, and total throughput grew 2.8–3.1× at 8 users.
The vision's feature **F33** asks for the same with the 4-bit weights of Chapters 13–15: *one pass over the weights
serves every user in the batch, so total tok/s grows with users.*

The plan for Step 50 was the usual one: measure first. A new script, `experiments/batched_decode.py`, does this:

- gives B users (1, 2, 4, 8) each their own 128-token prompt;
- times 32 decode steps with all of them in one forward pass per step;
- reports total tok/s (everyone together) and per-user tok/s;
- runs llama.cpp on the same work through its low-level C API: one `llama_batch` per step, with one *sequence id*
  per user and `n_seq_max = B`. That is what `llama-server -np B` does with B parallel slots.

## 17.2 Reading the code first

Before running it, reading the code gave a strong guess:

- **The 4-bit kernel is already batched.** `linear_q4k_x8` (Chapter 15) processes each group of 8 weight rows for
  every input row before moving on. The weights come from RAM once, whatever the number of users.
- **The layer isn't.** `forward_batch` used the fast all-layers-in-Rust call (Chapter 14's one call per token) only
  for **one** sequence. With two or more it fell back to the per-layer Python path of Chapter 8: PyTorch attention per
  sequence, and dozens of small calls per layer.

Then a smoke run, two decode steps, one round, with the laptop busy. It was only meant to check that the script works:

| total tok/s (smoke run, not a measurement) | 1 user | 2 users |
|---|---|---|
| Ember, batched (per-layer Python path) | 16.8 | **3.3** |
| Ember, 2 separate one-user passes | 17.0 | 18.7 |
| llama.cpp | 20.9 | 36.2 |

Even with that much noise the direction can't be noise. llama.cpp nearly doubles its total with a second user. Ember's
batched path was **5× slower than one user**, so batching was worse than not batching. The real measurement (1, 2, 4,
8 users, three interleaved rounds) waits for an idle laptop. The fix doesn't need to wait.

## 17.3 All layers in Rust, for several users at once

Step 51 extends the one-call-per-token Rust stack from one sequence to several. The users' new rows are stacked into
one matrix `x [rows, d]`: user 0's rows, then user 1's, and so on. Each user brings its own position and KV cache.

What is shared and what isn't:

| Part of a layer | Shared by all users? | Why |
|---|---|---|
| RMSNorm, the four matmuls (QKV, O, gate+up, down), SiLU | **yes**, one call on all rows | this is where the weights are read; reading them once is the whole point |
| RoPE | per row | each row has its own position; the cos/sin tables were already per row |
| writing keys and values | per user | into that user's cache |
| attention | per user | each user sees only its own keys |

One detail decides whether attention scales. For decode, Chapter 13 already split attention into one task per
(row, head) so that every core helps, instead of one core per sequence. With several users, the tasks of **all**
users go into **one** job on the spinning pool (Chapter 14), so users' attention doesn't run one after the other.
Prompt chunks keep Chapter 11's block path.

```rust
// rust/src/layer.rs (Step 51): one user's part of a batched call
pub struct SeqCache<'a> {
    pub t: usize,          // its new rows, together in x after the previous users' rows
    pub start: usize,      // the position of the first of them
    pub pool: usize,       // (Step 52) which pool of blocks holds its keys and values
    pub table: &'a [i32],  // (Step 52) its blocks, in order
}
```

A single user is simply a batch of one, the same design as Chapter 8. So the old one-user call is now a one-line
wrapper, and every one-user test also tests the batched code.

## 17.4 Checking it: bit-identical, and a hole in a safety check

**Batched against alone.** In the Rust unit test, 4 users at different positions, one of them with a 6-row prompt
chunk, ran in one call and then one at a time. Outputs and caches agree within 1e-5. Through the whole model:

| Check | Result |
|---|---|
| SmolLM-135M int8, 5 users at different positions × 6 steps, batched vs alone | max relative difference 6.3e-7 |
| the same, Rust batched vs PyTorch batched | 1.6e-6 |
| Qwen2.5-1.5B Q4_K_M, 3 decoding users in one call vs alone | **bit-identical** |
| the same, a 40-token prompt chunk + 2 decoding users vs alone | prompt user bit-identical; decoding users KL 2.6e-5 and 1.8e-4, same top token |

Why can decode batches be bit-identical? Each row's input is rounded to int8 on its own (Chapter 13's W4A8), and with
up to 4 rows the same kernel runs whether a row is alone or in company. So every float is added in the same order.

Why is the mixed batch *not* bit-identical? With 43 rows in the call, the Q6_K matrices switch from the row kernel to
the tiled prompt kernel. That's the same math with floats added in another order. KL 1.8e-4 is 20× below what nudging
the input by 1e-6 does to the PyTorch path itself (Chapter 13's nudge test). The test therefore asks for exact
equality where the arithmetic is the same, and a KL bound where it isn't. Expecting bit-identical results everywhere
would have been wrong; accepting "close" everywhere would have hidden real bugs.

**The hole.** One test checked that passing the same cache twice, as two "users", is refused. Two users writing into
one cache at once would corrupt it silently. The test failed: **nothing refused it.**

The numpy bindings for Rust (Chapter 10) track borrows per array object. But `tensor.numpy()` makes a *new* array
object each time, over the same memory, so the borrow check saw two different arrays. That is *aliasing*: two names
for one piece of memory. The fix compares the memory ranges of all caches before anything is written:

```rust
// rust/src/python.rs: refuse arrays whose memory overlaps
let mut spans: Vec<(usize, usize)> = arrays.map(|(at, n)| (at, at + n * 4)).collect();
spans.sort_unstable();
if spans.windows(2).any(|w| w[1].0 < w[0].1) {
    return Err(PyValueError::new_err("two of the KV caches share memory (one cache passed twice?)"));
}
```

Lesson: a check that *looks* automatic isn't tested until a test tries to break it.

## 17.5 Why page the KV cache now

Chapter 8 left paged KV out on purpose: Ember's per-sequence caches had no measured problem on a CPU, and the rule was
*measure first, add complexity only when numbers demand it.* So why now? Not because of a CPU measurement. It's
because the next stages depend on it:

- **Sharing among running users.** With one tensor per request, two users with the same long system prompt can't
  point at the same memory. With blocks they can.
- **Sleep and wake (Stage 10)** copies a conversation's KV cache out of GPU memory and back. With blocks, it copies
  exactly the blocks in use.
- **The GPU (Stage 9's GPU part)** needs the same layout for its attention kernels. Building and testing it on the
  CPU first is cheaper than on a rented GPU.
- **The worst case was allocated up front.** Each request reserved prompt + `max_tokens` positions, so a request
  asking for 4,096 tokens reserved them all even if it stopped after 20.

The honest framing is that this is foundation work. Its speed cost on the CPU must be measured, and is listed at the
end.

## 17.6 The layout, and why a plain cache is a special case

The KV memory becomes one **pool** of **blocks**. Each block holds 16 positions, vLLM's default:

```
pool k, v:  [blocks, layers, 16, kv_heads, head_dim]
position p of a request:  slot p % 16 of block table[p // 16]
```

Two choices here:

- **One block holds all layers** for its 16 positions. A conversation's memory then moves as whole contiguous blocks,
  which is what sleep (Stage 10) will copy. vLLM keeps one pool per layer instead, which suits a GPU kernel per layer.
  Here the Rust stack runs all layers in one call, and sleep is the goal.
- **A plain cache is a pool of one block.** The old per-request cache `[layers, max_seq, kv_heads, head_dim]` has
  exactly the memory layout of `[1 block, layers, max_seq positions, ...]`. So Step 52 changed the Rust code first,
  to read through block tables, while Python kept passing plain caches as one big block each. Nothing else had to
  change at the same time.

The attention loops must not pay a division per key. `offsets` walks the table block by block, so within a block the
positions are contiguous, just as before:

```rust
// rust/src/layer.rs (Step 52): where positions 0..n of one layer start, block by block
fn offsets(&self, n: usize) -> impl Iterator<Item = usize> + '_ {
    let (bs, kvd) = (self.bs, self.kvd);
    self.table[..n.div_ceil(bs)].iter().enumerate().flat_map(move |(b, &blk)| {
        let base = (blk as usize * self.n_layers + self.layer) * bs * kvd;
        (0..bs.min(n - b * bs)).map(move |o| base + o * kvd)
    })
}
```

Before anything is written, the call checks three things:
- every table entry lies inside the pool;
- each table is long enough for its positions;
- no two sequences write the same (pool, block, slot).

The last one is the backstop for sharing: a shared block may be read by many sequences but written by none.

**Test:** four sequences, each scattered over random blocks of a shared pool, with blocks of 4 positions so that even
a 6-token sequence spans 2–3 blocks. They were compared with the same sequences in plain caches. Outputs and every
cached key and value are **bit-identical**: the same additions in the same order, only the addresses differ. The three
kinds of bad table are refused and change nothing.

## 17.7 The pool, block tables and copy-on-write

Step 53 moved the engine itself onto blocks. Each model gets one `BlockPool`, sized by `--kv-cache-mb` (default
2,048):

- **`torch.empty`, not `torch.zeros`.** The operating system only gives memory to pages that are written, so a 2 GB
  pool costs nothing until it fills. Free blocks are reused most-recent-first, which keeps the memory actually
  touched small.
- **A reference count per block.** A block returns to the free list when its count drops to 0.
- **`KVCache` becomes a block table.** It takes blocks only as positions are written, never copies anything to grow,
  and gives its blocks back when it is dropped.

Sharing is where it gets interesting. `copy_prefix` no longer copies: the new cache simply lists the same blocks, and
their counts go up. What if one of them then writes? **Copy-on-write**: before a step writes into a block that someone
else also uses, that block is copied, and only that block:

```python
# engine/model.py, KVCache.prepare_write (Steps 53-54), simplified
while len(self.blocks) * BLOCK_SIZE < end:          # blocks on demand
    self.blocks.append(pool.alloc())
for i in range(start // BLOCK_SIZE, blocks_for(end)):
    b = self.blocks[i]
    if self._must_copy(b):                          # shared, or a cached block (17.9)
        own = pool.alloc()
        pool.k[own], pool.v[own] = pool.k[b], pool.v[b]
        pool.release(b)
        self.blocks[i] = own
```

Every forward pass calls this for every sequence before the Rust stack or the PyTorch path runs. The PyTorch path
(bfloat16 models, int8 prompt chunks) writes and gathers through the table too.

## 17.8 Admission control

A pool can run out. If that happened halfway through a step, some users would have their new keys written and others
wouldn't. Step 53 makes it impossible instead:

- **At submit:** a request that could never fit (prompt + `max_tokens` larger than the whole pool) is refused at once,
  with a message naming `--kv-cache-mb`.
- **At admission:** a waiting request starts only if the pool can hold *every running request at its maximum length*
  plus this one. Otherwise it waits until others finish.

This is conservative. It still reserves the worst case, like the old up-front allocation. vLLM is more optimistic: it
admits more requests and **preempts** one (pauses it and frees its blocks) if the pool fills. That is worth doing once
many users with long `max_tokens` are the limit, and it is noted as future work.

Two problems turned up while writing the admission code, both by reading it rather than from a failing test:

- **A finished request kept its memory.** After a request ended, `seq.cache` still pointed at its cache. Evicting the
  prefix-cache entry would not free the blocks for as long as the caller held the Sequence object (tests do, and so
  does a server handler). `_retire` now drops the reference.
- **A possible hang.** If nothing is running and the waiting request still can't fit, waiting would last forever.
  That can only mean blocks are held outside the engine, so it is now an error that says so.

**Tests** (`tests/test_paged_kv.py`, SmolLM-135M):

| Test | Result |
|---|---|
| 3 caches of 37, 57 and 77 positions | hold exactly 12 blocks; all 12 come back when dropped |
| B shares A's first 20 positions, then writes different tokens | A's keys unchanged; only the block B writes into is copied; B's logits bit-identical to unshared blocks |
| a 9-block pool, 4 requests needing up to 4 blocks each | at most 2 ran at once, the others waited; 4/4 same text as alone; all 9 blocks free after |
| a request bigger than the pool | refused at submit with the message |

### A test that failed by 5e-5

The copy-on-write test first compared B against a "fresh" cache that had computed its first 20 positions in a
**20-token** chunk. A had computed them inside a **40-token** chunk. The logits differed by 5e-5, and for a moment that
looked like a paging bug.

It wasn't. A different matmul size adds floats in a different order, which is the same tiny difference any prefix
reuse shows (Chapter 7 allows 1e-3). Building the fresh cache the same way as A (a 40-token chunk, then rolled back to
20) gave a difference of exactly **0**. **Isolate the thing being tested:** compare like with like, and the remaining
difference belongs to the feature.

## 17.9 A prefix cache made of fingerprinted blocks

Chapter 7's prefix cache kept a short list of *finished* requests' caches. Two users running at the same time with the
same system prompt computed it twice and held it twice. Step 54 rebuilds the prefix cache on the pool's blocks, the
way vLLM's *automatic prefix caching* does, with one addition.

**Fingerprints.** As soon as a block's 16 positions are computed, it gets a fingerprint: a 128-bit blake2b hash of
the previous block's fingerprint and its own 16 tokens.

```python
# engine/model.py (Step 54)
def block_digest(parent: bytes, tokens) -> bytes:
    return hashlib.blake2b(parent + np.asarray(tokens, dtype=np.int64).tobytes(), digest_size=16).digest()
```

The chain means one fingerprint stands for *every* token from the start up to the end of that block, so equal
fingerprints mean equal keys and values. Python's built-in `hash` would have been simpler, but at 64 bits a
collision is conceivable, and a collision here silently reuses the wrong keys. At 128 bits it isn't a practical
concern.

**Lookup.** A new prompt computes the fingerprints of its own blocks in order. Each one found is shared as it is: no
compute, no copy. Where the walk stops, it looks at the blocks hanging off the last match and shares the one with the
longest common start. That block may be:
- *partly filled*: a finished request's last block;
- *full but differing further on*: another conversation that shares only the system prompt.

This partial match is the addition. Without it, a chat's next turn would reuse only whole blocks and recompute up to
15 tokens. That costs up to about 0.7 s on the 7B model at Chapter 15's prompt speed (20.7 tok/s).

**Who registers what:**
- running requests register each full block right after the step that completes it, so others running at the same
  time can share it;
- a finished request also registers its partly filled last block.

**Memory.** Cached blocks that no request is using wait on an oldest-first list:
- the pool counts them as available, and takes the oldest back when it runs out of free blocks;
- `--prefix-cache-mb` (default 512) caps how much of them is kept, so RAM stays bounded as before;
- there is no separate entry list any more.

**One more copy-on-write rule.** A registered full block must keep exactly the contents its fingerprint promises, so
writing into one requires a copy even when only one request holds it. (That happens when a prompt is cached in full:
its last token is always recomputed, because logits aren't cached.) A registered *partial* block that only one
request holds is simply taken over and unregistered; the request will register a longer version when it finishes.

**Tests:** Chapter 7's tests, adapted, give exactly the same reuse as before, plus two new ones:

| Test | Result |
|---|---|
| 3-turn chat vs no cache | reused 0 / 33 / 62 tokens: **all** the previous turn left, as in Chapter 7; same text |
| B shares only a 10-token system prompt with A | B reused 10 (a partial match of A's first block, then a copy); A reused 34 again, i.e. intact |
| a cancelled generation | its 41 cached tokens reused exactly |
| 10 different documents under a small budget | unused cached blocks stay at the 27.4 MB budget; the newest document is still fully cached |
| new: a prompt differing at position 40 | reused exactly 40: 2 blocks by fingerprint + 8 positions of block 2 |
| new: B arrives while A (same 40-token start) is still running | B reused 32 tokens, **the same physical blocks** as A; same text as alone |

Through the server, the same chat sent twice reports `cached_tokens` 0, then 31 of 32. `/health` now shows the pool
(blocks used, MB) and the cache (cached blocks, idle MB).

## 17.10 What is not measured yet

All of the above is correctness. These are the measurements still owed, each with its command:

1. **Many users** (the point of F33): 1, 2, 4 and 8 users, before and after, against llama.cpp:
   `python experiments/batched_decode.py models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf --unbatched`
2. **The cost of paging for one user.** It adds a little Python per step (block tables, the copy-on-write check), and
   Rust attention now walks blocks through an iterator. Chapter 15's comparison will show whether decode and prompt
   speed moved: `python experiments/vs_llama_cpp_speed.py models/gguf/qwen2.5-1.5b-instruct-q4_k_m.gguf`

The bar, set before measuring as Appendix D asks:
- total tok/s must grow with users (at least 1.6× at 2 users);
- one-user decode and prompt speed must stay within run-to-run noise (±5%) of Chapter 15.

This chapter will be updated with the results.

## Summary

- Reading the code pointed at the problem: the 4-bit kernel was already batched, but 2+ users fell back to a
  per-layer Python path. A smoke run showed 2 batched users 5× slower than one.
- All layers in Rust for several users: matmuls, norms and SiLU once for all rows; RoPE, KV writes and attention per
  user, with all users' decode attention in one parallel job.
- Decode batches are bit-identical to each user alone; a mixed batch differs only by addition order (KL ≤ 2e-4).
- A test that tried to pass one cache twice found that nothing refused it. Overlapping memory is now checked
  explicitly.
- The KV cache is a pool of 16-position blocks, `[blocks, layers, 16, kv_heads, head_dim]`. A plain cache is one big
  block, which let the Rust side change first.
- Blocks are taken on demand, shared by reference count, and copied only on write. Admission control reserves the
  worst case, so no step runs out halfway (preemption is future work).
- The prefix cache is made of fingerprinted blocks, shared by running and later requests, with an exact partial last
  block so chat turns lose nothing.
- Speed is still to be measured, with the bars set in advance.

**Next:** Chapter 18 takes the engine onto a rented GPU, where the paged KV pool from this chapter is read by one
attention kernel for all users. Chapter 22 is the plan all of this belongs to.
