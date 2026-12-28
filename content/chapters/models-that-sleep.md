---
title: "Models that sleep: wake in a fraction of a second, and share one GPU"
summary: Engine Steps 90–97. An idle model gives its GPU memory away and keeps its addresses, so waking is only a copy. Conversations go to RAM and come back one by one. A server that does this by itself, several models taking turns on one GPU, and deep sleep in a file when RAM runs short, on a CPU too. A sleeping 7B answers in 0.54 s (vLLM 0.73, Ollama 4.5). Then a scoreboard with real losses, and a bug it found that took the whole machine down.
---

> **What you'll learn in this chapter**
>
> - What sets the shortest possible wake, and why we measured the link before designing anything
> - How a GPU can take memory away from a program and give other memory back at the same address
> - Why only one of three copies of the 4-bit weights has to move
> - How conversations survive a sleep, and why the copying slowed a busy server until it was done once per step
> - How several models share one GPU: who leaves, who waits, and for how long
> - What changes on a CPU, where the "device" is the RAM itself
> - Where Ember wins against vLLM and Ollama, and where it clearly loses
> - How a rounding rule in a library used up all the RAM of a machine

> **Key concepts**
>
> - **Sleep / wake:** an idle model's weights and conversations leave the GPU for RAM; a request brings them back, in the
>   same process.
> - **Virtual and physical memory:** a program sees addresses. The driver decides which real memory stands behind them,
>   and can change that later.
> - **Pinned memory:** RAM the operating system may not move or swap, so the GPU can copy it at full speed.
> - **Spill / restore:** copying a cached piece of a conversation to RAM instead of forgetting it, and back when it is
>   needed.
> - **Least recently used (LRU):** when room is needed, whatever nobody has asked for longest leaves first.
> - **Turn:** when two busy models don't fit together, each holds the GPU for a while, then the other.
> - **Deep sleep:** the model holds neither GPU memory nor RAM. Its weights and conversations lie in a file.
> - **Page cache:** the RAM Linux uses for files it has read. Linux takes it back when a program needs it.

This chapter covers engine Steps 90–97, all on 22 December 2026. It is the feature Ember is named after: embers stay warm
and relight at once. Most models on a server are idle most of the time, and an idle model still fills its GPU.

vLLM has a sleep mode, but it is off by default, it needs one process per model, and unless it is set up otherwise it forgets every conversation. Ollama
simply unloads an idle model and loads the file again. The goal here: sleep on by default, conversations kept, several
models in one server.

## 25.1 Measure the link first (Step 90)

A wake is a copy from RAM to the GPU, so the shortest possible wake is *bytes ÷ speed of the link*. The plan in the vision
chapter assumed 25 GB/s. The machine disagreed:

| GB/s | to the GPU | to RAM |
|---|---|---|
| pinned RAM | **12.3** | 12.6–13.2 |
| ordinary RAM | 4.6–4.9 | 4.8–5.1 |

This L4 sits on PCIe 3.0, half the speed the targets were built on. And pinning costs 0.6 s per GB, longer than any copy,
so buffers must be pinned once and kept.

**What has to move?** Chapters 20–24 left the 4-bit weights on the GPU in three layouts: the packed original, tinygemm's,
and the one our CUDA kernel reads. Together with the embedding table that is 3.36 GB for a 1.5B model: 0.27 s, slower than
vLLM's whole wake (0.24 s). But two of the three layouts can be rebuilt from the first. The original plus the embedding is
1.43 GB: **0.12 s**.

> **Lesson:** four measurements for \$0.14 replaced an assumption that was wrong by a factor of two, before a line of the
> design was written.

## 25.2 The same address, different memory (Step 91)

Chapter 19 records decode steps as CUDA graphs. A graph replays kernels on the exact addresses it saw. If the weights come
back somewhere else, every graph has to be recorded again.

The way out is a driver feature. A program can reserve a range of GPU addresses, put real memory behind it (*map*), take
the memory away (*unmap*), and later map other memory at the same addresses. The calls cost 1 to 3 ms.

So each model's big tensors live in three such ranges, called arenas:

| arena | holds | on sleep | on wake |
|---|---|---|---|
| base | plain weights and the packed 4-bit original | unmapped | copied from RAM |
| derived | the two other 4-bit layouts | unmapped | rebuilt on the GPU |
| kv | the pool of conversation blocks | unmapped | mapped, empty |

Weights never change. So their copy in RAM is made once, when the model loads, and **going to sleep copies nothing at
all**. Waking copies layer by layer on one GPU stream while a second one rebuilds the layouts of the layers that have
arrived:

| Qwen2.5-1.5B | Ember bf16 | Ember 4-bit | vLLM 4-bit |
|---|---|---|---|
| going to sleep | 9 ms | 20 ms | 210 ms |
| **asleep to first token** | 272 ms | **141 ms** | 233 ms |

The text after waking is the same, the bytes are the same, and no graph is recorded again.

**One case was worse.** Waking *immediately* after sleeping took 261 ms, slower than vLLM's 239. The guess was that the
driver erases freed memory in the background before handing it out again. An idle model never notices. Two models swapping
places would, so the note went into the plan for §25.5.

## 25.3 Conversations survive (Step 92)

After that sleep the weights come back, but every conversation is gone. The next turn of an 8,000-token chat would read all
8,000 tokens again: over half a second of work to rebuild 219 MB that could be copied in about 20 ms.

Chapter 17's paged KV cache makes this easy. Conversations are already cut into blocks of 16 tokens, each found by a
fingerprint of its text. So there is now a second pool with the same fingerprints, in pinned RAM. When the model sleeps,
its blocks are copied there. When a prompt arrives, its blocks are looked up, and only those of *this* conversation come
back.

| 8,000-token chat, asleep, next turn arrives | first token |
|---|---|
| vLLM, plain sleep (reads everything again) * | 784 ms |
| **Ember** | **170 ms** |
| Ember, never slept | 21 ms |

The same pool helps while the model is awake. When the GPU's cache is full, old conversations move to RAM instead of being
dropped. With 40 chats that didn't fit, a returning chat's first token came after 11.7 ms instead of 145.

## 25.4 By itself, and at no cost (Step 93)

A server has to do this alone. After 300 idle seconds the model sleeps. A request wakes it, and the wake starts when the
request arrives, while its text is still being turned into tokens. Through HTTP a sleeping 1.5B answered in **142 ms**.
There is an API to sleep, wake and unload by hand, response headers that say how long a wake took, and a `/metrics` page
for monitoring tools.

Then came the check that matters for something switched on by default: what does it cost a busy server that never sleeps?
**4.9% of its speed**, at 128 users with new prompts.

The suspect was the copying itself, 1.25 GB per round. Moving it to its own GPU stream changed nothing. The real cost was
*starting* the copies: about 5,600 small copy commands of 12 µs each, during which the GPU got no new work. With one save
per step for all requests that ended in it, into neighbouring places in RAM, the cost became **0.0%** (5,539 against 5,538
tok/s).

> **Lesson:** the first comparison had shown sleep mode *faster* by 7–8%. It repeated the same prompts every round, and the
> RAM pool gave them back. A benchmark that always asks the same questions measures the cache.

## 25.5 Several models, one GPU (Step 94)

`serve --model A --model B` now runs any number of models in one process. A request names its model, and a small set of
rules decides the rest:

- **Room:** if the model doesn't fit, idle ones leave, least recently used first.
- **Turns:** if the others are busy, each holds the GPU for 2 seconds at a time. Its unfinished replies are paused, their
  conversations go to RAM, and they continue later with the same text.
- **Fairness:** of the models that do fit together, the one that has used the least GPU time takes the next step. (The first
  version of this rule had a fault that was found and fixed later: §26.8.)

The note from §25.2 paid off here. Memory given up by one model is mapped straight behind the next, without going back to
the driver:

| 1.5B leaves, another 1.5B answers | first token |
|---|---|
| memory freed and allocated again | 314 ms |
| **memory handed over inside the process** | **163 ms** |

Two busy models that don't fit together lose 8% of their total speed to switching. The price is waiting: with 24 users on
three models, the slowest first token took 4.6 s.

## 25.6 Deep sleep, and sleep on a CPU (Step 95)

A sleeping GPU model still holds its weights in pinned RAM, and pinned RAM can't be swapped out. Ten sleeping models would
fill the machine. So when less than a tenth of the RAM is left, the model unused for longest goes into **deep sleep**: its
weights and conversations move to a file. The file has no name, which means it vanishes with the process, even after a
crash.

| Qwen2.5-1.5B 4-bit, to first token | 16-token prompt |
|---|---|
| asleep | 157 ms |
| deep sleep, file still in the page cache | 211–215 ms |

From a cold disk the wake is only as fast as the disk: 2.7 and 3.7 s for a long chat on this one.

**On a CPU the device is the RAM**, so there is nothing to copy *to*. The first sleep writes the weights to a file and maps
that file at the very addresses the weights had. Linux may then drop the pages whenever it likes, and reads them again when
they are touched. On the laptop:

| Qwen2.5-1.5B, Q4_K_M, a 1,000-token chat | to first token |
|---|---|
| awake | 140–265 ms |
| asleep | 246–292 ms |
| deep sleep, read from the SSD | 800–928 ms |

Decoding from the mapped file is as fast as before (54.4 against 53.4 ms per token), so sleep is on by default on a CPU
too.

**A slip found on the way:** §25.5's work had made every ordinary wake 18 ms slower, because memory was now mapped in 64 MB
pieces that models can hand to each other. The step had only measured the switch. Pieces of 256 MB won back most of it.

**And the 7B.** Its 4-bit file takes 4.42 GB, at a price in accuracy of +7.6% perplexity. It wakes to its first token in
**0.53 s** (vLLM 0.71). That is under the target of 0.55 s, so the planned "start computing while later layers are still
being copied" was not built. The plan had said beforehand: only if this target is missed.

## 25.7 The scoreboard (Step 97)

Same L4, same client, same prompts, over HTTP, against vLLM 0.35 and Ollama. vLLM has no program that decides which of its
sleeping servers may wake, so the test contains one, with Ember's rules.

**A sleeping model** (seconds to the first token):

| | Ember | vLLM | Ollama |
|---|---|---|---|
| 1.5B, 4-bit | **0.15** | 0.23 | 3.4 |
| 7B, 4-bit | **0.54** | 0.73 | 4.5 |
| next turn of an 8,000-token chat, 1.5B | 0.18 | 0.86 * | 4.1 |
| next turn of an 8,000-token chat, 7B | 0.61 | 3.27 * | 7.1 |

> \* **Correction (24 December 2026).** These rows are not a fair comparison. vLLM can move conversations to RAM and keep them there
> through a sleep, with KV offloading and `reset_connector=False`. We had not used that setting, so vLLM had to read everything again.
> Ember's own numbers stand; who is faster is open until both are measured that way.

**Three models that fit together on vLLM** (1.5B and 7B in 4-bit, 0.5B in bf16), one request per second:

| | median | p95 |
|---|---|---|
| **vLLM, all three awake** | **0.052 s** | **0.27 s** |
| Ollama | 0.094 s | 1.40 s |
| Ember | 0.17 s | 1.82 s |
| vLLM, sleep mode | 0.20 s | 3.79 s |

**Three models too large to be awake together** (1.5B, 3B and 7B in bf16: 24.5 GB of weights on a 22.5 GB GPU):

| | median | p95 |
|---|---|---|
| **Ember** | **1.26 s** | **3.38 s** |
| Ollama | 23.9 s | 102.8 s |
| vLLM, sleep mode | didn't fit in the machine's 36 GB of RAM | |

**What is won:** waking. Going on with a conversation is open, see the correction above.

**What is lost:**
- **When everything fits, keeping it awake wins**, and vLLM can where Ember can't. Our 7B takes 18.7 GB while awake, because
  of those three layouts, so Ember's models have to take turns. At p95 that is almost seven times slower.
- **One user on the 7B:** 39 tok/s, against 53 for vLLM and 51 for Ollama.

> **Later:** Chapter 26 works on both. With one weight layout instead of three the awake 7B takes 9.6 GB, all three models stay awake,
> and p95 falls to 0.44 s (vLLM 0.28). One user of the 7B gets 51.5 tok/s.

**What is open:** vLLM on the large mix. Its three processes held 19 GB of RAM before the 7B went to sleep. A machine with
more RAM would run it, so this is not a speed win. (Chapter 26 ran it on one: p95 3.2 s for Ember, 16.9 for vLLM.)

**How far to trust this:** Ember's rows for the models that fit are medians of three runs. Everything else ran once, and
the machine itself turned out to vary by 10–20%.

## 25.8 The bug the scoreboard found

Ember did not get through the large mix at first. The machine stopped answering while the third model was loading. After a
restart it did the same at the same point.

A script then wrote the free RAM to a shared folder every second, so that the last lines would survive the hang. They
showed 0 MB free. But 2.9 + 5.8 + 14.2 GB of weights should fit in 36.

The missing memory was a rounding rule. PyTorch rounds every block of pinned memory **up to the next power of two**, and
keeps it for later when it is freed. That is sensible for small buffers that come and go. For one block of 14.2 GB it means
16. For 5.8 it means 8.

Ember now asks CUDA for exactly the bytes it needs. If RAM is still short while a model loads, its copy goes to the deep
sleep file instead. For the three models that fit, the RAM they hold while asleep fell from 19.2 to **12.7 GB** (vLLM: 17.6).

**Did the fix cost speed?** The next run was 10–20% slower with 32 users, which looked like a yes. Eighteen server starts,
old and new code in turns, said no: slow starts came in one stretch of about 15 minutes, for old and new code alike.

> **Lesson:** a benchmark that loads the machine the way a user would finds bugs that no unit test looks for. And when a
> change looks slower, run the old version again before believing it.

**Cost:** about **\$7.40** for these steps, estimated from the hours the machines ran. The last one took \$3.50 where \$1.55
was planned, mostly because of the hang. All GPU work so far comes to about **\$23**.

## Summary

- A wake is a copy, so the link sets the limit: 12.3 GB/s on this machine, half of what was assumed.
- Memory can be exchanged behind addresses that stay. Recorded graphs survive, and only one of three weight layouts moves.
- Conversations go to RAM in blocks and return one by one. The next turn of an 8,000-token chat on a sleeping 1.5B takes
  0.18 s.
- Being able to sleep costs a busy server nothing, once copies are started once per step.
- Several models share one GPU by three rules: least recently used leaves, busy ones take turns, the least served goes next.
- Short of RAM, models sleep in a file. On a CPU the file is mapped at the weights' own addresses.
- Ember wakes a model faster than vLLM and Ollama. When all models fit, vLLM with everything awake is far ahead, because Ember's 4-bit
  7B takes too much GPU memory.
- A library's rounding rule took a whole machine down, and a scoreboard found it.

**Next:** Chapter 26 works through the losses: an agent, alone for a night, finds the memory that stays behind and gives the 7B one
weight layout instead of three.
