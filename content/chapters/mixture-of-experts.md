---
title: "Mixture of experts: OpenAI's gpt-oss-20b on one GPU"
summary: Engine Steps 103–106. A layer made of 32 small networks of which each token uses four, routed without the GPU ever asking the CPU. OpenAI's 4-bit floating-point weights, sliding-window attention, attention sinks, YaRN and the harmony chat format. 20 of 20 questions right, then a clear loss to vLLM with many users. A count of the multiplications shows that they were never the problem, and a kernel written in CUDA brings 32 users from 494 to 680 tok/s, level with vLLM.
---

> **What you'll learn in this chapter**
>
> - What a mixture-of-experts layer is, and why such a model knows much and reads little
> - How 4-bit *floating-point* weights work, down to the single bit
> - What sliding-window attention, attention sinks, YaRN and harmony channels are for
> - How to give every token its own experts inside a recorded CUDA graph, although nobody knows the choice in advance
> - Why counting the multiplications first shows where a kernel's time is *not*
> - How to unpack two weights with one multiplication, and no type conversion
> - How a counting sort works, and why making it faster made everything else slower
> - Two tests that could not fail

> **Key concepts**
>
> - **Expert:** one of many small MLPs in a layer. A token uses only a few of them.
> - **Router:** a small matrix that gives each token one score per expert.
> - **MXFP4:** 4-bit floating-point weights; 32 neighbours share one byte that holds a power of two.
> - **Pair:** one token together with one of its chosen experts.
> - **Tile:** up to 64 pairs of the same expert, multiplied together.
> - **Ragged product:** a product whose groups of rows have different lengths.
> - **Ablation:** taking one part out and measuring what is left.
> - **Counting sort:** sorting by counting how often each value occurs, without comparing anything.

Steps 103 to 105 are the second half of the night in Chapter 26. Step 106 came the day after, with a person back at the desk.

## 27.1 Many small networks instead of one large one (Step 103)

In the models so far, each layer has one MLP, and every token goes through all of it (Chapter 2). A **mixture-of-experts** layer
has many small ones, and each token uses only a few:

```text
                      ┌─ expert 3
token ──► router ─────┼─ expert 7    ──► weighted sum ──► result
        (32 scores)   ├─ expert 12
                      └─ expert 30        28 other experts are not touched
```

What a model *knows* is in all of its weights. What a token *costs* depends on the weights it reads. gpt-oss-20b has 21 billion
weights, and a token uses about 3.6 billion of them.

How a token chooses:

1. The router multiplies the token's vector by a small matrix: one score per expert.
2. The best *k* are taken (4 of 32 in gpt-oss).
3. A softmax over those scores gives shares that add up to 1, say 0.5, 0.3, 0.15 and 0.05.
4. The result is the sum of the chosen experts' outputs, each times its share.

**In a batch, the tokens are grouped by expert.** Going token by token would read the same expert again and again:

```text
the tokens choose      t0: 3, 7     t1: 7, 9     t2: 3, 9
grouped by expert      3: t0, t2    7: t0, t1    9: t1, t2
```

Now each expert's weights are read once for all its tokens. In plain PyTorch the whole layer is a short loop:

```python
p, which = self.route(x)                          # shares and experts of each token
order = which.flatten().argsort(stable=True)      # one expert after another
token = order // self.top_k
...
for e, n in zip(self.experts, counts):
    if n:
        rows = token[at:at + n]
        gate, up = linear(x[rows], e.w_gate_up).chunk(2, dim=-1)
        out.index_add_(0, rows, linear(F.silu(gate) * up, e.w_down) * p[at:at + n])
        at += n
```

Two model families came first, on the CPU: Granite MoE, whose smallest model is small and real, and Qwen3-MoE. Both match
Hugging Face to better than 0.0001 in every score, with the same top token at every position.

**A test that could not fail.** Qwen3-MoE's smallest real model has 61 GB, so its test uses a tiny one with random weights. The
first version took a ready-made one, and passed. Then the agent looked at the scores: nearly all were 0. *Any* code would have
passed. The test now makes its own random model with weights large enough to matter.

> **Lesson:** for every green test, ask what it would show if the code were wrong.

## 27.2 Four bits with a floating point (Step 104)

gpt-oss-20b comes from OpenAI with its experts already in 4 bits, in a format called **MXFP4**. Our own 4-bit format
(Chapter 20) has 16 evenly spaced steps between a minimum and a maximum. MXFP4 is a tiny floating-point number:

| bit 3 | bits 2–1 | bit 0 |
|---|---|---|
| sign | exponent | fraction |

Three bits give eight sizes, and the sign doubles them:

$$
0,\quad 0.5,\quad 1,\quad 1.5,\quad 2,\quad 3,\quad 4,\quad 6
$$

The steps are small near zero and grow further out. That suits weights, since most of them are small. Then 32 neighbours share one byte
*e*, and all are multiplied by 2^(e − 127). For example, with *e* = 120:

$$
\texttt{0101} \rightarrow 3, \qquad 3 \times 2^{120-127} = 0.0234
$$

That makes (32 × 4 + 8) / 32 = **4.25 bits per weight**. The model is published in this form, so nothing is converted and nothing
is lost. All weights together take 13.8 GB, which fits a 24 GB card.

## 27.3 Four things Ember didn't know

**Sliding-window attention.** In every second layer a token sees only the last 128 positions. The layers between them see
everything, so news from far away still arrives, one layer later.

**Attention sinks.** Softmax shares must add up to 1. A head that finds nothing useful still has to look *somewhere*, and would add
noise. gpt-oss gives each head one more score that belongs to no token. A head with nothing to say puts its share there, and adds
almost nothing.

**YaRN.** Positions are encoded as rotations (Chapter 2): some pairs of numbers turn fast and tell neighbours apart, others
turn slowly and measure long distances. To handle longer texts than it was first trained for, a model can turn everything more slowly, but
then neighbours blur. YaRN slows only the slow pairs by the full factor, leaves the fast ones alone, and blends those between.

**Harmony.** gpt-oss writes in *channels*:

```text
<|channel|>analysis<|message|>…the model thinks…<|end|>
<|start|>assistant<|channel|>final<|message|>…the answer…<|return|>
```

The server sends the answer as `content` and the thinking as `reasoning_content`, the name vLLM uses. The thinking is left out
of the next turn's prompt.

**Does it work?** The first four layers match Hugging Face in float32 (largest difference 7 × 10⁻⁵, the same top token
everywhere). The whole model did not fit in that box in float32. So the whole model got 20 questions with known answers, from "17 × 23" to
"Which is larger, 9.11 or 9.9?". On the L4 it had **20 of 20** right, at 53 tok/s.

## 27.4 Routing that never leaves the GPU

A CUDA graph (Chapter 19) is a recording: the same kernels, the same sizes, the same addresses, every time. But which experts are
needed is only known in the middle of the step, on the GPU. The usual way is to ask: the CPU waits for the choice, then starts
the right kernels. That costs a stop in every one of 24 layers, and it rules a graph out.

The way out is to make every size depend on the **number of tokens** only, never on what they choose:

1. *T* tokens with 4 experts each are 4*T* **pairs**.
2. Sort the pairs by expert.
3. Cut each expert's pairs into **tiles** of at most 32 (or 16, or 64). A tile is three numbers: *expert, first pair, how many*.
4. However the tokens choose, there can't be more tiles than a certain number. With *P* pairs and *E* experts:

$$
\text{tiles} \le \left\lfloor \frac{P + 31\,E}{32} \right\rfloor, \qquad \text{32 users: } \frac{128 + 31 \times 32}{32} = 35
$$

5. Always start enough programs for 35 tiles. Those without one stop at their first line.

```text
expert 3 has 40 pairs    →  (3, 0, 32)   (3, 32, 8)
expert 7 has  5 pairs    →  (7, 40, 5)
all other programs       →  (–, –, 0): stop
```

On paper the work is the same every time, so the whole step can be recorded, routing included. The test for this plan also
tries the worst case, in which all tokens want the same experts.

## 27.5 Faster, and still behind (Step 105)

**Count first.** What does one user's step have to read?

$$
4 \times 24.9\,\text{M weights} \times 24\ \text{layers} \times \frac{4.25}{8} = 1.27\ \text{GB of experts}
$$

Attention and the output layer, in bf16, add 2.4 GB. So for one user two thirds of the reading is *not* in the experts. With 32
users it turns around: together they need nearly all 32 experts of each layer, 10.2 GB.

Three changes helped, with 32 users taking 93 ms per step at first:

- **Interleaving.** A program reads a few bytes from each of 32 rows. In the file these are 1,440 bytes apart. Side by side,
  one user's experts are read at 238 GB/s instead of 166. It is the layout idea of Chapter 26 again.
- **Block sizes**, chosen with the model's real data.
- **A small plan.** Sorting and cutting took about 25 PyTorch kernels per layer. Two of our own do it, and a step saves 2.5 ms.

That made 55 ms. The fourth change was a disappointment. Unpacking converted every weight twice, with an instruction that runs
at a fraction of the usual speed. Placing the bits directly avoids it. The prediction was 30% for prompts, and the result 1 to 4%.

**So the agent took the kernel apart.** In an *ablation* one part is removed and the rest is timed. The output is nonsense; only the
time counts:

| One layer's experts, 1,024 tokens | |
|---|---|
| complete | 9.87 ms |
| without unpacking | 6.57 ms |
| without reading the weights | 8.88 ms |

Unpacking did take a third of the time. But the slow instruction wasn't why.

**Another test that could not fail.** The direct unpacking multiplies by a large constant. The first version's constant was so
large that weights with a shared byte above 128 would overflow. The model's file has bytes from 115 to 136. The test's
random weights had 119 to 124, so everything passed. The mistake was found by comparing the two ranges, before any GPU time was spent. The test now
uses the file's range, and the first version fails it.

The scoreboard, both servers in turns on one L4:

| | Ember | vLLM |
|---|---|---|
| one user | **63.4 tok/s** | 59.7 |
| 32 users | 484 tok/s | **655** |
| 1,024-token prompt, first token | 304 ms | **190 ms** |

One user won, and everything with many rows lost. The agent's two attempts were used up. It wrote down the loss, and an idea for a
different kernel. In the morning the project's owner chose it as the next step.

## 27.6 The multiplication was never the problem (Step 106)

Before writing a new kernel: how long *must* a layer's experts take for a prompt of 1,024 tokens?

$$
1{,}024 \times 4 \times 24.9\,\text{M} = 102\ \text{billion multiply-adds}, \qquad \frac{102 \times 10^9}{60 \times 10^{12}/\text{s}} = 1.7\ \text{ms}
$$

An L4 can do about 60 trillion of them per second in 16-bit. Ember took **9.9 ms**. A faster multiplication could win a sixth at
most. The time was in what surrounds it, and there were three culprits.

### The inputs were read again and again

A program computes one block of output columns, and for that it needs its input rows *whole*. The gate and up matrix has 5,760
output columns:

| Block width | Programs per tile | How often the input is read |
|---|---|---|
| 64 columns | 90 | 90 times |
| 256 columns | 23 | 23 times |

The input is 4,096 rows of 2,880 numbers in bf16, 23.6 MB. Read 90 times that is 2.1 GB, much more than the weights. The new
kernel uses blocks of 256 columns for tiles of 32 and 64 rows.

### Unpacking took one weight at a time

Compare the bits of an MXFP4 number and a bf16 number:

```text
MXFP4   s  ee        f
bf16    s  eeeeeeee  fffffff
```

Put the sign, the two exponent bits and the fraction bit in the matching places of a bf16 and leave the rest 0. The result is exactly the
weight's value times 2^−126. That holds even for 0.5, which has no leading 1 in either format (a *subnormal* number). Then **one**
multiplication by the group's power of two gives the finished weight.

And the GPU has an instruction that does this for two bf16 numbers at once:

```cpp
const uint32_t v = w << (12 - 4 * i);                            // two codes, at the top of each half
const uint32_t h = (v & 0x80008000u) | ((v >> 6) & 0x01C001C0u); // signs | exponents and fractions
asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(h), "r"(s), "r"(0u));   // times the scale
```

Two weights cost a few cheap operations and one multiplication. There is no conversion and no rounding. The scale is kept 2^64 too small so that
it always fits, and the finished sums get the 2^64 back.

### Sorting took 22 ms

Sorting the pairs by expert took about 15 of PyTorch's kernels, 0.9 ms per layer. But when there are only 32 possible values, nobody has to
compare anything. A **counting sort** counts:

```text
experts chosen     7  3  7  9  3
how many           3: two    7: two    9: one
so the places are  3: 0–1    7: 2–3    9: 4
```

In the new kernel each expert has a block of threads. It counts the pairs of all smaller experts, which is where its own places begin, and
then puts its pairs there. One kernel, **0.09 ms**.

The rest comes from Chapter 23's kernel: `mma.sync` for the products, `cp.async` to fetch the next piece while the current one is
being multiplied, and inputs loaded one product ahead. Tiles are rarely full, so empty parts of 16 rows are skipped.

**One or two tokens are another problem.** There is nothing to share then, and only reading speed counts. A second kernel in the same
file reads the same weight order with four warps per slice, so that enough reads are under way at once.

## 27.7 The result

One L4, three servers in turns, two rounds, over HTTP:

| gpt-oss-20b | Ember, Step 105 | **Ember, Step 106** | vLLM |
|---|---|---|---|
| 1 user | 63.7 tok/s | **62.6** | 60.0 |
| 8 users | 188 tok/s | **241** | 238 |
| 32 users | 494 tok/s | **680** | 665 |
| 1,024-token prompt, first token | 302 ms | 191 ms | 191 ms |
| 4,096-token prompt, first token | 1,305 ms | **723 ms** | 767 ms |
| 32 users arriving together, first token, p95 | 1,210 ms | 810 ms | **763 ms** |

With 8 and 32 users the lead is 1 to 2%, about as much as two runs differ. That is a tie. The questions were asked again with the new
kernel: 20 of 20.

**What is lost:**
- the first token when 32 users arrive at the same moment: 6% behind vLLM;
- one user: 2.4% slower per step than with the old kernel, though still ahead of vLLM. A part of that loss is explained and
  repaired, the rest is not.

### Two surprises

**A faster part made the others slower.** The new sort took 22 ms of work out of a prompt, and the GPU's working time stayed
the same. Everything else had become slower. An L4 may draw 72 watts. At that limit it lowers its clock, here from 2,040 MHz to
between 900 and 1,700. The slow sort had been a *rest* for the card. What the change did win is the pauses between kernels:
212 → 177 ms from the first kernel to the last. Chapter 14 met the same thing on a laptop CPU.

**A benchmark that measured the cache.** The one-token kernel was first timed by running one layer over and over: 0.17 ms, clearly
better than the old kernel's 0.217. In a real step every layer's weights come fresh from memory. Measured with all 24 layers in turn it was
0.24, and worse. The difference between the two numbers was the GPU's cache.

> **Lesson:** calculate the floor first. It said that five sixths of the time had nothing to do with the multiplication, and that
> pointed at the real work before a line was written.

**Cost:** about **\$4.96** for the night's seven steps in Chapters 26 and 27, and **\$1.35** for Step 106. All GPU work so far comes
to about **\$29**.

## Summary

- A mixture-of-experts layer has many small MLPs, and a router picks a few per token. gpt-oss-20b uses 4 of 32 and reads about a
  sixth of its weights per token.
- MXFP4 is 4-bit floating point with a shared power of two per 32 weights: 4.25 bits, 13.8 GB for the whole model.
- Sizes that depend only on the number of tokens let the routing live inside a CUDA graph. The CPU never learns which experts
  were chosen.
- The first scoreboard was won for one user and lost by about 25% for 32.
- The floor for the multiplications was 1.7 ms of 9.9. Reading inputs 90 times, unpacking one weight at a time and slow sorting took
  most of the rest.
- With a new CUDA kernel, 32 users went from 494 to 680 tok/s (vLLM 665), and a 1,024-token prompt from 302 to 191 ms (vLLM 191).
- Two tests in this chapter passed because they could not fail.

**Next:** Chapter 28 is the plan these steps belong to. What comes next:
- stronger speculative decoding, the rest of Stage 11;
- Granite MoE and Qwen3-MoE on a GPU, where they have not run yet;
- the CPU measurements Chapter 17 still owes.
