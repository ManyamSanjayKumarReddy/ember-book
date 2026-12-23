---
title: "One copy of the weights: a night of repairs by an agent"
summary: Engine Steps 99–102. An AI agent works alone through one night on its own cloud box, with a locked plan, git as its memory and a money limit it cannot get around. It finds why every unload left 20 MB on the GPU, cuts an awake 4-bit 7B from 18.5 to 9.6 GB by keeping one weight layout instead of three (three models now stay awake together, p95 1.65 → 0.44 s), brings that model from 39 to 51.5 tok/s and misses its target of 53, and gives vLLM's sleep mode the RAM it needed for a fair number.
---

> **What you'll learn in this chapter**
>
> - How to let an agent work alone for a night: what it needs, and which limits it must not be able to break
> - How to tell an endless leak from something that fills up and stops
> - What a weight layout is, why there were three, and how one came to be enough
> - Why applying a scale before or after the multiplication changes the accuracy
> - Why a kernel timed alone is often the wrong choice inside a real step
> - What limits one user of a 7B model, and how to calculate the best possible speed
> - Why a missing number for a competitor is not a win

> **Key concepts**
>
> - **Layout:** the order in which a matrix's numbers lie in memory.
> - **Slice:** in Ember's layout, 32 output columns whose weights lie together.
> - **Split-K:** cutting the input side of a product into parts that run at the same time, and adding the partial sums.
> - **Rounding error:** what is lost when a result is stored with fewer digits.
> - **Bandwidth-bound:** the time is set by reading the weights, not by calculating with them.
> - **Side stream:** a second queue of GPU work beside the main one.
> - **Least privilege:** a program gets exactly the rights it needs, and no more.

Chapter 25 ended with a list of losses. The awake 7B was too large, one user of it was slow, some memory stayed behind after
each unload, and vLLM had no number on the mix of large models. This chapter works through that list. Most of it happened in
one night, 22 to 23 December 2026, while the project's owner was asleep.

## 26.1 An agent for the night

All of Ember is written with an AI pair programmer. Until now a person was there: to approve a plan, to answer a question, to
stop a wrong turn. The seven steps of this night (99–105; this chapter tells the first four, Chapter 27 the rest) needed few
decisions and many hours. So the agent got its own cloud box and worked alone.

Working alone takes three things: **a plan, a memory, and limits**.

**The plan** was agreed beforehand and locked. Every step had a "done when" that can be checked, such as "at least 53 tokens
per second". The agent could not add or drop steps. Its written brief contained this book's rules, and two new ones:

- **Two real attempts per step.** If the target is still missed, write down why and go on. One hard problem must not eat the
  night.
- **A failing test is a result.** Never weaken it to make it pass.

**The memory was git.** An agent's session has limited room for context, so one session cannot last a night. A small loop
started a fresh one whenever the last had ended:

```text
while there is time and the "done" file does not exist:
    start a new session: "read the brief and carry on"
    push the branch, save a backup
```

A fresh session remembers nothing. Whatever the next one needed had to be in the repository: the log, the code, the open
questions. The build log, written since the first day for readers, turned out to be exactly what a new session needs too.

**The limits did not depend on good behaviour.** They were built into the machine:

| Risk | What prevents it |
|---|---|
| Too much spent on GPUs | the agent never sees the cloud account's sign-in; it can only call a small program, the *broker*, with a limit of \$8.50 |
| A GPU left running | each GPU box deletes itself after 95 minutes at most, and the loop deletes it at the end |
| Damage to the main branch | a git hook refuses every push except to the branch `night` |
| Other machines touched | the broker knows one box name, and refuses a box it did not make |

One detail matters most. Before it starts a GPU, the broker writes down what the session can cost **at most**. The money counts
as spent until the box is known to be gone:

```python
rows.append({"start": time.time(), "end": None, "type": kind, "price": PRICE[kind]})
write(rows)                 # before the box exists: a crash here costs money only on paper
```

> **Lesson:** a limit that is checked afterwards is a report. A limit has to be checked before the money can be spent.

## 26.2 The night, hour by hour

From the agent's own recordings, in Indian time. It ran 6 hours and 41 minutes in three sessions.

| Time | |
|---|---|
| 00:00 | reads the history of Chapter 25, writes plans and predictions for the first steps |
| 00:08–00:30 | four GPU boxes in a row come with a broken card that refuses every program. It gives them back and works on the CPU |
| 00:38 | mixture-of-experts models match Hugging Face (Chapter 27) |
| 00:54–01:36 | a healthy box with 72 GB of RAM: vLLM's sleep mode gets its number (§26.7) |
| 02:04 | gpt-oss-20b answers 20 of 20 questions (Chapter 27) |
| 02:17–02:40 | finds why memory stays behind (§26.3) |
| 02:53 | one weight layout works: 9 GB less, and faster (§26.4) |
| 03:00 | the first session's time is up. The next one finds a GPU still busy and leaves its measurement alone |
| 03:14 | three models stay awake together |
| 04:31 | notices that copying results back has overwritten a file it had already committed; restores it, and warns the next session in the log |
| 04:42 | no GPU is free; it updates the documents and keeps trying |
| 06:22 | the 7B's speed ends at 51.5 tok/s; the log says the target is missed |
| 06:41 | summary, last tests, GPU deleted. It stops with time left, as every step is finished or has had its two attempts |

In the morning its claims were checked against the raw result files, and its CPU tests were run again, before anything was
merged. The GPU time cost **\$4.96**.

## 26.3 The memory that stayed behind (Step 99)

Each time a model was unloaded, about 20 MB more stayed on the GPU. A server that loads and unloads for weeks would fill up.

**The first suspect was innocent.** Reading the code showed address ranges (§25.2) that were reserved and never given back. The
agent wrote that fix, measured, and saw no difference.

So it took the problem apart: only pinned RAM, only graphs, a whole model, each in its own process and repeated eleven times.

| GPU memory in use after each unload, MB | 1st | 4th | 8th | 11th |
|---|---|---|---|---|
| before | 500 | 880 | 940 | **940** |
| addresses given back | 500 | 880 | 940 | 940 |
| **one side stream for everything** | **340** | **340** | **340** | **340** |

Look at the first row. It grows, and then it **stops**. A real leak never stops. Something with a fixed size was filling up.

Before a CUDA graph is recorded, its kernels run once on a side stream, to compile and warm up. Ember asked PyTorch for a new
stream each time. PyTorch hands out 32 different ones and then starts again, and each stream that has run one of Triton's
kernels keeps about 20 MB:

$$
32 \times 20\ \text{MB} \approx 640\ \text{MB}
$$

Now there is one side stream, always the same. Eleven unloads add **0 MB**, and a process needs up to 600 MB less.

## 26.4 What a layout is, and why there were three (Step 100)

A matrix is a table, and memory is one long line. A **layout** is the order in which the table is written into the line:

```text
the table      1 2 3 4        row by row         1 2 3 4 5 6 7 8
               5 6 7 8        column by column   1 5 2 6 3 7 4 8
```

The numbers are the same. But a kernel that needs a column finds it side by side in the second order and scattered in the
first. A GPU reads neighbours fast and scattered numbers slowly. So over Chapters 20 to 24 every kernel had been given the
order it liked best, and the 4-bit 7B lay on the GPU three times:

| Read by | Used for | Its copy of the 7B |
|---|---|---|
| our matrix-vector kernel: rows of packed bytes | one user | 5.25 GB, with the embedding |
| PyTorch's *tinygemm* kernels | 2–16 rows | 4.4 GB |
| our CUDA kernel: tensor core order | 32 rows and more | 4.4 GB |

With 4 GB for conversations that is more than 18 GB. On a card with 22.5 usable, nothing else fits beside it, and that is how
Chapter 25 lost to vLLM by a factor of almost seven.

**The new idea: keep only the CUDA kernel's order,** and find out whether everything else can read it. In that order 32 output
columns form a slice. Inside a slice, the weights lie the way the tensor cores want them in their registers, so a thread reads
16 bytes and can use them at once.

The CUDA kernel was built for many rows. With **split-K** it does well with one row too. A single row gives too few blocks to
keep the memory busy, so the input side is cut into parts that run at the same time:

$$
y = \underbrace{(w_1x_1 + w_2x_2)}_{\text{one block}} + \underbrace{(w_3x_3 + w_4x_4)}_{\text{another block}}
$$

Two small Triton kernels read the same order for the remaining cases: one for few rows, and one that unpacks the whole matrix
to bf16 for the largest prompt steps.

## 26.5 A test that was right, and a benchmark that was wrong

**The test.** With one layout, a test failed: the model's scores were further from the exact ones than before. The agent
measured each kernel's rounding error, relative to the size of the output:

| Kernel | Error of one product |
|---|---|
| the best a bf16 output can be | 0.17% |
| our kernel, scales applied **after** the product | **0.17%** |
| the matrix unpacked to bf16 | 0.21% |
| our kernel, scales folded into each weight **before** it (Chapter 24) | 0.45% |

A 4-bit weight is `q × scale + minimum`. Folding that into every weight first is quicker with many rows, but each weight is
then rounded to bf16, and thousands of small errors go into one sum. Multiplying with the whole numbers `q` is exact, and the
scale is applied once per group at the end. So for up to 16 rows only the exact kind is allowed now. It is also the fastest there, or
nearly.

**The benchmark.** Which of 18 configurations is fastest? Chapter 24 had already found that a kernel timed *alone* can be the
wrong choice. Alone, it has a quiet GPU and a warm cache. The agent met the same trap again: choices timed inside the real step
made the 7B 2–4% faster than choices timed one by one. For the 1.5B, which first lost badly on prompts, two repairs brought a
512-row step from 57 to 36 ms: better choices, and an unpacking kernel in which each thread writes neighbouring numbers
instead of scattered ones.

> **Lesson:** a failing test is a question. Here the honest answer ("yes, this kernel is less exact") led to a rule that is
> better on both counts.

## 26.6 What one layout brings

Old and new in turns, each pair on one machine:

| | three layouts | one layout |
|---|---|---|
| 7B: GPU memory awake | 18.5 GB | **9.6 GB** |
| 1.5B: GPU memory awake | 7.7 GB | **5.7 GB** |
| 7B, one user | 36.1 tok/s | **51.6 tok/s** |
| 1.5B, one user | **202 tok/s** | 191 tok/s |
| 7B / 1.5B, 32 users | **961 / 3,631 tok/s** | 941 / 3,600 tok/s |

And the test Chapter 25 lost, three models at one request per second, all on one box:

| | median | p95 | longest |
|---|---|---|---|
| Ember, three layouts | 0.17 s | 1.65 s | 2.5 s |
| **Ember, one layout** | **0.05 s** | **0.44 s** | 1.0 s |
| vLLM, all awake | **0.05 s** | **0.28 s** | **0.48 s** |

The three models now stay awake together, so nobody waits for a turn. vLLM's slowest answers are still quicker.

**The price:** one user of the 1.5B loses 5%. At such small matrices the special kernels were simply better, and keeping their
layouts is what cost the memory. The project's owner accepted that trade. A setting brings the old way back. There is also a
gain nobody had planned: a wake now copies one layout and has nothing to rebuild.

### One user of the 7B (Step 101)

The target was 53 tok/s, vLLM's speed. First the best possible, as always. One user's step reads every weight once:

$$
\frac{4.42\ \text{GB}}{300\ \text{GB/s}} = 14.7\ \text{ms} \;\Rightarrow\; 68\ \text{tok/s at the very best}
$$

A step took 25.6 ms before the night and 19.4 with one layout. What was left? The profile showed 487 kernels with a gap of
about 4 µs before each. After every split-K product two small kernels ran: one added the parts, one converted the sum to bf16.
Written as **one** kernel, that made 84 kernels fewer.

The prediction was 0.5 ms less, and 53 tok/s. The result was 0.13 ms less, and **51.5**. The target was missed, after two
attempts, and the step was closed.

What remains is mostly reading: 4.42 GB in 18.98 ms is 233 GB/s, where this card's best is 261. And part of the gap is the
file format. vLLM's AWQ file has one scale per 128 weights and needs 4.25 bits per weight. Ours has one per 32 and needs 5, so
Ember reads 15% more for the same model.

## 26.7 A fair number for vLLM (Step 102)

In Chapter 25, vLLM had no result for the three large models: the box had too little RAM for its sleep mode. **A gap in a table
is not a win.** So the test ran again on a box with 72 GB, with the same router with Ember's rules in front of vLLM.

| 1.5B, 3B and 7B in bf16, one run each | Ember | vLLM, sleep mode |
|---|---|---|
| sleeping 7B, to first token | **1.45 s** | 1.85 s |
| next turn of an 8,000-token chat, 7B | **1.51 s** | 3.97 s |
| one request per second, median / p95 | **1.4 / 3.2 s** | 5.4 / 16.9 s |
| 32 users, 7B | 456 tok/s | 458 tok/s |
| starting all three | **134 s** | 497 s |

Speed is a tie. Waiting is not. Three things probably add up, and they were not measured apart: vLLM's wake takes 0.4 s longer,
its conversations are gone after a sleep, and a vLLM model has to finish its running replies before it can leave, where Ember
pauses them after two seconds. That last point is partly the fault of the router, which we wrote. A better one may exist.

## 26.8 What the tests didn't say

While this chapter was being written, one of Chapter 25's tests failed on the laptop: `test_fair_steps`, which checks that two
busy models get equal shares of the GPU. It fails about every second time, which looks like a test that depends on luck.

It isn't. The rule was: of the busy models that fit together, the one that has used the least GPU time goes next. A model that joins
late is moved **up** to the level of the others, so that it cannot claim all the time it was idle. But nothing moves it **down**.
Suppose model A has worked for an hour, B starts fresh, and then A gets a new request while B is still busy. A now has to
wait until B has caught up an hour. A small simulation confirms it: of the next 1,000 steps, A gets **none**. If B joins A instead, each gets 500, and which
of the two the test sees depends on which request arrives first.

The fix is small. A model now joins at the level of those already busy, whether that means up or down. The level is kept apart
from the counter of GPU time, which the old rule had also falsified. A new test tries every order of joining, without a real
model. It fails on the old code. On the new, each model gets half of the steps, and the test that failed every second time
passed ten times in a row.

> **Lesson:** "it only fails sometimes" describes a symptom. Here it was the order in which two requests arrived, and one of
> the two orders was a real bug.

## Summary

- An agent can work alone through a night if it has a locked plan, a memory outside itself, and limits that hold even when it
  is wrong. The spending limit counts the worst case before the money can be spent.
- Memory that grows and then stops growing is something filling up. Here it was 32 GPU streams at 20 MB each.
- One weight layout replaced three. The awake 7B went from 18.5 to 9.6 GB, three models stay awake together, and p95 fell from
  1.65 to 0.44 s (vLLM 0.28).
- Scales applied after the product are exact; folded into bf16 weights they cost accuracy. Up to 16 rows only the exact kind is
  used.
- One user of the 4-bit 7B: 39 → 51.5 tok/s. The target of 53 was missed.
- With enough RAM, vLLM's sleep mode does run the large mix. Ember waits less (p95 3.2 against 16.9 s); throughput is a tie.
- A test that failed every second time had found a real unfairness between models. It is fixed.

**Next:** Chapter 27 is the second half of the night, and the day after it: models made of experts, and gpt-oss-20b on one GPU.
