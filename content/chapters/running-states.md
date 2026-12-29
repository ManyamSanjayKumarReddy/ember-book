---
title: "Models with a running state: Qwen3.5, saved states, and a 27B on one card"
summary: Engine Steps 123–125. Three of four layers in Qwen3.5 to 3.8 keep no list of tokens but one matrix that every token changes. It never grows, and it cannot be cut back, so the prefix cache of Chapter 17 does not work. Ember saves copies of the state at the places where an agent goes on. Then the GPU, a 27B model that had to lose 1.3 GB to fit on a 24 GB card, three of three coding tasks solved, and a comparison with llama.cpp that is lost on writing and won on reading.
---

> **What you'll learn in this chapter**
>
> - How a layer can remember a text of any length in a matrix of fixed size
> - Why that breaks prefix caching, and what replaces it
> - Where an agent's next message begins, and so where a state is worth saving
> - How to read a prompt in parallel through a layer that works one token after another
> - What it took to fit a 27B model with room for a conversation on 24 GB
> - Where llama.cpp is faster

> **Key concepts**
>
> - **Running state:** one matrix per attention head that every token changes a little. It replaces the list of keys and values.
> - **Hybrid model:** most layers have a running state, every fourth one has ordinary attention.
> - **Saved state:** a copy of all running states at one place in the text. A request can go on from such a place, and from nowhere in between.
> - **Decay:** how much of the old state a token leaves. **Correction:** what it writes into it.
> - **Triangular system:** equations in which each unknown depends only on the ones before it. A GPU can solve many at once.
> - **Slot:** a fixed place on the GPU for the state of one running request.

This chapter covers engine Steps 123–125, all on 28 December 2026. The models people name most when they talk about local coding agents are Qwen3.5, 3.6 and 3.8. Ember could not run
any of them. Supporting them is not a matter of a few new names in a table: three of four layers work in a way that nothing in this book has met yet.

## 30.1 A table that corrects itself

Ordinary attention keeps a key and a value for each token, and compares each new query with all of them. The list grows with the text, and so does the work.

The new layer keeps one matrix *S* per head. Think of it as a table that answers one question: *which value belongs to this key?* For each token, with its key *k*,
value *v* and query *q*:

```
S     = decay · S              forget a little
delta = beta · (v − k S)       what the table gets wrong for this key, times how much to correct
S     = S + kᵀ delta           correct it
out   = q S                    read
```

*Decay* and *beta* lie between 0 and 1, and each token chooses its own. So the layer does not pile up everything it sees. It first asks what the table already says,
and writes only the difference.

The matrix has the same size after ten tokens and after a hundred thousand:

| | one token, ordinary layers | one state |
|---|---|---|
| Qwen3.5-0.8B | 12 KB | 19 MB |
| Qwen3.5-9B | 32 KB | 53 MB |
| Qwen3.6-27B | 64 KB | 150 MB |

What such a table cannot do well is find one exact place in a long text. That is why every fourth layer still has ordinary attention.

**Is it right?** Against Hugging Face's `transformers`, 700 tokens on the 0.8B: the largest difference was 3.4 × 10⁻⁵, with the same top token everywhere.

> **A bar that was too strict.** With random weights the difference was 3.7 × 10⁻³, over the limit set in advance. Before looking for a bug, we measured the reference
> against itself: `transformers`, reading the same text in pieces, differs from itself by 3.1 × 10⁻³. The limit was wrong, not the layer.

## 30.2 The cache that cannot go back

An agent sends its whole conversation again at every step. Chapter 17's prefix cache finds the longest part that two prompts share, and cuts the
old conversation off there. For keys and values that is easy: throw away the end of the list.

A running state has no end to throw away. All tokens are mixed into one matrix. If the new prompt differs in its last word, the state is useless. The
only way to go on from an earlier place is to have **saved a copy there**.

Copies are large, 150 MB for the 27B. So the question is not how to save them. It is *where*. We looked at what agents really send:

| Saved | Because |
|---|---|
| after the instructions and the tools | every new conversation of the same agent begins with them |
| after the last thing the person wrote | when they write again, the chat format takes the model's old thinking out, and everything after this place changes |
| before the reply | the same question asked again |
| at the end of the reply | the next step of the agent |

**A detail that made it fit exactly.** Ember starts the next step before it knows that the last token was the stop token (Chapter 22). So the state at the end of a reply has
already read the stop token. That looked like a problem and is the opposite: the next prompt contains that token too.

**When there is no room,** the oldest state is not the first to go. First go states whose keys and values are gone, because one is useless without the
other. Then those that a later state of the same conversation has replaced. Only then the oldest. Without this order, a busy agent would push out the only state of
one that is waiting for its person.

That is the point of the test that matters most: one agent waits while another works through ten steps, with room for only nine states. When the first one comes back, it goes
on exactly where it was. In every test the answer is compared with an engine that has no cache at all.

> **Lesson:** two faults were planted in the finished code to see whether the tests notice. One was *not* noticed. The test above was written because
> of it.

**Guessing is off** for these models. If a guess is wrong, Chapter 28's method takes it back, and that is just what a running state cannot do.

## 30.3 Reading a prompt in parallel (Step 124)

The four lines of §30.1 go one token after the other. A GPU wants thousands at once.

Within a chunk of 64 tokens, the correction of each token depends on the corrections before it. Written down, that is a *triangular* system of equations: the first
unknown stands alone, the second needs the first, and so on. A GPU solves such a system in one call, and it solves all chunks of a prompt together. Only the matrix *S* is
then handed from chunk to chunk.

**Writing** has the opposite problem. Chapter 19 made steps fast by recording them, and a recording always works at the same addresses. So states got fixed *slots*, and each
recorded step is told which slot belongs to which row. On the 0.8B in 4 bits this took one user from 21 to 210 tokens per second.

The slots take at most a quarter of the memory for conversations. Saved copies stay in RAM and reach the GPU by a simple copy.

## 30.4 Fitting 27B on 24 GB

A 27B model in 16 bits needs 54 GB. In 4 bits it should fit. It did not, at first:

1. **Making the 4-bit weights** needs the 16-bit ones. Ember loads, rounds and writes one layer at a time.
   With the 9B the output layer alone did not fit, so big matrices are now rounded in parts, with the same result to the bit. For the 27B it took 9 minutes, once.
2. **Loaded, and then out of memory** at the first long prompt: 18.6 GB of weights, the conversations, and nothing left to work in.
3. **The table of words** was the surprise. It has 248,320 rows of 5,120 numbers, 2.5 GB in 16 bits. Nobody multiplies with it: a step only looks up the rows of its own
   tokens. In 8 bits it takes 1.3 GB less.
4. **Prompts in steps of 1,024 tokens** instead of 2,048 need less room to work.

After that: 17.3 GB of weights and room for one conversation of 32,768 tokens.

What 4 bits cost in quality depends on the size. On text the models had not seen, perplexity rises by 4 to 6% for the 0.8B, about 1% for the 9B and 0.6% for the 27B. On a famous novel, which they know partly by heart, it is more: 8%, 16% and 3%.

## 30.5 Does it work?

The same three tasks as in Chapter 29, with OpenCode on one L4, one run each:

| | Qwen3.6-27B | Qwen3.5-9B |
|---|---|---|
| fix the bugs | **all tests pass**, 5 steps, 280 s | **all tests pass**, 7 steps, 183 s |
| add a feature with a test | **all tests pass**, 7 steps, 132 s | **all tests pass**, 38 steps, 213 s |
| explain the files | done, 50 s | done, 23 s |
| the step before, found in the cache | all of it, at every step | all of it, at every step |

The saved states do their job: not one step read anything twice. The price of the large model is its first message, about 7,400 tokens, whose first token
came after 28 s.

**The 9B needed a second try, and the fault was ours.** These models write tool calls in a new form:

```
<tool_call>
<function=write>
<parameter=path>
cart.py
</parameter>
</function>
</tool_call>
```

In the first run the 9B once closed a call with `</function>` *twice*. Ember called that invalid, the agent stopped, and the feature stayed unfinished. The meaning was never in
doubt, so the reader accepts it now.

## 30.6 Beside llama.cpp

llama.cpp runs these models too. The same card, 4 bits on both sides, though in different formats:

| | Ember 27B | llama.cpp 27B | Ember 9B | llama.cpp 9B |
|---|---|---|---|---|
| 1 user, tokens/s | 12.6 | **14.3** | 36.4 | **42.8** |
| 4 users, all tokens/s | 39.6 | **45.2** | 114.5 | **123.8** |
| 1,024-token prompt, first token | **1.99 s** | 2.26 s | **0.61 s** | 0.75 s |
| 4 users, slowest first token | 1.55 s | **1.46 s** | 0.56 s | **0.51 s** |

**llama.cpp writes 8 to 18% faster.** Ember reads one long prompt 12 to 19% faster. We do not know yet where the difference in writing comes from. The two ran one after
the other, not in turns, and the quality of the two formats was not compared.

> **Lesson, paid in dollars:** one command was meant to stop the old server and then start the tests. It stops every process whose command line contains a certain text. Its own command line
> contained that text. It stopped itself, the tests never began, and the machine waited twenty minutes for them.

**Cost:** about **\$2.30** for the GPU part.

## Summary

- Qwen3.5 to 3.8 remember a text in one matrix per head that corrects itself. It never grows and cannot be cut back.
- A prefix cache for such models needs saved copies. An agent's next message begins at only a few kinds of places, so a few copies are enough.
- Which copy to forget first matters as much as where to save: a waiting agent must not lose its only one.
- A chunk of a prompt is a triangular system of equations, and a GPU solves all chunks at once. Recorded steps need fixed slots.
- The 27B fits on 24 GB because its table of words went to 8 bits.
- Both models solved three of three coding tasks, and every step found all of the one before.
- llama.cpp is still faster at writing.

**Next:** Chapter 31 is the plan these steps belong to. What comes before version 0.1.0:
- the same coding tasks with Ollama and llama.cpp beside Ember;
- somebody who has never used Ember installs it, with only the public guides;
- the images on a real GPU.

After that come agents that sleep and wake, one by one, and tool calls that are always well formed.
