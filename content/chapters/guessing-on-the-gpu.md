---
title: "Guessing on the GPU: checks for many users, and a drafter that reads the big model's thoughts"
summary: Engine Steps 107–111. Speculative decoding moves into one GPU step for up to 64 users. Copying from the text is on by default, because it costs nothing where it does not help. A draft model triples the 7B's speed on code, and an EAGLE-3 head speeds up gpt-oss-20b in every case measured. Then a comparison in which vLLM uses its own speculation, with wins and losses, and a benchmark that flattered the other side.
---

> **What you'll learn in this chapter**
>
> - Why checking several guesses at once costs a GPU little, and for a mixture of experts more
> - How a guess can be checked by ordinary sampling, with nothing new on the GPU
> - What it takes to switch something on by default: it must not hurt anybody
> - How an EAGLE-3 head guesses from the big model's inner states
> - Where Ember's guessing beats vLLM's, and where it loses
> - How a warm-up can miss the very case it was made for

> **Key concepts**
>
> - **Drafter:** whatever proposes the next tokens: a search in the text (*n-gram*), a small model, or a *head* on top of the
>   big model.
> - **Round:** one set of guesses and one step of the big model that checks them.
> - **Tokens per round:** the guesses kept, plus the one token the check gives anyway. 1 means that no guess was right.
> - **Plain decoding:** one token per step, without guesses. Everything here is compared with it.
> - **EAGLE-3 head:** a single layer, trained for one big model, that reads the big model's hidden states and guesses what it
>   will say next.
> - **Warm-up:** running each kind of step once before the first user comes, so that compiling and timing are done.

This chapter covers engine Steps 107–111, all on 23 December 2026. Chapter 9 built speculative decoding on a CPU. The big model
checks several guessed tokens in one pass, which costs little more than one token, and the text stays exactly what it would
have been. On the GPU the engine did not use it for many users. That changes here.

## 28.1 Sample first, compare afterwards (Step 107)

Chapter 9 checked a guess with a rule about two probabilities: the drafter's and the big model's. For many users on a GPU that
means moving probabilities around. There is a simpler way, if the drafter only names one token *d* and no probabilities:

1. Sample a token *t* from the big model's scores, as in any other step.
2. If *t* = *d*, the guess was right. Go on to the next one.
3. If not, *t* is already the correct token. Stop there.

Why is this exact? The guess is kept with exactly the probability the big model gives it. In every other case the token came from
the big model itself. So a check is an ordinary batched sampling step, done on the GPU, and only one number per row comes back.

Over 200,000 sampled pairs the frequencies were within 0.0013 of the true ones. At temperature 0 the text was identical to plain decoding in
every setting tried on the laptop.

**A difference the test found.** On a CPU a step of more than 16 rows uses the prompt kernel, which rounds its inputs to 8 bits. With 24 rows the
scores moved by up to 1.4, and one text changed. A check on a CPU now has at most 16 rows.

## 28.2 The first numbers (Step 108)

Qwen2.5-7B in 4 bits on the L4, with the 0.5B as its draft model. Three kinds of text: chat, code, and an *edit* that repeats
most of its input. Tokens per second for all users together:

| 7B, 4 bits | plain | n-gram | draft model |
|---|---|---|---|
| chat, 1 user | 51.7 | 51.7 | **87.0** |
| code, 1 | 51.7 | 55.1 | **160.0** |
| edit, 1 | 51.2 | **310.1** | 195.1 |
| chat, 8 | 392 | 392 | **555** |
| code, 8 | 392 | 418 | **893** |
| edit, 8 | 387 | **1,411** | 1,105 |
| code, 32 | 1,248 | 1,269 | **1,671** |

A check of 8 rows takes 21 ms where a plain step takes 19.7. One guess of the small model costs about 2.5 ms. That is why it pays so well: the
big model reads its weights once, whether it computes one row or eight.

Copying from the text is a different tool. It is useless in chat and unbeatable when a text is edited: twelve tokens per round.

**The 1.5B is another story.** Its own step is only about twice as expensive as the small model's. With 32 users in chat the draft model made it
3.6% slower than plain. That is a small loss, but it is a loss, and it became the subject of Step 110.

> **Lesson:** four mistakes in the first version were found the same way: by a number that was worse than "always guess 4". The small model
> was cold. The planning took 1.7 ms. One cost was not counted. And an unlucky start switched guessing off for good. A simple
> alternative next to the clever one is the best alarm.

## 28.3 A head that reads the big model's thoughts (Step 109)

For gpt-oss-20b there is no small brother with the same tokenizer. There is something better: an **EAGLE-3 head**, published for exactly this
model.

A draft model has to understand the text by itself. The head does not. When the big model has computed a token, its hidden states already hold
most of what it will say next. The head takes those states from three depths, squeezes them, puts the last token beside them, and runs a single layer.

For the second guess there is no state of the big model yet, so the head uses its own output instead. Each further guess is therefore worse than
the one before.

**Where to keep the states?** In the KV block of each position, next to its keys and values. Then shared prefixes, copied blocks and waiting
requests all keep working without a line of new code. The price is 5.8 KB per token on top of 49.

| gpt-oss-20b, tokens/s | plain | with the EAGLE-3 head |
|---|---|---|
| chat, 1 / 8 / 32 users | 62 / 270 / 797 | **81 / 432 / 1,243** |
| code | 62 / 247 / 738 | **91 / 473 / 1,315** |
| edit | 62 / 322 / 1,150 | **124 / 704 / 1,835** |

It pays everywhere. The prediction for one user in chat was 66 to 85 tokens per second; the result was 81.4.

**The guesses had to be the right guesses.** A second version of the head was written straight from the published formulas, slow and plain. Over 48 rounds
both gave the same guesses.

**And one method that did not make it.** *P-EAGLE* gives all its guesses in one pass, with placeholders where the unknown tokens would be. We
predicted about 100 tokens per second for one user in chat and measured 70, later 80 with fixed kernel choices. The smaller head is as good,
so that is the one to use.

**Why does a mixture of experts gain less?** In a dense model eight rows use the same weights as one. In gpt-oss each token may choose other
experts, and their weights must be read too: 15.8 ms for one row, 27.9 for eight.

## 28.4 On by default (Step 110)

An option that doubles one user's speed and costs another 3% must be chosen by somebody who knows the difference. A default must not hurt
anybody. So the engine has to find out by itself when guessing pays, and find out cheaply.

- **Copying is on by default.** Finding a match takes 6 microseconds, and nothing is guessed when nothing matches.
- **Two drafters can work side by side.** In each round the plan with more expected tokens per second wins.
- **Trials got cheaper:** three rounds, at most four users, and the pause between trials grows from 16 to 256 steps when they fail.

The bar was set in advance: no case more than 2% slower than plain.

| | worst case | |
|---|---|---|
| n-gram, the default | −2.1% | the bar, just missed |
| draft model and n-gram, 7B | −4.0% | **broken** |
| draft model and n-gram, 1.5B | −7.7% | **broken** |
| EAGLE-3 and n-gram, gpt-oss-20b | +17% | faster in all 15 cases |

So a draft model stays something the user asks for. The default is the method that costs next to nothing.

## 28.5 Against vLLM's own guessing (Step 111)

vLLM guesses too. A fair comparison lets it: with the same EAGLE-3 head, a draft model, and its two ways of copying. The number of guesses is
fixed there, so several were tried and the best one counts. Tokens per second for 1 / 8 / 32 users:

| | Ember, guessing | vLLM, guessing |
|---|---|---|
| gpt-oss, chat | 75 / **412** / 1,149 | **76** / 399 / **1,222** |
| gpt-oss, code | **85** / 392 / 1,182 | 84 / **424** / **1,258** |
| gpt-oss, edit | **166** / **860** / **1,658** | 93 / 511 / 1,576 |
| 7B, chat | **72** / **507** / 1,306 | 63 / 485 / 1,106 |
| 7B, code | **136** / **826** / 1,598 | 124 / 791 / **1,681** |
| 7B, edit | **424** / **1,655** / **1,948** | 133 / 891 / 1,797 |

With plain decoding, vLLM gives 1,413 tokens per second for 32 users of the 7B in chat, more than either engine with guesses. There the best
guess is no guess.

**The edit rows need a warning.** vLLM's column is its draft model or head. It also has a method called *suffix*, which copies from the text and from
earlier replies. On the edit it is vLLM's best: 162 tokens per second for one user of gpt-oss, close to Ember's 166. With 32 users of the 7B
it is *faster* than Ember, 2,215 against 1,948.

**Our benchmark flattered it first.** Suffix remembers earlier replies, and we asked the same questions with 1, 8 and 32 users. So some answers were
already in its memory: 2,221 tokens per second on code. On a fresh server it was 630, half of plain decoding.

> **Lesson:** a method with a memory must be measured on a server that has not seen the questions. This time the mistake
> helped the other side. It had to be found all the same.

## 28.6 The first crowd waited 18 seconds

One run in Step 111 made no sense: 400 tokens per second where the next one gave 1,915.

On a machine that has never run a model, Ember times its 4-bit kernels once for each size of step. The warm-up exists so that no user pays for that. But
its largest step had 4,096 rows, and a real step holds up to 8,192. The first 32 users who arrived together paid for the missing one: **18.5 s**.

The first repair added a larger step to the warm-up. A stranger's machine still waited 8.2 s. The warm-up was made of *requests*, and requests go through
the prefix cache. It knew the start of the prompts already, so the step came out smaller than planned and landed in another size.

Now the warm-up calls the model directly, once for each size, with no cache in between. The first crowd's slowest first token fell to 1.26 s, most of it
real reading.

> **Lesson:** a warm-up made of requests goes through every cache that requests go through. And a check for "a machine that never ran this" has to be
> done on one.

## Summary

- If the drafter only names a token, sampling first and comparing afterwards is exact, and it needs nothing new on the GPU.
- For the 7B a small draft model gives 1.7× in chat and 3× on code for one user. Copying gives 6× on an edit.
- An EAGLE-3 head guesses from the big model's own hidden states. For gpt-oss-20b it was faster than plain decoding in every case.
- Only copying is on by default. A draft model can still cost a few percent with many users.
- Against vLLM with its own speculation: ahead for one user in most rows, behind with 32 users on code and in gpt-oss chat. On edits vLLM's suffix method is level
  with one user on gpt-oss and ahead with 32 on the 7B.
- A warm-up missed the step it was made for, twice.

**Next:** Chapter 29 leaves speed behind. Can somebody who has never seen Ember install it, and does a coding agent get along with it?
