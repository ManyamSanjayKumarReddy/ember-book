---
title: Speculative decoding
summary: Guessing several tokens cheaply and checking them all in one pass of the big model - the accept/reject rule that keeps the output exactly the same, two kinds of drafter, a benchmark ruined by a battery and a browser, an honest accounting of where a round's time goes, and an adaptive policy that is never slower.
---

> **What you'll learn in this chapter**
>
> - Why a memory-bound model can check five tokens for not much more than the cost of generating one
> - The accept/reject rule that makes speculative decoding *lossless*, and why it works
> - Two drafters: a small model of the same family, and prompt lookup, which copies earlier text and costs nothing
> - How to prove a subtle probability rule correct before it goes anywhere near the engine
> - How a benchmark run on battery, with a busy browser, produced numbers that contradicted themselves
> - Where a speculative round's time really goes, and why a draft 3× smaller isn't 3× cheaper
> - Adaptive speculation: choosing how many tokens to guess every round from measured costs

> **Key concepts**
>
> - **Draft model / target model:** a cheap model guesses the next tokens; the model whose output we want (the
>   target) checks them. They must share a tokenizer.
> - **Speculation length $k$:** how many tokens the drafter guesses per round.
> - **Verification:** one target forward pass over the guesses.
> - **Acceptance rate $\alpha$:** the fraction of guesses the target agrees with.
> - **Lossless:** the output is exactly what the target alone would produce (greedy), or has exactly the same
>   probabilities (sampling).
> - **Bonus token / residual distribution:** the extra token each round gets from the target; what a rejected guess
>   is replaced with.
> - **Prompt lookup (n-gram) drafting:** guessing by copying what followed the same words earlier in the text.
> - **Rollback:** discarding the KV cache entries of rejected guesses by moving the cache's length back.

## 9.1 The idea

Batching (Chapter 8) used the arithmetic that sits idle while a decode step waits for weights, by giving it other
users' tokens. With a single user there are no other tokens. Speculative decoding manufactures some.

A cheap **drafter** guesses the next $k$ tokens. The **target** model then runs *one* forward pass over all of them,
which costs much less than $k$ separate decode steps, because it reads the weights once (the small-batch kernel of
Chapter 8 again). That pass gives the target's own prediction after each guess, so the engine can see where the
target agrees, keep that run of tokens, and replace the first wrong guess with the target's own choice.

One round with $k = 4$, from the plan written before any code (Step 25):

```
history: ... "The cat sat"      pending token: "sat" (sampled, not yet in the target's KV cache)
1. DRAFT  (0.5B, 4 tiny steps):  guesses  " on"  " the"  " mat"  "."
2. VERIFY (1.5B, ONE pass over 5 tokens: "sat" " on" " the" " mat" "."):
          target's own choice after each:  " on"✓  " the"✓  " rug"✗
3. ACCEPT " on" " the", then add the target's own correction " rug"  →  3 tokens from 1 big pass
4. ROLLBACK both KV caches to just after " the" (" mat" and "." were wrong)
```

Every round produces at least one token (the target's own), so speculation can never stall. If all $k$ guesses are
right, the verify pass also provides a free **bonus** token after the last one: $k + 1$ tokens in one round.

**Rollback is free.** The KV cache entries for " mat" and "." were written during the verify pass, but rolling back
is just setting the cache's length to the last valid position. Attention never reads past the length, and the stale
entries are overwritten later (the same trick prefix caching uses).

### Will it pay off here? A prediction

The engine had a natural pair: **Qwen2.5-0.5B drafting for Qwen2.5-1.5B**. The first check was whether they can
work together at all. They can: their `tokenizer.json` files are byte-identical (same MD5) with the same 151,936-token
vocabulary. SmolLM2 can't draft for either; its tokenizer is different.

With acceptance rate $\alpha$ per guess, a round produces on average

$$
E[\text{tokens}] = 1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

(the target's guaranteed token, plus each guess, which survives only if every guess before it did). A round costs
$k$ draft steps plus one verify pass over $k + 1$ tokens. With the costs measured so far (draft ≈ 33 ms per step,
target ≈ 97 ms per token, a 5-token verify ≈ 130 ms), $k = 4$ gives a round of about 260 ms. At $\alpha = 0.7$ that
is 2.8 tokens per round, **10.7 tok/s: no better than plain decoding (10.6)**. At $\alpha = 0.8$, about 12.8 tok/s.

The prediction, written down before measuring: **only a modest gain from the 0.5B draft**, because it is only about
3× cheaper than the target. Published speed-ups of 2–3× use drafts 10–50× cheaper. That is why a second drafter was
planned: **prompt lookup**, whose guesses cost almost nothing.

## 9.2 The accept/reject rule

With greedy decoding the rule is obvious: accept guesses while they equal the target's top choice. With sampling it
isn't. The target doesn't have "a choice", it has a distribution $p$, and the drafter guessed from its own
distribution $q$. Keeping a guess just because the target *might* have sampled it would change the output
distribution. The rule that keeps it exact (Leviathan et al. 2023; Chen et al. 2023):

> For each guess $d$, accept it with probability $\min\!\left(1, \dfrac{p(d)}{q(d)}\right)$.
> On the first rejection, draw a replacement from the **residual** $\max(0, p - q)$, renormalised, and stop.
> If every guess is accepted, draw a bonus token from the target's last distribution.

**Why the output is distributed exactly as $p$.** Take one token $x$. Where the drafter *under*-estimates it
($q(x) < p(x)$), a guess of $x$ is always accepted, and the probability the drafter is missing comes back through the
residual draw, which only contains tokens where $p > q$. Where the drafter *over*-estimates it ($q(x) > p(x)$), a guess
of $x$ is accepted only $p(x)/q(x)$ of the time, trimming exactly the excess, and the residual never produces $x$.
Adding both paths, every token comes out with probability exactly $p(x)$. With greedy decoding $p$ and $q$ put all
their probability on one token each, and the rule reduces to "accept while the guess equals the target's top token".

This is why the sampler of Chapter 3 was split into `distribution()` and `draw()`: the rule needs the *exact*
probabilities the sampler would draw from, after temperature, top-k, top-p and min-p. Using the raw softmax would
silently change the output.

```python
def verify(p_rows, q_rows, drafts, rng) -> tuple[list[int], int]:
    out: list[int] = []
    for i, d in enumerate(drafts):
        p, q = p_rows[i], q_rows[i]
        q_d = 1.0 if q is None else float(q[d])
        p_d = float(p[d])
        if q_d > 0 and float(torch.rand(1, generator=rng)) < min(1.0, p_d / q_d):
            out.append(d)
            continue
        # Rejected: sample from what p has *more* of than q.
        if q is None:
            residual = p.clone()
            residual[d] = 0.0
        else:
            residual = (p - q).clamp(min=0.0)
        if float(residual.sum()) <= 0.0:      # p == q exactly: any p-sample is fine
            residual = p
        out.append(int(torch.multinomial(residual / residual.sum(), 1, generator=rng)))
        return out, i
    out.append(int(torch.multinomial(p_rows[len(drafts)], 1, generator=rng)))
    return out, len(drafts)
```

`q = None` means the drafter was *certain*: a point mass on its guess, which is what a copying drafter is. Then
$q(d) = 1$, a guess is accepted with probability $p(d)$, and the residual is $p$ with $d$ removed.

### Proved on toy inputs first

A mistake in this rule would be invisible in the engine: the model would still write fluent text, just from a
slightly wrong distribution. So it was tested in isolation before being wired in (Step 26).
`tests/test_speculative_math.py` draws 100,000 times from random 8-token distributions and compares the frequency of
every token with $p$:

| | max \|frequency − p\| | acceptance rate measured | theory: $\sum_x \min(p(x), q(x))$ |
|---|---|---|---|
| trial 0 | 0.0013 | 0.450 | 0.450 |
| trial 1 | 0.0020 | 0.470 | 0.468 |
| trial 2 | 0.0013 | 0.374 | 0.374 |
| point-mass (n-gram) drafter | 0.0016 | 0.157 | |

Frequencies match $p$ to within sampling noise (about 0.0015 at this sample size), and the acceptance rate matches the
theoretical $\sum \min(p, q)$. Greedy cases are tested too: drafts `[3, 5, 2]` against a target choosing `[3, 5, 7]`
keep `[3, 5, 7]` (two accepted plus the correction), and all-correct drafts produce the bonus token.

## 9.3 Two drafters

**A draft model.** Qwen2.5-0.5B, with its own KV cache and its own prefix cache. Before guessing, it *catches up* on
any tokens it hasn't seen: the prompt, or tokens produced during normal (non-speculative) steps. Then it runs $k$
single-token steps, sampling each guess from its own distribution $q$.

**Prompt lookup (n-gram).** No model at all. Find the last 4 tokens (then 3, then 2) earlier in the text, and guess
whatever followed them there:

```python
def ngram_propose(tokens: list[int], k: int, max_n: int = 4, min_n: int = 2,
                  search_window: int = 4096) -> list[int]:
    """Guess the next k tokens by finding the last n tokens earlier in the text.

    E.g. if the text ends with "... def foo(x" and "def foo(x" appeared before,
    followed by "): return x", guess "): return x". Tries the longest n first
    (a longer match is a stronger hint). Returns [] if nothing matches.
    """
    lo = max(0, len(tokens) - search_window)
    for n in range(max_n, min_n - 1, -1):
        tail = tokens[-n:]
        # Search backwards: the most recent occurrence is usually the best guess.
        for start in range(len(tokens) - n - 1, lo - 1, -1):
            if tokens[start:start + n] == tail:
                follow = tokens[start + n:start + n + k]
                if follow:
                    return follow
    return []
```

It costs about 0.3 ms, needs no extra memory, and works with any model. It only guesses well when the answer repeats
text that is already in the conversation: editing code, rewriting a paragraph, quoting a document. In open-ended chat
it rarely finds anything.

## 9.4 In the engine

Speculation runs only when **one** request is active and decoding (Step 27). With several users, batching already
uses the spare arithmetic, so the engine takes normal steps. A speculative step:

1. the drafter proposes up to $k$ tokens;
2. the target runs **one** forward pass over `[pending token + guesses]`, returning logits at every position;
3. `verify` decides what to keep;
4. the kept tokens go through the normal output path of Chapter 3, one by one, so stop strings, streaming and
   `max_tokens` behave exactly as before;
5. both KV caches roll back to the last valid position.

Options: `--draft models/Qwen2.5-0.5B-Instruct` or `--draft ngram`, and `--spec-k`; `--stats` prints rounds, guesses
and acceptance.

### The lossless check

The non-negotiable test: greedy output with speculation must be *identical* to greedy output without it
(`tests/test_speculative.py`, 3 prompts each):

| Target ← drafter | $k$ | Identical | Acceptance | Tokens / rounds |
|---|---|---|---|---|
| SmolLM2 ← SmolLM2 (itself) | 2 | 3/3 | **100%** | 130 in 44 rounds (= $k + 1$ per round ✓) |
| SmolLM2 ← SmolLM2 | 5 | 3/3 | 100% | 130 in 22 |
| SmolLM2 ← n-gram | 2 / 5 | 3/3 | 60% / 47% | |
| **Qwen-1.5B ← Qwen-0.5B** | 2 | **3/3** | **95%** | 83 in 29 |
| **Qwen-1.5B ← Qwen-0.5B** | 5 | **3/3** | **88%** | 83 in 16 |
| Qwen-1.5B ← n-gram | 2 / 5 | 3/3 | 75% / 64% | |

The first two rows are a trick worth stealing. A model drafting for *itself* must have 100% acceptance and exactly
$k + 1$ tokens per round. Anything less points straight at a bug in rollback or cache bookkeeping, independent of how
good any real drafter is.

Also checked: `max_tokens` of 1, 2 and 7 gives exactly that many tokens, and `stop=["7"]` still cuts in the right
place when several tokens arrive in one round.

## 9.5 Is it faster? The benchmark that lied

The speed test (Step 28) used Qwen-1.5B int8 as the target, greedy, 128 tokens, on three kinds of task: **chat**
(an open-ended explanation), **code** (write a function) and **edit** (rewrite a given text with one small change,
the best case for copying). The first results didn't add up:

- n-gram on chat ran at 3.5 tok/s, **3× slower than no speculation**, although most of its steps proposed nothing
  and should have been ordinary ~10 tok/s steps;
- the 0.5B draft on edit was faster at $k = 6$ than at $k = 4$, with lower acceptance;
- the 0.5B draft on code had 94% acceptance and 4.7 tokens per round, which the formula says is ≈ 18 tok/s; it
  measured 9.4.

The build log refused to draw conclusions from them, and Step 29 timed each part of a round instead of guessing. The
bookkeeping was negligible (0.3 ms each for the sampler and n-gram). But **a forward pass was not monotonic in the
number of tokens**: 1 token took 93.5 ms, 2 tokens 221.7 ms, 5 tokens 165.3 ms. Isolating one kernel gave impossible
results: the same matrix took 4.2 ms for 1 row where Chapter 8 had measured 1.47 ms for the identical code and shape.

**The cause was the machine, not the code.** The laptop was **on battery** (CPU governor `powersave`, cores idling at
600–800 MHz), and **a browser was busy in the background** at about 170% CPU, with a load average of 4.85, while the
engine depended on just 2 performance cores. Conditions also changed during the run. The whole table was discarded.

> **A benchmark measures the code *and the machine it ran on*.** Results that contradict each other, like more work
> finishing faster, are the signal to check the environment first.

The checks recorded in the build log, to run before every benchmark:

```bash
cat /sys/class/power_supply/BAT*/status          # want: Charging / Full (not Discharging)
cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
uptime                                           # load average should be low (< 1) when idle
ps -eo pcpu,comm --sort=-pcpu | head             # nothing else busy
```

They are now built into the benchmark as warnings (Chapter 5).

### Re-measured on AC power

On AC power with the browser idle (Step 29b), the kernels behaved: monotonic in rows, and the 1-row time was 1.12 ms,
*faster* than Chapter 8's 1.47 ms. Whole forward passes, returning all logits (what verification needs), 200 tokens
of context:

| Model | 1 token | 2 | 3 | 5 | 7 |
|---|---|---|---|---|---|
| Qwen-1.5B int8 (target) | 90.2 | 118.5 | 130.2 | 155.1 | 197.8 ms |
| Qwen-0.5B int8 (draft) | 31.5 | 41.1 | 47.1 | 58.0 | 69.7 ms |

Two corrections to the prediction: a draft step costs **0.35×** a target step (as predicted, only ~3× cheaper), and
verifying 5 tokens costs **1.72×** a decode step, not 1.3×. Part of that is the output layer: verification needs logits
at *every* position, and the 151,936-row vocabulary projection goes from 11.6 ms for 1 row to 21.2 ms for 5.

The speed test, re-run under these conditions (decode tok/s, with acceptance and tokens per round):

| | chat | code | edit |
|---|---|---|---|
| no speculation | 10.6 | 10.3 | 10.4 |
| 0.5B draft $k=2$ | 9.8 (65%, 2.3) | 12.2 (94%, 2.9) | 11.3 (93%, 2.8) |
| 0.5B draft $k=3$ | 9.9 (60%, 2.8) | 13.0 (92%, 3.7) | 12.1 (97%, 3.7) |
| 0.5B draft $k=4$ | 9.8 (59%, 3.3) | **13.7** (94%, 4.7) | 13.1 (96%, 4.8) |
| 0.5B draft $k=6$ | 8.0 (45%, 3.6) | 13.3 (89%, 6.3) | 12.1 (90%, 6.1) |
| n-gram $k=4$ | 9.7 (16%) | 9.4 (31%) | **21.1** (91%, 5.1) |
| n-gram $k=8$ | 8.8 (8%) | 8.9 (18%) | 14.2 (77%, 7.8) |

Now it made sense:

- **0.5B draft:** code **1.33×** faster, edit 1.26×, and **chat slower at every $k$**. 59–65% acceptance doesn't pay
  for the draft.
- **n-gram:** edit **2.0×** faster, because the answer copies the prompt. On chat and code it rarely matches, and
  its wrong guesses still make the verify pass bigger, so it is about 10% slower.
- **Larger $k$ isn't always better:** acceptance drops and every guess costs time.

### Where a round's time goes

Timing each part of a round (code task, 0.5B draft, $k = 4$, 27 rounds):

| Part | Per round |
|---|---|
| draft model: ~4 forward passes (catching up on last round's final 2 tokens + 3 guesses) | 163 ms |
| target verify pass (5 tokens, all logits) | 157 ms |
| `verify` + sampler bookkeeping | 3 ms |
| **total** | **325 ms** for 4.7 tokens → 14.5 tok/s |

**The drafting costs as much as the verification.** A draft with a third of the parameters isn't a third of the cost
per step, because every forward pass carries fixed costs: the same 151,936-entry output layer, Python, waking threads.
With this pair, 1.33× on code is about the best possible.

## 9.6 Adaptive speculation

No fixed setting won everywhere: speculation helped code and edits and hurt chat, and the best $k$ depended on the
acceptance rate, which changes from prompt to prompt and within one answer. So Step 30 chose $k$ **every round**,
with a small cost model:

- **A running estimate of $\alpha$** per sequence. A round that guesses $k$ and keeps $n$ is $n$ successes out of
  $n + 1$ trials if a guess was rejected, or $n$ out of $n$ if all were kept. Older rounds fade, so the estimate
  follows the text (from copying code to writing prose, say).

```python
class Acceptance:
    def __init__(self, prior: float = 0.75, prior_weight: float = 4.0, decay: float = 0.85):
        self.hits = prior * prior_weight
        self.trials = prior_weight
        self.decay = decay

    def update(self, n_drafted: int, n_accepted: int) -> None:
        if n_drafted <= 0:
            return
        self.hits = self.hits * self.decay + n_accepted
        self.trials = self.trials * self.decay + n_accepted + (n_accepted < n_drafted)

    @property
    def alpha(self) -> float:
        return self.hits / self.trials
```

- **Costs measured online** on this machine, as running averages: the target's time per chunk size, and the draft's
  time per guess.
- **Choose the $k$ from 0 to `spec_k` that maximises expected tokens per unit of cost**:

$$
k^* = \arg\max_{k} \frac{E_\alpha(k)}{k \cdot r + \dfrac{t_{\text{verify}}(k+1)}{t_{\text{decode}}}}
$$

where $r$ is the cost of one draft guess relative to a target decode step (about 0 for n-gram). $k = 0$ means a plain
decode step.

- **Probing.** Once $\alpha$ is low the policy stops guessing, and would never learn that the text became predictable
  again. So every 8th idle round guesses one token anyway. For n-gram the probe is free: after a plain step, check
  whether the n-gram guess *would* have matched.

The prediction: chat about as fast as no speculation, code at the best fixed $k$, edit with n-gram around 20 tok/s.
One setting, safe for everything.

### Another benchmark problem: heat

The first adaptive run was inconclusive, again because of the benchmark. The same fixed configurations as ten minutes
earlier came out very differently (n-gram edit 15.9 instead of 21.1). Right after the run, the **CPU package was at
87 °C**. A ten-minute run heats this thin laptop until it lowers its boost clock, and the configurations ran one after
another, so **later rows got a slower machine.**

The method was fixed for good:

- load the target and draft **once**, and switch drafter settings between runs;
- **interleave**: each repetition runs every configuration on every task in turn, so heat and background load hit all
  configurations equally instead of punishing whichever runs last;
- repeat 3× and keep each cell's **best** run;
- record the CPU temperature at the start and end.

That method (interleaved, repeated, conditions recorded) is used for every comparison in the rest of the book and is
described in full in Appendix D.

### The cost model was too optimistic

Interleaved, best of 3, the n-gram policy met its goal and the draft-model policy didn't: it was slower than no
speculation on chat (9.5 against 10.7) and slower than fixed $k = 4$ on code. It guessed too much.

The diagnosis: the cost model measured only the single-token draft forward pass inside the guessing loop, about
32 ms. The true cost per guess, from the round breakdown above, is 163 ms / 4 ≈ **41 ms**: it also includes catching
up on last round's tokens, the sampler and Python. A cheaper-looking draft made speculating look profitable on chat.
Probing also cost more than expected: after 8 idle rounds the draft first has to catch up on 8 tokens.

Two fixes: measure the draft's cost as **the whole propose call divided by the number of guesses** (overheads
included), and **back off probing**: if a probe still says "don't guess", double the gap before the next one
(8 → 16 → … → 64), and reset it as soon as guessing pays.

**After the fix** (interleaved, best of 3, CPU 81–97 °C):

| | chat | code | edit |
|---|---|---|---|
| no speculation | 11.0 | 11.2 | 10.9 |
| 0.5B draft $k=4$ (fixed) | 10.3 (59%) | 14.4 (94%, 4.7) | 13.9 (96%, 4.8) |
| n-gram $k=4$ (fixed) | 10.9 (16%) | 11.7 (31%) | 24.9 (91%, 5.1) |
| 0.5B draft adaptive $k \le 6$ | 9.7 (60%) | 14.1 (94%, 5.1) | 12.3 (94%, 3.9) |
| **n-gram adaptive $k \le 8$** | **11.0** (21%) | **11.9** (48%) | **21.5** (94%, 4.8) |

Even with best-of-3, run-to-run noise was about 10% (n-gram $k = 4$ on edit: 21.8 in the previous run, 24.9 here),
so smaller differences mean nothing on this laptop.

Tracing the chat case round by round showed why the draft model can't win there. The acceptance estimate stays
between 0.55 and 0.85, so the policy mostly runs one-guess rounds: about 155 ms for 1.64 tokens, against about 105 ms
for a plain step on a hot CPU. With ~60% acceptance and a draft costing 0.4 of a target step, **speculation on chat
is break-even**. Whether a run shows +9% or −10% depends on the noise, not on the policy. Below 50% acceptance the
policy stops guessing, which a unit test checks.

## 9.7 Conclusions

1. **Speculative decoding is lossless:** greedy outputs identical to plain decoding in every test, and sampled
   distributions matching the target within 0.002.
2. **n-gram with adaptive $k$ is the default**: **2.0–2.3× on edits and rewrites**, about 1.05× on code, and never
   slower on chat. No extra memory, no extra model, works with any model: `--draft ngram --spec-k 8`.
3. **The 0.5B draft gives 1.3× on code and edits** (fixed $k = 4$ is as good as adaptive) and nothing on chat,
   because it is only 3× smaller than its target. Bigger wins need a much smaller draft relative to the target, such
   as 0.5B drafting for a 7B model.
4. **The prediction held** ("a modest gain from the 0.5B draft; n-gram helps on edits"). The surprise was how much the
   draft's fixed per-step costs matter: 41 ms per guess against a 32 ms raw forward pass.
5. **Benchmark method:** AC power, a quiet machine, interleaved configurations, best of N, temperature recorded. The
   engine now warns about battery, load and heat before benchmarking.

## Summary

- Decode is memory-bound, so the target can verify $k$ guesses in one pass for much less than $k$ decode steps.
- Accept each guess with probability $\min(1, p/q)$; on rejection draw from $\max(0, p - q)$. The output has exactly
  the target's distribution. Prove it on toy distributions before using it.
- Rollback is setting the KV cache length back. A model drafting for itself must accept 100%: a free bug detector.
- A benchmark on battery with a busy browser gave self-contradicting numbers; discard such runs. Heat makes later runs
  slower; interleave configurations and keep the best of N.
- Drafting with a 3×-smaller model cost as much per round as verifying; fixed per-pass costs dominate small models.
- Adaptive $k$ from measured costs and a decaying acceptance estimate: n-gram adaptive is 2× on edits and never slower
  elsewhere.

**Next:** Part IV goes down to the hardware. Chapter 10 moves the hot loop into Rust, with SIMD kernels and work
stealing across fast and slow cores.
