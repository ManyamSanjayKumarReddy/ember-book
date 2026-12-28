---
title: "For strangers and for agents: one wheel, tool calls, and an engine that says why"
summary: Engine Steps 112–121. Ember becomes a package that a stranger can install without a compiler, one 4 MB file for every Python and PyTorch version. Then the focus moves to coding agents - tool calls that never vanish, a report of where the time went, a memory plan at the start. Two bugs in published test versions, an agent test that had to be thrown away, and the first coding tasks solved.
---

> **What you'll learn in this chapter**
>
> - Why a package with compiled GPU code normally needs a copy for every PyTorch version, and how Ember avoids it
> - What a "silent failure" is, and why an ugly error is better
> - How a model that can only write text runs a tool
> - What an engine can say about why a reply was slow
> - How a test can pass, or fail, without testing anything
> - Why testing with old versions of your tools hides what your users will meet

> **Key concepts**
>
> - **Wheel:** a zip file with a Python package ready to use, compiled parts included.
> - **ABI:** what compiled code expects of other compiled code: names, layouts, calling rules.
> - **Release candidate:** a published version that becomes the release if nobody finds a fault in it.
> - **Agent:** a program that gives a model a task and a list of tools, and loops: ask the model, run the tool it asks for, send back the
>   result.
> - **Tool call:** the text in which a model asks for a tool. The server recognises it and hands it over as data.
> - **Cache miss:** a part of the prompt that has to be read, because it is new, because something before it changed, or because it was forgotten.
> - **Silent failure:** the server cannot do what was asked, does something else, and says nothing.

This chapter covers engine Steps 112–121, from 23 to 28 December 2026. Until now this book asked how fast an engine can be. This chapter
asks two other questions: can somebody else use it, and what do they need it for?

## 29.1 One file for every machine (Step 116)

`pip install` has to work on a machine without a compiler. Rust is easy: Python has a stable interface for such modules. The C++ and CUDA kernels were
not, because they were PyTorch extensions. PyTorch's C++ interface changes with every release, so each kernel file fits exactly one version of PyTorch
and one of Python. That would mean dozens of files of 10 MB.

The way out is to need less. The kernels take plain pointers and numbers now, not PyTorch's tensors. Such an interface has not changed in decades.

- **C++:** plain functions, called from Python with the pointer of each array. They use the threads PyTorch has already started, since two teams of threads
  would fight for the same cores.
- **CUDA:** the kernel's source stayed as it was, byte for byte. It is compiled against a small stand-in for PyTorch's headers, in which a "tensor"
  only knows its address, sizes and type.

The result is **one wheel of 4.2 MB** for Python 3.10 and later and any Linux since 2018. The same file ran with PyTorch 2.7 and 2.16. The decode speed did not
change: 5.2, 5.5 and 6.5 ms per step for 1, 8 and 32 users, before and after.

**Around it** came what a stranger expects: a model is started by its name and downloaded; the engine chooses the device and the number format and says why;
one settings file, where a typo gets the line and the nearest right name; keys and limits for several people; a chat page; images.

> **Found by the image, not by the tests:** `ember serve` crashed on every machine without Triton, that is, on every CPU install. All our own
> machines had Triton. There is a test now that blocks it.

## 29.2 What are people struggling with?

By 23 December the engine was about level with vLLM on one GPU. That gives nobody a reason to switch. So we read what people complain
about: the titles of 21,197 issues opened in 2026 for five engines, and 1,628 comments. The counts are rough. The pattern was clear all the same:

- agents read the whole conversation again at every step, for minutes;
- tool calls disappear, and nobody says so;
- nobody knows in advance what will fit on the card.

None of these is about the last two percent of speed. So the plan changed: **coding agents on one GPU come first**.

## 29.3 No silent failures (Step 119b)

The first test version had a habit that many servers share. Ask it for something it does not know, such as a list of tools, and it dropped the
field and answered anyway. The agent then looked stupid, or the model did.

Eight kinds of request got a clear error with the reason instead. A reply cut off by a limit can be continued, and is word for word the one that
would have come without the limit.

> **Lesson:** an error with a reason is worse to look at and better to have.

## 29.4 A model that can only write runs a tool (Step 120a)

A model cannot open a file. It can write this:

```
<tool_call>{"name": "read_file", "arguments": {"path": "cart.py"}}</tool_call>
```

The server recognises the text and passes it on as data. The agent opens the file and sends its content back as a new message. Every family of models writes
this in its own way, and each one needs its own reader.

The important part is what happens when the text is *not* a proper call: a bracket is missing, or a backslash is wrong. Users of several engines report
empty answers. Ember returns exactly what the model wrote, with the reason beside it.

| 100 requests that need a tool | gpt-oss-20b | Qwen3-8B, 4 bits |
|---|---|---|
| a proper call | **100** | 94 |
| not valid: text and reason come back | 0 | 1 |
| still thinking at the test's limit of 4,096 tokens | 0 | 5 |

## 29.5 "Why was this slow?" (Step 120b)

Every reply now says where its time went: waiting for others, waking the model, reading the prompt, writing. And if text that was known had to be read
again, it says why:

```
about 1,536 tokens that were known had to be read again: the prompt changed at token 10 of 1,557, and what
comes after a change counts as new. The place, in this prompt: "…: 10:32. Line 0: …"
```

This is the most common fault in agents. Somebody puts the current time into the first line, and the whole prompt is new once a minute. On the
laptop the same prompt took 0.14 s when it was sent again unchanged, and 9.57 s when the clock in its first line had moved on.

Prompts are only compared within one key, so nobody learns anything about another person's text.

**And before anything is loaded**, a memory plan: weights, conversations and room to work against what the card has free, how many full conversations that makes,
and which setting to change if it does not fit.

## 29.6 The first agent test, thrown away (Step 120d)

The test: OpenCode, a real coding agent, gets a small Python project with four bugs. Fix them, add a feature, explain the files.

**The first run gave nonsense.** 0 of 100 tool calls, one reply of 26,664 tokens. The cause was one wrong word in the code that downloads a model. It asked for
`chbranchtemplate.jinja` instead of `chat_template.jinja`, the leftover of a careless search-and-replace. gpt-oss keeps its chat format only in that file,
so it got plain text instead of a chat. **Two published versions had this bug.** The laptop had the file from an older download, so no test saw it.

**The second run looked fine, and was worthless.** OpenCode had not found our settings and had quietly used its own model in the cloud. It had also sent that service
what it read. No keys were in it, but the results of all six tasks were void. The test now stops if Ember has not seen a request, and OpenCode's settings
allow only Ember.

**On the same machine** two test files crashed, each time somewhere else. The machine had installed the newest PyTorch, as every user does. All our GPU tests before
had used an old one. The new version no longer cleans up memory before it records a CUDA graph. If Python freed an old model's memory in the middle of a
recording, the recording was lost. This, too, was in the published versions.

> **Lesson:** test with what your users will get, not with what you have. And let a test prove that it tested the right thing.

With both repaired, the third run counted:

| OpenCode on one L4 | gpt-oss-20b | Qwen3-8B, 4 bits |
|---|---|---|
| fix the bugs | **all tests pass**, 12 steps | described the fixes, changed nothing |
| add a feature with a test | **all tests pass**, 16 steps, 35 s | wrote it, but the old bugs were still there |
| explain the files | done, 25 s | done, 40 s |
| the step before, found in the cache | all of it, at every step | all of it, at every step |

While it fixed the bugs, gpt-oss was sent 86,208 tokens in 12 steps. Ember read 7,644 of them. From the second step on, the first token came after 0.05 to
0.12 s. One run per task: this shows that it works, and says little about which model is better.

## 29.7 Three loose ends (Step 120f)

1. **Requests waited for room they never used.** Ember reserved memory for the longest possible reply, so only three of eight open requests could run. Now each
   gets room for its next 1,024 tokens. If memory really runs out, the last one steps back and goes on later, word for word. All eight ran at once.
2. **The first start of Qwen3-8B took 353 s**, spent on timing kernels. It now says what it is doing. For this model on this card the timings come with
   Ember: 32 s.
3. **"One user is 3.4% slower than before."** It was not. The same version, started twice, gave 80.3 and 89.5 tokens per second when other servers sat on the same card.
   Alone on it, in turns, the two versions differed by 0.1%.

The last piece is one command. `ember connect opencode` asks the running server for its models and writes the agent's settings, with the lesson of the
second run built in. With it came the fourth test version, and the engine's code moved into one folder per job.

## Summary

- Kernels that take plain pointers fit every version of Python and PyTorch: one wheel of 4.2 MB.
- Being as fast as vLLM is no reason to switch. Agents that work, and an engine that explains itself, may be.
- A call that cannot be read comes back as text with the reason. A request that cannot be served gets an error.
- Every reply reports where its time went, and which change in the prompt made the engine read it again.
- Two published versions had bugs that our own machines hid: an old copy of a file, and an old PyTorch.
- With gpt-oss-20b, OpenCode solved both coding tasks on Ember, and every step found all of the one before in the cache.

**Next:** Chapter 30. The models that people ask for most, Qwen3.5 to 3.8, do not fit this cache at all.
