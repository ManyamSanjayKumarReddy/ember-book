---
title: An OpenAI-compatible server
summary: Putting the engine behind the same HTTP API as OpenAI, so any existing client can use it - endpoints, streaming with Server-Sent Events, a worker thread that owns the model, and stopping work the moment a client walks away.
---

> **What you'll learn in this chapter**
>
> - Why speaking OpenAI's API is the single most useful thing a local engine can do
> - The four endpoints, the request and response shapes, and the fields that matter
> - How streaming works on the wire: Server-Sent Events, chunk by chunk, ending in `[DONE]`
> - Why the web server must never run model code itself, and the thread-plus-queue design that keeps it responsive
> - How to stop generating within one token when a client disconnects, and the Python async trap that makes this harder than it looks
> - How Part I ended: a verified engine, a chat CLI, a server, and a private Git repository

> **Key concepts**
>
> - **API / endpoint:** a URL a program can call with a defined request and response format.
> - **OpenAI-compatible:** accepting the same requests and returning the same responses as OpenAI's API, so client
>   code written for OpenAI works by changing only the base URL.
> - **SSE (Server-Sent Events):** a simple way for a server to push a stream of messages over one HTTP response, each
>   a `data: ...` line followed by a blank line.
> - **Event loop:** the single thread in an async web server that handles every connection; anything slow that runs
>   on it stalls all of them.
> - **Cancellation:** stopping work for a request whose client has gone away.

## 4.1 Why OpenAI's API

There are hundreds of programs that can talk to a language model: chat front-ends, coding assistants, agent
frameworks, evaluation tools, the `openai` client library in every major language. Almost all of them speak one
protocol, OpenAI's HTTP API, and almost all of them let you change the **base URL**. An engine that answers that
protocol plugs into all of them at once, without a line of client code. vLLM, SGLang, llama.cpp's server, Ollama and
TGI all do this for the same reason.

So the last piece of Part I (Step 7) is `engine/server.py`: about 260 lines that make Ember look like OpenAI to the
outside world.

```bash
python -m engine serve                    # http://127.0.0.1:8000/v1
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="anything")
reply = client.chat.completions.create(
    model="local",
    messages=[{"role": "user", "content": "Count from 1 to 5."}],
)
print(reply.choices[0].message.content)
```

The API key can be any string: there is no account system on a laptop. The server binds to `127.0.0.1` by default,
so only programs on the same machine can reach it. Opening it to the network is a deliberate choice
(`--host 0.0.0.0`), not an accident of the defaults.

## 4.2 The endpoints

| Endpoint | What it does |
|---|---|
| `GET /v1/models` | Lists the one loaded model, with its context length |
| `POST /v1/chat/completions` | A conversation in, the assistant's reply out (the main one) |
| `POST /v1/completions` | Raw text in, a continuation out (no chat template) |
| `GET /health` | Status: running and waiting requests, prefix-cache statistics |

The request bodies are Pydantic models listing only the fields Ember uses. Everything else a client sends is ignored
rather than rejected (`extra="ignore"`), because clients routinely send fields a local engine has no use for
(`user`, `logit_bias`, `n`) and refusing them would break those clients:

```python
class _Common(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    repetition_penalty: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stop: str | list[str] | None = None
    seed: int | None = None
    stream: bool = False
    stream_options: dict | None = None
```

A few compatibility details that clients depend on:

- **`max_completion_tokens` and `max_tokens`** mean the same thing; OpenAI renamed one to the other, and clients send
  either.
- **`stop`** can be one string or a list.
- **`content` can be a list of parts** (`[{"type": "text", "text": "..."}]`), the format multimodal clients use even
  for plain text. Ember joins the text parts:

```python
def _text_content(content: Any) -> str:
    # OpenAI allows content to be a list of parts: [{"type": "text", "text": "..."}]
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content or ""
```

- **`top_k`, `min_p` and `repetition_penalty`** aren't in OpenAI's API, but vLLM and others accept them, so clients
  that know about local engines send them. Ember accepts them too.
- **`usage`** reports prompt and completion token counts, plus `prompt_tokens_details.cached_tokens`, the field
  OpenAI uses for its own prompt caching. Chapter 7 fills it in from Ember's prefix cache.

The chat endpoint formats the messages with the model's own chat template (Chapter 3). If the template rejects the
conversation (some refuse two user messages in a row), the client gets an HTTP 400 with the template's message,
not a crash. A prompt longer than the context is also a 400, before any work starts.

## 4.3 Streaming on the wire

With `"stream": true`, the reply arrives token by token as **Server-Sent Events**: one long HTTP response with
`Content-Type: text/event-stream`, in which each message is a line starting `data: ` followed by a blank line. For a
chat completion each message is a small JSON "chunk" carrying a `delta`:

```
data: {"id":"chatcmpl-3f…","object":"chat.completion.chunk","created":…,"model":"…","choices":[{"index":0,"delta":{"content":"1","role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-3f…","object":"chat.completion.chunk",…,"choices":[{"index":0,"delta":{"content":", 2"},"finish_reason":null}]}

…

data: {"id":"chatcmpl-3f…","object":"chat.completion.chunk",…,"choices":[{"index":0,"delta":{"content":""},"finish_reason":"stop"}]}

data: [DONE]
```

The first chunk carries `"role": "assistant"`, the last one the `finish_reason`, and the stream ends with the literal
`data: [DONE]`. If the client asked for `stream_options: {"include_usage": true}`, one more chunk with an empty
`choices` list and the `usage` counts comes just before `[DONE]`. Clients depend on all of these details; the
official `openai` library, for example, uses `[DONE]` to know the stream ended normally.

```python
def sse(choice: dict | None, extra: dict | None = None) -> str:
    obj = {"id": rid, "object": kind + ("" if not is_chat else ".chunk"),
           "created": created, "model": engine.name,
           "choices": [choice] if choice else []}
    obj.update(extra or {})
    return f"data: {json.dumps(obj)}\n\n"
```

The text in each chunk is whatever the stream decoder and stop-string logic of Chapter 3 released: complete
characters only, and never the start of a stop string.

If something fails after the stream has started, the HTTP status is already 200 and can't be changed. The server
sends the error as one more event (`data: {"error": {"message": ...}}`) and then ends the stream normally, so the
client gets a message instead of a dropped connection.

## 4.4 Never run the model on the event loop

The web framework is FastAPI, which runs on an **event loop**: one thread juggles every open connection, switching
between them whenever one is waiting. That works beautifully as long as nothing on the loop takes long. A forward
pass takes from about 50 ms (one decode step of the smallest model) to over a second (a 256-token prompt chunk). Run one on the event loop and, for that time, the server can't accept a connection, answer
`/health` or send a token to anyone.

So model code never runs in a request handler. The design written into the build log before coding:

```
HTTP request ──► Request object ──► queue ──► [one worker thread] ──► Engine
     ▲                                                │
     └────────── tokens streamed back via an asyncio queue ◄────┘
```

- **One worker thread owns the model.** It is the only thread that ever touches the weights or a KV cache, so there
  are no locks around them.
- **Handlers are `async` and only wait.** A handler tokenizes the request, puts it on a thread-safe queue, and awaits
  chunks on its own `asyncio.Queue`.
- **The worker hands chunks back safely.** An `asyncio.Queue` must only be touched from its event loop, so the
  worker never calls it directly. It schedules the call on the loop instead:

```python
@dataclass
class GenRequest:
    prompt_ids: list[int]
    params: SamplingParams
    loop: asyncio.AbstractEventLoop
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    cancelled: bool = False

    def emit(self, item: Any):
        # Called from the worker thread; hand the item to the event loop safely.
        self.loop.call_soon_threadsafe(self.out.put_nowait, item)
```

In the first version (Step 7) the worker took one request at a time, in arrival order: two simultaneous requests
were queued and both answered, the second after the first. The build log noted that this worker loop "is exactly where
continuous batching will go later". It did: today the loop admits every request that has arrived and runs one engine
step that advances all of them together (Chapter 8). The shape of the server didn't have to change for that.

```python
def _worker(self):
    eng = self.engine
    while True:
        if not eng.has_work():
            self._admit(self.queue.get())        # idle: sleep until a request comes
        while True:                              # admit everything that has arrived
            try:
                self._admit(self.queue.get_nowait())
            except queue.Empty:
                break
        for seq in eng.running + eng.waiting:    # clients that went away
            if seq.owner is not None and seq.owner.cancelled:
                seq.cancelled = True
        try:
            eng.step()
        except Exception as e:                   # report to every affected client
            for seq in eng.abort_all():
                if seq.owner is not None:
                    seq.owner.emit(e)
                    seq.owner.emit(_DONE)
```

An idle worker blocks on `queue.get()` and uses no CPU. If a step raises, every request in that step gets the error
and the worker carries on with the next request, instead of dying and leaving the server answering nobody.

## 4.5 Stopping when the client leaves

People close browser tabs and press Ctrl-C. When a client disconnects in the middle of a 500-token answer, every
token generated after that is wasted compute, and on a laptop it delays the next person's request by seconds. So
the requirement was: **stop generating within one token** of a client disconnecting.

The mechanism is simple. A request has a `cancelled` flag; the worker checks it before every step and drops
cancelled sequences. The hard part was setting the flag reliably.

The obvious place is the inner generator that reads chunks from the queue, and setting it only there is not enough.
The reason is a Python subtlety, recorded as the lesson of Step 7: when Starlette sees a client disconnect, it cancels the *outer* streaming
generator, the one passed to `StreamingResponse`. A nested async generator inside it isn't closed promptly; its
`finally` block may run much later, at garbage collection. A flag set only there leaves the worker generating for a
client that has gone.

The fix is to set the flag in the `finally` of the **outer** generator, which does run when the response is
cancelled:

```python
async def event_stream():
    first = True
    try:
        async for c in chunks():
            ...
    except Exception as e:
        yield f"data: {json.dumps({'error': {'message': str(e)}})}\n\n"
    finally:
        # Runs on normal end *and* when the client disconnects
        # (Starlette cancels this generator), so the worker stops.
        req.cancelled = True
    yield "data: [DONE]\n\n"
```

Setting `cancelled` on a request that has already finished is harmless, so the same line covers both the normal and
the abandoned case.

**The check:** a client starts a long streaming request and disconnects after a few tokens; a second request is sent
straight after. The second request was answered in **0.84 s**, instead of the ~20 s it would wait if the abandoned
generation ran to the end.

## 4.6 Tested with the real client

The server was tested with the official `openai` Python library rather than hand-made requests, because the point is
compatibility with what clients actually send and expect (Step 7):

| Test | Result |
|---|---|
| `GET /v1/models`, `GET /health` | ✅ |
| Chat completion, non-streaming, with `usage` token counts | ✅ |
| Streaming (SSE) token by token, plus `stream_options.include_usage` | ✅ |
| `stop=["5"]` when counting → `'1, 2, 3, 4, '`, `finish_reason: "stop"` | ✅ |
| `/v1/completions` (raw text, no template) | ✅ |
| Client disconnects mid-stream → worker stops; next request served in **0.84 s** (not ~20 s) | ✅ |
| Two simultaneous requests → queued, both answered | ✅ |

The stop-string test is worth a second look: the model counts "1, 2, 3, 4, 5", and the output is cut exactly before
the `5`, with nothing of the stop string sent to the client. That is the hold-back logic of Chapter 3 doing its job
over HTTP.

## 4.7 The end of Part I

With the server, Ember was a complete engine (Steps 8 and 9 closed the stage):

- **Three ways to use it:** `python -m engine chat` for an interactive chat, `python -m engine run` for one prompt,
  and `python -m engine serve` for the API.
- **Verified:** logits match Hugging Face to $3 \times 10^{-5}$ on two models; chat templates match token for token;
  streaming reproduces multi-token characters exactly.
- **Housekeeping:** a README with a quick start and an architecture map, `pyproject.toml` for dependencies, and a
  `.gitignore` that keeps the multi-gigabyte `models/` folder out of version control. The repository is about 50 KB
  of code and documentation.
- **Under version control:** the code was committed and pushed to a **private** GitHub repository. From then on,
  each step has been its own commit, so `git log -p` replays how the engine grew, step by step, alongside this book.

And it was slow: 19.8 tokens per second on a 135-million-parameter model and 6.7 on a 0.5B one. The last line of
the stage in the build log set the direction: **measure before optimising**. Part II builds the measuring tools and
finds out where each millisecond goes.

## Summary

- An OpenAI-compatible API makes an engine usable by almost every existing client by changing only the base URL.
- Four endpoints: models, chat completions, completions, health. Ignore unknown fields; accept the common variants
  (`max_completion_tokens`, list-of-parts content, a string or list `stop`).
- Streaming is SSE: `data: {chunk}` lines, the role in the first chunk, `finish_reason` in the last, optional usage,
  then `data: [DONE]`.
- Model code never runs on the event loop. One worker thread owns the model; handlers queue requests and await chunks
  passed back with `call_soon_threadsafe`.
- Cancel in the outer streaming generator's `finally`; nested async generators aren't closed promptly. With that, an
  abandoned request stops within a token.
- The worker loop was built so continuous batching could slot in later, and it did.

**Next:** Part II, Chapter 5: a benchmark tool, and the experiments that showed where the time actually goes.
