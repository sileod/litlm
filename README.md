# litlm

`litlm` is a small interface to [LiteLLM](https://github.com/BerriAI/litellm). It works well both interactively and for coding agents. One function handles a single prompt or a parallel batch, and keeps costs, provider metadata, failures, and retries close at hand.

```python
from litlm import complete

answer = complete("What is 2 + 2?")

answers = complete(
    ["Summarize Ada Lovelace", "Summarize Alan Turing"],
    model="gpt-4.1-mini",
    max_concurrency=16,
)
```

It is designed for work where the full SDK response is useful, but SDK
ceremony is not. The same property makes it cheap for coding agents. An agent that needs LLM calls
can run a single `litlm` command or `complete()` call instead of writing and
debugging a LiteLLM script with async batching, retries, key lookups, JSON
parsing, and checkpoints. Output stays compact: answers go to stdout, and a
one-line summary replaces pages of tracebacks. See [AGENTS.md](AGENTS.md) for
the agent-facing guide.

## Install

```bash
pip install litlm
```

Set the keys for the providers you use:

```python
import os

os.environ["OPENROUTER_API_KEY"] = "sk-or-..."
os.environ["NVIDIA_NIM_API_KEY"] = "nvapi-..."      # optional
os.environ["ALBERT_API_KEY"] = "..."                # optional
```

## Command line

Installation also provides a thin `litlm` command that delegates to `complete()`:

```bash
litlm "Explain transformers briefly"
printf 'Explain transformers briefly' | litlm
litlm "Hello" --model gpt-4.1-mini
litlm "Hello" --output json
```

Text output contains only the answer on stdout. Progress, debug output, and errors go to stderr, so shell pipelines and agent subprocesses can consume stdout directly. `--output json` returns a stable envelope with `text`, `model`, `cost`, `usage`, `reasoning`, and `failed` fields.

JSONL stdin runs a batch and defaults to JSONL output:

```bash
printf '"Capital of France?"\n"Capital of Japan?"\n' | litlm --input-jsonl
```

Each JSONL line may be a JSON string, a message object, or a conversation represented as an array of message objects. A batch must use one input shape consistently. Any failed batch item makes the process exit nonzero while preserving successful output rows.

`--json` is separate from `--output json`: it asks the model for JSON and parses the response, while `--output` controls the CLI serialization. Common `complete()` controls are exposed as matching flags; additional LiteLLM arguments can be passed with repeatable `--param KEY=VALUE` options.

### For agents and long batches

```bash
# One prompt per line from a file; records are checkpointed as they settle.
litlm --lines -i prompts.txt -o answers.jsonl
# -> 998/1000 ok (0 reused), 2 failed, cost=$0.041210 -> answers.jsonl

# Rerun the same command to retry only failed or missing items.
litlm --lines -i prompts.txt -o answers.jsonl
# -> 1000/1000 ok (998 reused), 0 failed, cost=$0.041290 -> answers.jsonl

# Fill a template from JSONL rows and normalize each answer to one label.
litlm -i reviews.jsonl -t 'Review: {text}' --choices positive,negative --output text

# Keep only the fields you need on stdout.
litlm --lines -i prompts.txt --fields text,cost

litlm --routes -m deepseek-v4-flash   # provider routes a bare name resolves to
litlm --doctor                        # which provider keys are set (never their values)
```

With `--out`, stdout carries only the summary line. Each record includes its
`index` and a key derived from the input and prompt options, so a changed input
line is recomputed instead of silently reused. The exit status is nonzero while
any item is still failed or missing.

### Adaptive concurrency

For long jobs with variable latency or congestion, opt in with
`--adaptive-concurrency --max-concurrency 128` (Python:
`adaptive_concurrency=True, max_concurrency=128`). It starts at up to eight
concurrent requests, grows after low-error completion windows, and halves
concurrency on a 429 or repeated timeout/server errors. Already running requests
finish normally; failures from that previous wave do not trigger repeated backoff.
Progress lines show the current concurrency and ceiling. Python batch results
also expose `batch.tuning` and include the final concurrency in `batch.summary()`.

The positive `max_concurrency` value is a hard ceiling; configured `rpm` and
`per_key_rpm` limits remain unchanged. Prompts, models, output limits and examples
per request remain unchanged. Use `num_retries=0` to expose each provider attempt
to the scheduler; hidden provider retries can mask congestion. Authentication,
exhausted quota and malformed-input errors do not drive concurrency tuning.
This is a per-call heuristic, not a throughput-optimality guarantee or a token
quota controller. It is most useful for long batches; small jobs may finish before
it learns. Separate calls/processes still do not coordinate quotas. Adaptive mode
is off by default, and changing it does not invalidate CLI checkpoints.

### Multiple keys

For large jobs on one provider, name the environment variables holding its keys:

```bash
litlm -i rows.jsonl -t 'Classify: {text}' --choices yes,no \
  -m albert/deepseek-v4-flash-0731 \
  --api-key-envs KEY,KEY_2,KEY_3,KEY_4 \
  --per-key-rpm 40 --max-concurrency 16 -o labels.jsonl
```

The pool balances request starts across keys and paces each key independently.
`--rpm` remains an optional global limit. Quota-exhausted or invalid keys are
disabled for the batch, and another key on the same provider is tried; ordinary
request failures remain retryable through the checkpoint. The pool requires an
exact provider route and every named variable to be set. Duplicate key values
share one slot. Limits apply to each `complete()` call; separate processes do
not coordinate their quotas. A refused call (429) rests its key for as long as the
provider asks (else 10 to 60 seconds) and is retried on another key, up to
`--num-retries` times; timeouts and server errors are retried through the pool too.
`--api-key-envs all` uses every key of the provider that is set (KEY, KEY_2, ...)
and paces Albert at 45 requests per minute per key unless `--per-key-rpm` is given.

In Python, use `complete(..., api_key_envs=[...], per_key_rpm=40)`.
Keys are read from the environment at runtime; checkpoint keys and resume
options contain the environment variable names, not their values. Changing the
model or generation settings invalidates completed CLI records.
CLI batches also report progress and estimated remaining time on stderr every
30 seconds (`--progress-interval`), including background jobs. The ETA uses
observed completions and includes pacing; early estimates can fluctuate.
Pooled records include `key_env` and `latency_s` so throughput and failures can
be compared by key without exposing credentials.

The reusable coding-agent skill is in [skills/litlm/SKILL.md](skills/litlm/SKILL.md).

## Why litlm

- A string in, a string-like result out.
- Lists, NumPy arrays, and Pandas Series run as ordered async batches.
- Compact progress shows cost and a bounded error breakdown.
- Partial batches stay usable and can retry only failed positions.
- `template=` and `choices=` cover the common "fill rows, classify" batch without extra code.
- `summary()`, `routes()`, `doctor()`, and the CLI give compact output that suits agent contexts.
- Results expose usage, reasoning, cost, model, and the raw LiteLLM response.
- Bare model names can resolve through free and paid provider fallbacks.
- `acomplete()` is the native async API; `complete()` is its synchronous wrapper.
- The typed signature and docstring work well with editor completion and inline help.

## Results that remain simple

A scalar result behaves like `str`:

```python
answer = complete("Write a haiku")

print(answer)
print(answer.model_used)
print(answer.cost)
print(answer.usage)
print(answer.reasoning)
print(answer.call_id)
```

Any other response field remains accessible through the same object.

For tool use, the assistant message is first-class. litlm does not run an
agent loop; it passes `tools=` through and exposes what came back:

```python
answer = complete(messages, tools=tools)

answer.tool_calls      # [] when the model answered in text
answer.message         # assistant message, ready to append to `messages`
answer.finish_reason
answer.raw             # the full LiteLLM response
```

Batch results behave like an ordinary `list`, so existing Python and Pandas code continues to work:

```python
answers = complete(["Capital of France?", "Capital of Japan?"])

answers[0]
len(answers)
df["answer"] = answers
isinstance(answers, list)  # True
```

## Resilient batches

One failed request does not discard the rest of a batch. Failed positions are empty-string-compatible objects with the original exception and prompt attached, so output order and length remain stable.

During a batch, the progress line stays bounded while showing cost, failure rate, error types, and the beginning of a representative message:

```text
Completing: 95%|...| cost=$0.126242, ⚠ 375/755 (49.7%), Timeout×375 | Timeout Error: OpenRouter…
```

Retry only the positions that failed, optionally with safer settings:

```python
answers.resume(
    timeout=180,
    num_retries=5,
    max_concurrency=8,
)

answers.failures  # failures still present after the retry
```

`resume()` updates the same list-compatible result in place. Successful answers are neither requested again nor reordered.

### Give a thinking budget that always ends in an answer

With `out_of_tokens`, a reply that is cut at `max_tokens` is not lost. The model gets its own unfinished
reasoning back and is told to answer, without more reasoning:

```python
answers = litlm.complete(prompts, model="openrouter/deepseek/deepseek-v4.1-flash", reasoning_effort="low",
                         max_tokens=1000, out_of_tokens="Time is up. Give your final answer now.")
answers[0].forced     # was it cut?
answers[0].reasoning  # what it had thought until then
answers[0].cost       # of both calls
```

`budget_notes={0.5: "Half of your thinking budget is used."}` also tells the model on the way how much is left:
it is stopped there, gets the note, and goes on. Each note costs one more call. On the command line: `--out-of-tokens TEXT`.
A provider that hides the reasoning can only hand back the visible part of the reply.

### Retry token-limit failures

For chat completions, set `length_retries=2` to restart a truncated request up to
twice. Each retry sends the original messages with twice the previous token
allowance. A cap can shorten the schedule. For example, this call allows 2,048,
4,096 and finally 6,144 tokens per item.

```python
answers = litlm.complete(prompts, max_tokens=2048, length_retries=2, max_tokens_cap=6144)
```

The CLI equivalents are `--max-tokens 2048 --length-retries 2 --max-tokens-cap 6144`.
This option defaults to zero. When enabled, a final `finish_reason="length"`
becomes a failure even if some text was returned. Other finish reasons do not
trigger this retry. Provider error retries (`num_retries`) are separate.

Retries consume quota. Each returned completion is charged at its reported cost.
The final result and checkpoint record carry the sum in `cost` and the allowances
of returned completions in `token_limits`. Usage and text describe the last
response. Only one result is emitted per item. Reruns reuse successful checkpoint
entries. Use a fresh checkpoint for a new evaluation protocol.

For the latest full provider exception:

```python
import litlm

print(litlm.get_failure())
```

Or inspect every failed item and its metadata:

```python
failures = litlm.get_failures()
print(failures[-1].error)
print(failures[-1].prompt)
```

## Model routing

Use a bare model name when you want `litlm` to find a suitable route:

```python
complete("Hello", model="gpt-4.1-mini")
complete("Hello", model="deepseek-v4-flash")
complete("Hello", model="haiku")
```

Depending on availability and configured keys, bare names are tried through Albert, NVIDIA NIM, OpenRouter free models, then paid OpenRouter models.

Use an exact slug when routing should be explicit:

```python
complete("Hello", model="openrouter/anthropic/claude-sonnet-4")
complete("Hello", model="nvidia_nim/deepseek-ai/deepseek-r1")
```

To bypass litlm routing and call a LiteLLM provider directly, prefix the exact
LiteLLM route with `direct/`:

```python
complete("Hello", model="direct/gemini/gemini-3.7-flash")
complete("Hello", model="direct/openai/gpt-5.6-luna")
```

The returned `Text.model_used` records the route that answered.

Bare model names use a free/BYOK-first fallback hierarchy: Albert, NVIDIA NIM,
direct Gemini when `GEMINI_API_KEY` is available, OpenRouter free, then paid
OpenRouter. Provider/model names remain exact and do not fall back. For a fully
explicit hierarchy, pass exact routes in order:

```python
complete(
    "Hello",
    model="gemini-3.7-flash",
    fallbacks=[
        "direct/gemini/gemini-3.7-flash",
        "openrouter/google/gemini-3.7-flash",
    ],
)
```

Fallback is per item. If a route reports exhausted quota or credits, litlm
disables it for the rest of that batch so later items proceed directly to the
next route. Already in-flight requests may still settle. Set `attempt_timeout`
for a hard wall-clock bound around providers that fail to honor their own
request timeout.

## Coding harnesses as models

`vibe/<model>` asks [Mistral Vibe](https://github.com/mistralai/mistral-vibe) in headless mode, on its subscription,
instead of an API. The `vibe` command must be installed and signed in.

```python
complete(questions, model="vibe/glm-5-3", reasoning_effort="high", timeout=300)
```

Each call is a separate process in an empty folder with every tool off. Batches, caching, retries, timeouts and
fallbacks work as for other models. `reasoning_effort` sets Vibe's thinking level. `max_tokens` and `temperature`
are ignored. The model cannot run code: Vibe 3.2 still offers it a code tool, so litlm gives it a single turn, and a call
that uses a tool fails instead of answering. Vibe adds about 6,000 input tokens of its own per call and a few seconds of CPU, so at most 12 calls run
at once (`LITLM_HARNESS_CONCURRENCY` changes this).

Only Vibe is built in. Another harness needs a function that returns its headless command line for one question; the
prompt and system prompt are in files, and the reply is what the command prints:

```python
import litlm_harness

def mytool(folder, model, effort):
    return ["mytool", "--model", model, "--system", f"{folder}/system.txt", "--ask", f"{folder}/prompt.txt"]

litlm_harness.HARNESSES["mytool"] = mytool
litlm_harness.register()
complete("Hello", model="mytool/some-model")
```

Turn the harness's tools off in that command: litlm gives it an empty folder, not a sandbox.

## Best-effort free models

`model="besteffort"` picks the best free model that currently works:

```python
complete("Prove it briefly", model="besteffort")          # ranked by AA intelligence index
complete(rows, template="...", model="besteffort/coding")  # ranked by AA coding index
```

```bash
litlm -m besteffort "prompt"
litlm --routes -m besteffort     # current ladder, best first
litlm --probe besteffort         # one tiny request per rung; also: albert, nim, inferx, exact routes
litlm --health                   # success rate, median latency, cooldowns
```

The ladder lists the Albert, NVIDIA NIM and InferX catalogues for the keys you
have set. It ranks them by their [Artificial Analysis](https://artificialanalysis.ai/)
index and keeps only models that score above the floor,
`albert/deepseek-v4-flash-0731`. The floor is always the last rung and is never
skipped. The AA list comes from the free API (`ARTIFICIAL_ANALYSIS_API_KEY`, read
from the environment or from `~/.config/litlm/env`) and is cached for a day.
Without a key, a bundled snapshot ladder is used.

Every provider attempt, in any mode, is appended to
`~/.cache/litlm/health.jsonl` (`LITLM_HEALTH_LOG` sets the path, `0` disables
it). Besteffort skips a route while its latest attempt is cooling down: a
"not found" error (NIM lists many models it does not serve) or an auth failure
for 24 h, an exhausted quota for 3 h (per key: the route stays usable while
another key works), a timeout for 15 min, and other errors for 5 min. Within a
batch, a route that returns "not found" or an auth failure is dropped for the
remaining items. Calls rotate over every set key of a provider (`KEY`, `KEY_2`,
… `KEY_9`), and an exhausted key fails over to the next one.
`LITLM_BESTEFFORT=route,route` replaces the ranked ladder, and
`LITLM_BESTEFFORT_FLOOR` replaces the floor.

## Useful controls

Common options are explicit and typed; additional LiteLLM parameters pass through unchanged:

```python
answer = complete(
    "Explain the result briefly",
    system="You are a careful mathematician.",
    model="openrouter/deepseek/deepseek-v4-flash",
    reasoning_effort="none",
    temperature=0.2,
    max_tokens=512,
    timeout=60,
)
```

Fill a template from rows (dicts, a DataFrame, or plain values via `{input}`),
and constrain answers to a label set:

```python
labels = complete(
    df,                                   # or a list of dicts
    template="Review: {text}\nSentiment?",
    choices=["positive", "negative", "neutral"],
    max_tokens=8,
)
labels.summary()   # '1000/1000 ok | cost=$0.012 | routes: openrouter/...×1000'
```

Every successful item is exactly one of the labels, and `.raw_text` keeps the
model's original reply. A reply that names no label, or several, becomes a
`Failure`, so `labels.resume()` retries only those items. With a template, a
list of dicts is a batch of rows, not a conversation. Literal braces in a
template must be doubled (`{{` and `}}`).

Request and parse JSON directly:

```python
data = complete(
    "Return a JSON object with a string field named topic",
    json=True,
)
```

In a batch, a reply that cannot be parsed becomes a resumable `Failure`
instead of aborting the whole batch. A scalar call still raises `ValueError`.

Throttle large batches by concurrency or request starts per minute.
Batches run at most 64 requests at a time by default. Pass
`max_concurrency=None` (or `0`) for unbounded concurrency:

```python
answers = complete(inputs, max_concurrency=12, rpm=120)
```

## Async

In async code (agent runtimes, web servers), await `acomplete()`. It takes the
same arguments and returns the same results:

```python
from litlm import acomplete

answer = await acomplete("Hello")
batch = await acomplete(prompts, choices=["yes", "no"])
await batch.aresume()
```

The synchronous `complete()` runs on a private event loop. It applies
`nest_asyncio` only when it is called from inside an already running loop, as
in Jupyter; importing litlm patches nothing. LiteLLM's debug logging and a few
pydantic serialization warnings are silenced by default. Set `LITLM_QUIET=0`
before import to leave them untouched.

Persist or stream results as soon as each item settles without coupling
`litlm` to an application's storage format:

```python
def save_result(index, result):
    if not result.failed:
        checkpoint(index, str(result), result.usage)

answers = complete(inputs, max_concurrency=12, on_result=save_result)
```

The callback receives the original input index and a `Text` or `Failure`.
`BatchResult.resume()` preserves original indexes when it retries failed items.

## Caching

Local response caching avoids paying twice for identical calls and survives process restarts:

```python
answer = complete("Expensive stable query", caching=True)
```

The reasoning effort and anything in `extra_body` are part of the key.

Provider-side prompt caching is separate:

```python
complete("Question over stable context", prompt_cache=True)
complete("Question over stable context", prompt_cache="1h")
complete(
    "Question over stable context",
    cache_control={"type": "ephemeral", "ttl": "1h"},
)
```

## History and cost

```python
from litlm import cost_breakdown, get_history

last_result = get_history()
first_result = get_history(0)

cost_breakdown("session")
cost_breakdown("day")
cost_breakdown("week", by="day")
```

Cost history is lightweight and in memory for the current Python process.

## Provider benchmarks

`benchmark` compares exact provider/model routes with the same workload. A
concurrency of 1 is sequential; larger values are bounded parallel batches.
It prints a Markdown table and returns every aggregate and per-request metric.

```python
from litlm import benchmark

results = benchmark(
    [
        "nvidia_nim/moonshotai/kimi-k3",
        "nvidia_nim/deepseek-ai/deepseek-v4-pro-0813",
        "albert/deepseek-v4-flash",
    ],
    requests=8,
    concurrency=(1, 4, 8),
    max_tokens=32,
    timeout=120,
)

# Useful in reports, scripts, and agent handoffs.
results.to_markdown()
results.save_markdown("benchmarks/BENCHMARK_RESULTS.md", notes="Short response workload.")
results[0]["latencies_s"]
```

The table reports success count, whole-workload time, mean/p50/p95 end-to-end
latency, successful requests per second, and output tokens per second. Exact
routes are important: a bare model name may use litlm's normal provider fallback
chain. API keys are read from the existing provider environment variables and
are never included in the result rows or report.

### Typed Decisions API and ensembles

For Jev, Perplexity Decider and other OpenRouter decision models, pass named typed questions. One request carries a state and all its questions; native probabilities and the returned model version remain in `result.data`.

```python
from litlm import complete, ensemble

questions = {"eligible": {"type": "choice", "instructions": "Does the evidence establish usable training data?",
                           "criteria": {"yes": None, "no": None, "unknown": None}}}
result = complete("Source evidence ...", model="openrouter/perplexity/pplx-decider-v1.1-27b",
                  decisions=questions)
print(result.data["answers"])
# Different question sets per state: complete([{state, questions}, ...], decisions=True, ...).
combined = ensemble("Source evidence ...",
                    ["openrouter/perplexity/pplx-decider-v1.1-27b", "openrouter/~typesafe/jev-latest"],
                    decisions=questions, caching=True)
print(combined.data["answers"], combined.data["agreement"])
```

Question types are `noul` (yes/no), `choice`, `score`, and, on models that serve them such as `openrouter/perplexity/pplx-decider-v1.3:free`, the locate types `extract_text` (one passage) and `multi_extract_text` (several), which return passages of the state with `[start, end)` character spans. A span that does not delimit its passage is a failure. Ensembles take judgments only. Provider preferences go through `extra_body`, for instance `extra_body={"provider": {"zdr": True}}` to use only endpoints that keep no data.

The CLI supports `--decisions questions.json` for shared questions, or bare `--decisions` for JSONL `{ "state": ..., "questions": ... }` bundles. Use `-o results.jsonl` for checkpointed resume; question contents are part of checkpoint identity. State objects and image payloads pass through unchanged. Chat-only options are rejected. Native requests support key pools, pacing, timeouts, bounded retries and disk caching; cache hits have zero new billed cost.

`ensemble()` / `aensemble()` average matching distributions with optional positive `weights`, retaining all member answers, usage and model versions. They return a result for a scalar or a list of results for a batch. Model batches run sequentially through the existing scheduler. A failed member makes that row's ensemble incomplete rather than averaging the remaining models; member results remain inspectable. Averages are convenience scores, not a guarantee of calibration or independent evidence. Rerun with caching to reuse successful calls.

Malformed native Decisions answers remain failures; checkpoint records retain the response body in `raw_response` for diagnosis, separate from accepted `data` and the success cache. Probability-sum errors identify the question and observed total.

For native probability vectors quantized to hundredths, sum validation allows the rounding bound (half a hundredth per alternative, capped at 0.02). Higher-precision vectors retain the 0.001 tolerance. Returned probabilities are never normalized or rewritten.
