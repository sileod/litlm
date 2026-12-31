"""litlm: a small, agent-friendly interface to LiteLLM.

``complete()`` is synchronous and works in scripts and notebooks; ``acomplete()``
is the native async API for async runtimes. Set ``LITLM_QUIET=0`` to keep
LiteLLM's own logging and warnings untouched.
"""
import asyncio, hashlib
import json as jsonlib
import threading
import litellm
from litellm import acompletion, Cache
from tqdm.auto import tqdm as tq
import warnings
import inspect
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Union
import appdirs
import os, logging, re, sys
import time
from litlm_providers import _fallback_models, _litellm_model
import itertools
import litlm_harness
import litlm_health
from litlm_decisions import adecision_completion, validate_questions, ensemble, aensemble

# Quiet LiteLLM's own noise (opt out with LITLM_QUIET=0). The warning filters are
# scoped to pydantic/LiteLLM serialization messages; nothing else is changed.
if os.environ.get("LITLM_QUIET", "1") != "0":
    warnings.filterwarnings("ignore", category=UserWarning, module="pydantic.*")
    warnings.filterwarnings("ignore", message=".*Expected.*serialized value may not be as expected.*")
    logging.getLogger("LiteLLM").setLevel(logging.ERROR)
    litellm.suppress_debug_info = True


litlm_harness.register()
_LOCAL = threading.local()


def _run_sync(coro):
    """Run `coro` to completion from synchronous code.

    Without a running loop (scripts, CLI) this uses a persistent per-thread loop,
    so LiteLLM's cached async clients stay valid across calls. Inside a running
    loop (Jupyter), nest_asyncio is applied lazily; async callers should use
    ``acomplete`` instead and never reach this path.
    """
    try:
        running = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if running is None:
        loop = getattr(_LOCAL, "loop", None)
        if loop is None or loop.is_closed():
            loop = _LOCAL.loop = asyncio.new_event_loop()
        return loop.run_until_complete(coro)
    import nest_asyncio
    nest_asyncio.apply(running)
    return running.run_until_complete(coro)


def extract_answer(s, tag="answer"):
    first_tag, last_tag = f"<{tag}>", f"</{tag}>"
    if first_tag not in s or last_tag not in s:
        return s
    return s.split(first_tag)[1].split(last_tag)[0].strip()


def _first_json_span(s):
    """Span of the first balanced {...} or [...] in s, respecting strings/escapes (so braces inside
    string values don't fool the scan). Returns (start, end) or None."""
    start = next((i for i, c in enumerate(s) if c in "{["), None)
    if start is None:
        return None
    open_c = s[start]; close_c = "}" if open_c == "{" else "]"
    depth = 0; in_str = False; esc = False
    for i in range(start, len(s)):
        c = s[i]
        if in_str:
            esc = (c == "\\" and not esc)
            if c == '"' and not esc: in_str = False
        elif c == '"': in_str = True
        elif c == open_c: depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0: return (start, i + 1)
    return None


def extract_json(s, default=None):
    """Best-effort parse of JSON emitted by an LLM. Tolerates ```json fences and prose around the object
    by falling back to the first balanced {...}/[...] span. Returns `default` if nothing parses (when
    `default` is left None and parsing fails, raises ValueError)."""
    s = str(s).strip()
    if s.startswith("```"):                                   # strip a leading ```json / ``` fence
        s = s.split("```", 2)[1] if s.count("```") >= 2 else s.strip("`")
        if s.lstrip().lower().startswith("json"): s = s.lstrip()[4:]
    for candidate in (s, (lambda sp: s[sp[0]:sp[1]] if sp else None)(_first_json_span(s))):
        if candidate is None: continue
        try:
            return jsonlib.loads(candidate)
        except Exception:
            continue
    if default is not None:
        return default
    raise ValueError(f"could not extract JSON from model reply: {s[:200]!r}")


# --- Configuration & Cache ---
CACHE_DIR = Path(appdirs.user_cache_dir("litlm"))
_CACHE_READY = False

_HISTORY = []
_COSTS = []
_FAILURES = []
_MODEL_USED = {}

# --- Helpers ---
def _ensure_cache():
    global _CACHE_READY
    if _CACHE_READY or not hasattr(litellm, "Cache"): return
    if not CACHE_DIR.exists(): CACHE_DIR.mkdir(parents=True, exist_ok=True)
    litellm.cache = Cache(type="disk", disk_cache_dir=str(CACHE_DIR))
    _CACHE_READY = True

def _cache_scope(call_kwargs, model=""):
    """LiteLLM leaves extra_body, and so the reasoning effort, out of its cache key: a namespace keeps the replies apart.
    For a harness it also holds how the harness is called, so no reply survives a change of its options or instructions."""
    extra, control = call_kwargs.get("extra_body"), call_kwargs.get("cache") or {}
    if litlm_harness.is_harness(model):
        extra = {**(extra or {}), "harness": litlm_harness.call_signature(model)}
    if not extra:
        return call_kwargs
    digest = hashlib.sha256(jsonlib.dumps(extra, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return {**call_kwargs, "cache": {**control, "namespace": ":".join(filter(None, (control.get("namespace"), digest)))}}

def validate_args(kwargs):
    """Warns on likely typos in arguments."""
    sig = inspect.signature(acompletion)
    valid = set(sig.parameters.keys()) | {
        "caching", "num_retries", "max_tokens", "response_format", "extra_headers", 
        "base_url", "api_key", "api_base", "deployment_id", "timeout",
        "cache_control", "extra_body", "reasoning", "reasoning_effort",
        "tools", "tool_choice", "parallel_tool_calls",
    }
    for k in kwargs:
        if k not in valid:
            warnings.warn(f"Argument '{k}' is not a standard parameter. Typo?", UserWarning)

# Model-name resolution + provider fallback ordering live in litlm_providers.py
# (albert -> nvidia_nim -> openrouter:free -> openrouter paid). Imported at top.

def _normalize_reasoning(call_kwargs):
    """Reasoning options go in extra_body: a plain effort as reasoning_effort, anything more (such as max_tokens) as the whole object."""
    reasoning = call_kwargs.pop("reasoning", None)
    effort = call_kwargs.pop("reasoning_effort", None)
    if isinstance(reasoning, dict) and set(reasoning) - {"effort"}:
        extra = {"reasoning": {**({"effort": effort} if effort else {}), **reasoning}}
    else:
        effort = effort or (reasoning.get("effort") if isinstance(reasoning, dict) else reasoning if isinstance(reasoning, str) else None)
        extra = {"reasoning_effort": effort} if effort else {}
    if extra:
        call_kwargs["extra_body"] = {**extra, **(call_kwargs.get("extra_body") or {})}
    return call_kwargs

def _stop_reasoning(call_kwargs):
    for options in (call_kwargs, extra := dict(call_kwargs.get("extra_body") or {})):  # some routes take them as parameters
        for name in ("reasoning", "reasoning_effort"):
            options.pop(name, None)
    call_kwargs["extra_body"] = {**extra, "reasoning_effort": "none"}

def _drop_reasoning_effort(call_kwargs):
    changed = False
    if "reasoning_effort" in call_kwargs:
        call_kwargs.pop("reasoning_effort", None)
        changed = True
    extra_body = call_kwargs.get("extra_body")
    if isinstance(extra_body, dict) and "reasoning_effort" in extra_body:
        extra_body = dict(extra_body)
        extra_body.pop("reasoning_effort", None)
        if extra_body:
            call_kwargs["extra_body"] = extra_body
        else:
            call_kwargs.pop("extra_body", None)
        changed = True
    return changed

def _mentions_unsupported_reasoning_effort(exc):
    msg = str(exc).lower()
    if "reasoning_effort" not in msg:
        return False
    return any(
        token in msg
        for token in ("unsupported", "not supported", "unrecognized", "unknown", "invalid", "extra inputs")
    ) or ("literal_error" in msg and "input should be" in msg)

def _drop_response_format(call_kwargs):
    """Drop response_format (json mode) so a provider that rejects it can still answer; extract_json then
    recovers the JSON from the free-form reply."""
    if "response_format" in call_kwargs:
        call_kwargs.pop("response_format", None)
        return True
    return False


def _mentions_unsupported_response_format(exc):
    msg = str(exc).lower()
    if "response_format" not in msg and "json_object" not in msg:
        return False
    return any(t in msg for t in ("unsupported", "not supported", "unrecognized", "unknown", "invalid", "extra inputs", "does not support"))


def _quota_exhausted(exc):
    """Whether a provider failure makes retrying the same route wasteful for this batch."""
    msg = str(exc).lower().replace("_", " ")
    return any(
        token in msg
        for token in (
            "quota exceeded",
            "resource exhausted",
            "key limit exceeded",
            "insufficient quota",
            "out of credits",
            "credit balance",
            "spending limit",
            "payment required",
        )
    )


def _failure_kind(exc):
    """Coarse failure class used by the route health log and besteffort cooldowns."""
    msg = str(exc).lower()
    if _quota_exhausted(exc):
        return "quota"
    def is_a(*names):  # tolerate LiteLLM versions lacking some exception classes
        return isinstance(exc, tuple(c for c in (getattr(litellm, n, None) for n in names) if isinstance(c, type)))
    if isinstance(exc, TimeoutError) or is_a("Timeout"):
        return "timeout"
    if is_a("NotFoundError") or ("404" in msg and "not found" in msg):
        return "not_found"
    if is_a("AuthenticationError", "PermissionDeniedError"):
        return "auth"
    if is_a("RateLimitError") or "429" in msg:
        return "rate_limit"
    return "error"


_KEY_TURN = itertools.count()
PER_KEY_RPM = {"albert": 45}  # paces used with api_key_envs="all" when per_key_rpm is not given (Albert refuses above 50)
# Older LiteLLM releases have no UnsupportedParamsError; an unmatched stand-in keeps except clauses valid.
_UnsupportedParamsError = getattr(litellm, "UnsupportedParamsError", None) or type("_NoUnsupportedParamsError", (Exception,), {})


def _nvidia_key():
    return os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("NVIDIA_API_KEY")


def _with_provider_env(model, kwargs):
    call_kwargs = dict(kwargs)
    call_kwargs.pop("debug", None)
    if model.startswith("direct/nvidia_nim/"):
        call_kwargs.setdefault("api_key", _nvidia_key())
    elif model.startswith("nvidia_nim/"):
        call_kwargs.setdefault("api_key", _nvidia_key())
        if "api_base" not in call_kwargs and "base_url" not in call_kwargs:
            call_kwargs["api_base"] = os.environ.get("NVIDIA_NIM_API_BASE")
        call_kwargs = _normalize_reasoning(call_kwargs)
    elif model.startswith("openrouter/"):
        call_kwargs.setdefault("api_key", os.environ.get("OPENROUTER_API_KEY"))
        if "api_base" not in call_kwargs and "base_url" not in call_kwargs:
            call_kwargs["api_base"] = os.environ.get("OPENROUTER_API_BASE")
        call_kwargs = _normalize_reasoning(call_kwargs)
    elif model.startswith("albert/"):
        call_kwargs.setdefault("api_key", os.environ.get("ALBERT_API_KEY"))
        if "api_base" not in call_kwargs and "base_url" not in call_kwargs:
            call_kwargs["api_base"] = os.environ.get(
                "ALBERT_API_BASE", "https://albert.api.etalab.gouv.fr/v1")
    elif model.startswith("inferx/"):
        call_kwargs.setdefault("api_key", os.environ.get("INFERX_API_KEY"))
        if "api_base" not in call_kwargs and "base_url" not in call_kwargs:
            call_kwargs["api_base"] = os.environ.get("INFERX_API_BASE", "https://model.inferx.net/endpoints/v1")
    elif litlm_harness.is_harness(model):
        if isinstance(call_kwargs.get("reasoning"), dict) and set(call_kwargs["reasoning"]) - {"effort"}:
            raise ValueError(f"{model} runs in a harness, which only takes a reasoning effort")
        call_kwargs = _normalize_reasoning(call_kwargs)  # LiteLLM refuses reasoning_effort for a custom provider
    elif model.startswith("vercel/"):
        # Vercel AI Gateway (paid, OpenAI-compatible): vercel/<creator>/<model>, never in besteffort.
        call_kwargs.setdefault("api_key", os.environ.get("AI_GATEWAY_API_KEY"))
        if "api_base" not in call_kwargs and "base_url" not in call_kwargs:
            call_kwargs["api_base"] = os.environ.get("AI_GATEWAY_API_BASE", "https://ai-gateway.vercel.sh/v1")
    return {k: v for k, v in call_kwargs.items() if v is not None}


def _fill(template, value):
    if isinstance(value, dict):
        return template.format(**value)
    return template.format(value, input=value)


def _apply_template(inputs, template):
    """Render rows (DataFrame, dicts, or scalars) into prompt strings."""
    if hasattr(inputs, "to_dict") and hasattr(inputs, "columns"):
        inputs = inputs.to_dict("records")
    elif hasattr(inputs, "tolist"):
        inputs = inputs.tolist()
    if isinstance(inputs, (str, dict)):
        return _fill(template, inputs)
    return [_fill(template, value) for value in inputs]


def _choices_instruction(choices):
    return "Answer with exactly one of: " + ", ".join(str(c) for c in choices) + "."


def _with_instruction(msgs, instruction):
    """Append an instruction to the last user message once (idempotent across resume)."""
    msgs = [dict(m) for m in msgs]
    for m in reversed(msgs):
        if m.get("role") == "user" and isinstance(m.get("content"), str):
            if instruction not in m["content"]:
                m["content"] = f"{m['content']}\n\n{instruction}"
            break
    return msgs


def match_choice(text, choices):
    """Map a model reply to one of `choices`: exact (case-insensitive) match, else the only
    choice mentioned as a whole word. Raises ValueError when absent or ambiguous."""
    cleaned = str(text).strip().strip("`*\"'.").strip().lower()
    for choice in choices:
        if cleaned == str(choice).lower():
            return choice
    found = [
        choice for choice in choices
        if re.search(r"(?<!\w)" + re.escape(str(choice)) + r"(?!\w)", str(text), re.I)
    ]
    if len(found) == 1:
        return found[0]
    reason = "ambiguous" if found else "no choice"
    raise ValueError(f"{reason} in reply (choices={list(choices)}): {_crop(' '.join(str(text).split()), 120)!r}")


def routes(model: str = "openrouter/openai/gpt-4.1-nano", fallbacks: Optional[Sequence[str]] = None) -> List[str]:
    """Ordered provider routes `complete()` would try for `model` (no completion is requested)."""
    if fallbacks is None:
        return _fallback_models(model)
    if isinstance(fallbacks, str) or not fallbacks:
        raise ValueError("fallbacks must be a non-empty sequence of exact routes")
    out = []
    for route in fallbacks:
        out.extend(_fallback_models(route))
    return list(dict.fromkeys(out))


_PROVIDER_KEYS = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "nvidia_nim": ("NVIDIA_NIM_API_KEY", "NVIDIA_API_KEY"),
    "albert": ("ALBERT_API_KEY",),
    "inferx": ("INFERX_API_KEY",),
    "vercel": ("AI_GATEWAY_API_KEY",),
    "gemini": ("GEMINI_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def doctor() -> Dict[str, bool]:
    """Which provider API keys are set (values are never read out)."""
    return {name: any(os.environ.get(k) for k in keys) for name, keys in _PROVIDER_KEYS.items()}


def health(since_s: float = 24 * 3600) -> List[Dict[str, Any]]:
    """Per-route success rate, median latency and cooldown from the local health log."""
    return litlm_health.stats(since_s)


_AGENT_TOOL = {"type": "function", "function": {
    "name": "read_file", "description": "Read a text file from the workspace.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}


async def _agent_check(route, timeout, max_tokens):
    """Two-step tool-use check: call read_file on notes.txt, then answer from the tool result."""
    opts = dict(model=route, tools=[_AGENT_TOOL], max_tokens=max_tokens, num_retries=0, timeout=timeout,
                attempt_timeout=timeout + 5, show_progress=False)
    ask = {"role": "user", "content": "Use the read_file tool to read notes.txt, then tell me the password it contains."}
    first = await acomplete([ask], **opts)
    call = next((c for c in first.tool_calls if _get(_get(c, "function"), "name") == "read_file"), None)
    arguments = str(_get(_get(call, "function"), "arguments") or "")
    if call is None or "notes.txt" not in arguments:
        return {"tool_call": False, "round_trip": False, "text": _crop(str(first), 60)}
    call_id = _get(call, "id") or "call_0"
    conversation = [
        ask,
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": call_id, "content": "The deploy password is PAPAYA-42."},
    ]
    second = await acomplete(conversation, **opts)
    return {"tool_call": True, "round_trip": "papaya-42" in str(second).lower(), "text": _crop(str(second), 60)}


def probe(targets: Union[str, Sequence[str]] = "besteffort", timeout: float = 45, max_tokens: int = 256,
          max_concurrency: int = 8, agent: bool = False) -> List[Dict[str, Any]]:
    """Send one tiny request to each route and log the outcome (fills the health log).

    ``targets`` is ``"besteffort"`` (its full ranked ladder, ignoring cooldowns), a provider
    catalogue (``"albert"``, ``"nvidia_nim"``, ``"inferx"``), exact routes, or a mix.
    ``agent=True`` instead runs a two-step tool-calling check per route (``ok`` means both
    steps passed) and caches it for ``litlm_health.agent_check``.
    """
    from litlm_providers import _besteffort_models, _free_catalogue
    if isinstance(targets, str):
        targets = [t for t in targets.split(",") if t]
    route_list = []
    for target in targets:
        if target == "besteffort" or target.startswith("besteffort/"):
            route_list += _besteffort_models(target, healthy=False)
        elif target.rstrip("/") in ("albert", "nvidia_nim", "nim", "inferx"):
            prefix = "nvidia_nim/" if target.rstrip("/") == "nim" else target.rstrip("/") + "/"
            route_list += [r for r in _free_catalogue() if r.startswith(prefix)]
        else:
            route_list.append(target)
    route_list = list(dict.fromkeys(route_list))
    prompt = "What is 17+25? Answer with the number only."

    async def _probe_all():
        sem = asyncio.Semaphore(max_concurrency)

        async def _one(route):
            async with sem:
                started = time.perf_counter()
                try:
                    if agent:
                        check = await _agent_check(route, timeout, max_tokens)
                        row = {"route": route, "ok": check["tool_call"] and check["round_trip"], **check}
                        if not row["ok"]:
                            row["kind"] = "tool_result_ignored" if check["tool_call"] else "no_tool_call"
                    else:
                        answer = await acomplete(prompt, model=route, max_tokens=max_tokens, num_retries=0,
                                                 timeout=timeout, attempt_timeout=timeout + 5, show_progress=False)
                        row = {"route": route, "ok": bool(str(answer).strip()), "correct": "42" in str(answer)}
                except Exception as error:
                    row = {"route": route, "ok": False, "kind": _failure_kind(error),
                           "error": _crop(re.sub(r"^((litellm\.)?\w+Error: |OpenAIException - )+", "", str(error)), 120)}
                row["latency_s"] = round(time.perf_counter() - started, 2)
                if agent:
                    litlm_health.record_check(route, row)
                return row
        return await asyncio.gather(*(_one(r) for r in route_list))

    # Failed probes are expected; keep LiteLLM's per-failure tracebacks off stderr.
    lite_logger = logging.getLogger("LiteLLM")
    level = lite_logger.level
    lite_logger.setLevel(logging.CRITICAL)
    try:
        return _run_sync(_probe_all())
    finally:
        lite_logger.setLevel(level)


def _cache_control(prompt_cache, cache_control):
    if cache_control is not None: return cache_control
    if isinstance(prompt_cache, dict): return prompt_cache
    if prompt_cache == "1h": return {"type": "ephemeral", "ttl": "1h"}
    return {"type": "ephemeral"} if prompt_cache else None

def _messages(req, system=None):
    msgs = req if isinstance(req, list) else [req]
    if system and not (msgs and msgs[0].get("role") == "system"):
        msgs = [{"role": "system", "content": system}] + msgs
    return msgs

def _get(obj, name, default=None):
    if isinstance(obj, dict): return obj.get(name, default)
    return getattr(obj, name, default)

def _response_cost(response):
    hp = _get(response, "_hidden_params", {}) or {}
    usage = _get(response, "usage", {}) or {}
    return _get(response, "cost", _get(hp, "response_cost", _get(usage, "cost")))

def _record_cost(response, model):
    _MODEL_USED[id(response)] = model
    cost = _response_cost(response)
    row = {
        "time": datetime.now(),
        "model": model,
        "cost": float(cost or 0),
        "usage": _get(response, "usage", None),
    }
    _COSTS.append(row)
    return row

def cost_breakdown(period="day", by="model"):
    now = datetime.now()
    if period == "session":
        rows = list(_COSTS)
    else:
        start = now - (timedelta(days=7) if period == "week" else timedelta(days=1))
        rows = [r for r in _COSTS if r["time"] >= start]
    out = {}
    for r in rows:
        key = r["model"] if by == "model" else r["time"].strftime("%Y-%m-%d")
        out[key] = out.get(key, 0) + r["cost"]
    return out

# --- Core Objects ---
ANSWER_TOKENS = 256  # for the answer after a cut, see out_of_tokens


def _reasoning(message):
    fields = getattr(message, "provider_specific_fields", None) or {}
    return getattr(message, "reasoning_content", None) or fields.get("reasoning_content")


class Text(str):
    def __new__(cls, content, response, call_id, prompt):
        obj = super().__new__(cls, content)
        obj._r, obj.call_id, obj.prompt = response, call_id, prompt
        obj.model_used = _MODEL_USED.get(id(response), _get(response, "model"))
        obj.key_env = _get(response, "_litlm_key_env")
        obj.cost = _response_cost(response)
        choice = response.choices[0]
        msg = choice.message
        obj.raw = response
        obj.message = msg
        obj.tool_calls = list(getattr(msg, "tool_calls", None) or [])
        obj.finish_reason = getattr(choice, "finish_reason", None)
        obj.reasoning = obj.reasoning_content = _reasoning(msg)
        obj.failed = False
        obj.latency_s = getattr(response, "_litlm_latency_s", None)
        return obj
    def __getattr__(self, name): return getattr(self._r, name)
    def __repr__(self): return super().__repr__()

class Failure(str):
    """Empty string-compatible result for one failed item in a batch."""
    def __new__(cls, error, call_id, prompt, model):
        obj = super().__new__(cls, "")
        obj.error, obj.call_id, obj.prompt = error, call_id, prompt
        obj.model_used, obj.cost, obj.failed = model, 0.0, True
        obj.latency_s = getattr(error, "_litlm_latency_s", None)
        return obj

class BatchResult(list):
    """List-compatible batch output that can retry only its currently failed items.

    ``replies`` holds the reply behind each item, with its text, cost and route, also where ``json`` made the item a plain object."""
    def __init__(self, values=(), resume_options=None, replies=None):
        super().__init__(values)
        self.replies = list(self if replies is None else replies)
        self._resume_options = dict(resume_options or {})

    @property
    def failures(self):
        """Failures still present in this batch (resolved failures are excluded)."""
        return [item for item in self if getattr(item, "failed", False)]

    def summary(self, max_types: int = 2) -> str:
        """One-line status: counts, cost, routes, and grouped errors (cheap to print or log)."""
        failures = self.failures
        ok = len(self) - len(failures)
        cost = sum(float(getattr(x, "cost", 0) or 0) for x in self.replies)
        parts = [f"{ok}/{len(self)} ok", f"cost=${cost:.6f}"]
        used = {}
        for x in self.replies:
            if not getattr(x, "failed", False) and getattr(x, "model_used", None):
                used[x.model_used] = used.get(x.model_used, 0) + 1
        if used:
            parts.append("routes: " + ", ".join(f"{m}×{n}" for m, n in used.items()))
        if failures:
            parts.append(f"{len(failures)} failed: " + _compact_error_breakdown(
                [f.error for f in failures], max_types=max_types, max_chars=160))
        tuning = getattr(self, "tuning", None)
        if tuning:
            parts.append(f"concurrency={tuning['concurrency']}/{tuning['ceiling']}")
        return " | ".join(parts)

    def resume(
        self,
        timeout: Optional[float] = None,
        num_retries: Optional[int] = None,
        max_concurrency: Optional[int] = None,
        **overrides: Any,
    ) -> "BatchResult":
        """Retry failed positions in place, optionally overriding completion settings."""
        plan = self._resume_plan(timeout, num_retries, max_concurrency, overrides)
        if plan:
            self._apply_resume(plan, complete(inputs=plan[1], **plan[2]))
        return self

    async def aresume(
        self,
        timeout: Optional[float] = None,
        num_retries: Optional[int] = None,
        max_concurrency: Optional[int] = None,
        **overrides: Any,
    ) -> "BatchResult":
        """Async ``resume()`` for use inside a running event loop."""
        plan = self._resume_plan(timeout, num_retries, max_concurrency, overrides)
        if plan:
            self._apply_resume(plan, await acomplete(inputs=plan[1], **plan[2]))
        return self

    def _apply_resume(self, plan, retried):
        failed_indexes, _, _, options = plan
        for index, result, reply in zip(failed_indexes, retried, retried.replies):
            reply.cost = (reply.cost or 0) + (getattr(self.replies[index], "cost", 0) or 0)  # the failed attempt was paid too
            self[index], self.replies[index] = result, reply
        self._resume_options = options
        if hasattr(retried, "tuning"):
            self.tuning = retried.tuning
        elif hasattr(self, "tuning"):
            del self.tuning

    def _resume_plan(self, timeout, num_retries, max_concurrency, overrides):
        if "inputs" in overrides:
            raise TypeError("resume() determines inputs from failed batch items")

        failed_indexes = [
            index for index, item in enumerate(self)
            if getattr(item, "failed", False)
        ]
        if not failed_indexes:
            return None

        options = dict(self._resume_options)
        if timeout is not None:
            options["timeout"] = timeout
        if num_retries is not None:
            options["num_retries"] = num_retries
        if max_concurrency is not None:
            options["max_concurrency"] = max_concurrency
        options.update(overrides)

        prompts = [self[index].prompt for index in failed_indexes]
        call_options = dict(options)
        on_result = call_options.get("on_result")
        if on_result is not None:
            call_options["on_result"] = (
                lambda retry_index, result: on_result(
                    failed_indexes[retry_index], result
                )
            )
        return failed_indexes, prompts, call_options, options

def get_history(idx: int = -1): return _HISTORY[idx] if _HISTORY else None

def get_failures(call_id: Optional[int] = None) -> List[Failure]:
    """Failed batch items for this session, optionally restricted to one complete() call."""
    return [f for f in _FAILURES if call_id is None or f.call_id == call_id]

def get_failure(call_id: Optional[int] = None) -> Optional[Exception]:
    """Most recent underlying exception, optionally restricted to one complete() call."""
    failures = get_failures(call_id)
    return failures[-1].error if failures else None

def _draws_bars():
    """A terminal or a notebook redraws the progress bar in place; a log file would keep every update."""
    return sys.stderr.isatty() or "notebook" in tq.__module__

def _error_groups(errors):
    """Exception counts and first messages, ordered by count then first occurrence."""
    by_type = {}
    for error in errors:
        name = type(error).__name__
        if name in by_type:
            by_type[name][0] += 1
        else:
            message = " ".join(str(error).split()) or "(no error message)"
            by_type[name] = [1, message, len(by_type)]
    return sorted(by_type.items(), key=lambda item: (-item[1][0], item[1][2]))

def _crop(text, max_chars):
    return text if len(text) <= max_chars else text[:max_chars - 1].rstrip() + "…"

def _compact_error_breakdown(errors, max_types=2, max_chars=80):
    """Bounded, single-line error breakdown suitable for a tqdm postfix."""
    groups = _error_groups(errors)
    shown = groups[:max_types]
    counts = ", ".join(f"{name}×{count}" for name, (count, _, _) in shown)
    if len(groups) > max_types:
        counts += f", +{len(groups) - max_types} types"
    message = shown[0][1][1] if shown else ""
    detail = f"{counts} | {message}" if message else counts
    return _crop(detail, max_chars)

def _representative_failure_lines(failures, max_types=3, max_chars=240):
    """One cropped example per exception type, including how often that type occurred."""
    groups = _error_groups(failure.error for failure in failures)
    lines = []
    for name, (count, message, _) in groups[:max_types]:
        prefix = f"{count}× " if count > 1 else ""
        lines.append("  " + _crop(f"{prefix}{name}: {message}", max_chars))
    remaining = len(groups) - len(lines)
    if remaining:
        lines.append(f"  … and {remaining} other error type{'s' if remaining != 1 else ''}")
    return lines

class _AdaptiveConcurrency:
    """Bounded slow start and congestion backoff; request pacing stays separate."""
    def __init__(self, ceiling, initial=8):
        self.ceiling = ceiling
        self.limit = min(ceiling, initial)
        self.active = self.samples = self.errors = self.generation = 0
        self.increases = self.decreases = 0
        self.condition = asyncio.Condition()

    async def acquire(self):
        async with self.condition:
            await self.condition.wait_for(lambda: self.active < self.limit)
            self.active += 1

    async def release(self):
        async with self.condition:
            self.active -= 1
            self.condition.notify_all()

    def observe(self, error, generation):
        # Old in-flight failures must not repeatedly halve a reduced limit.
        if generation != self.generation:
            return
        status = getattr(error, 'status_code', None)
        limited = isinstance(error, litellm.RateLimitError) or status == 429
        congested = (limited or isinstance(error, (TimeoutError, litellm.Timeout))
                     or isinstance(status, int) and 500 <= status < 600)
        if error is not None and (not congested or _quota_exhausted(error)):
            return
        self.samples += 1
        self.errors += int(error is not None)
        window = max(8, min(32, self.limit))
        if limited or (self.samples >= window and self.errors >= 2
                       and self.errors / self.samples >= .1):
            new = max(1, self.limit // 2)
            if new != self.limit:
                self.limit = new
                self.decreases += 1
            self.generation += 1
            self.samples = self.errors = 0
        elif self.samples >= window:
            if self.errors / self.samples <= .05 and self.limit < self.ceiling:
                self.limit = min(self.ceiling, self.limit * 2)
                self.increases += 1
            self.samples = self.errors = 0

    def snapshot(self):
        return dict(concurrency=self.limit, ceiling=self.ceiling,
                    increases=self.increases, decreases=self.decreases)


def _retry_after(error, attempt):
    """Seconds to rest a key after a refused call: the provider's Retry-After, else 10, 20, 40, then 60."""
    headers = getattr(getattr(error, "response", None), "headers", None) or {}
    try:
        return min(120.0, max(0.0, float(headers.get("retry-after"))))
    except (TypeError, ValueError):
        return min(60.0, 10.0 * 2 ** attempt)


class _KeyPool:
    """Reserve the earliest per-key request slot without blocking other keys."""
    def __init__(self, names, rpm):
        self.keys = list(dict.fromkeys(os.environ[name] for name in names))
        self.names = [next(name for name in names if os.environ[name] == key) for key in self.keys]
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next_start = [0.0] * len(self.keys)
        self.resting_until = [0.0] * len(self.keys)
        self.used = [0] * len(self.keys)
        self.disabled = set()
        self.lock = asyncio.Lock()
        self.counter = 0

    async def acquire(self):
        async with self.lock:
            available = [i for i in range(len(self.keys)) if i not in self.disabled]
            if not available:
                return None, None
            i = min(available, key=lambda i: (self.next_start[i], self.used[i]))
            now = asyncio.get_running_loop().time()
            slot = max(now, self.next_start[i])
            self.next_start[i] = slot + self.interval
            self.counter += 1
            self.used[i] = self.counter
        if slot > now:
            await asyncio.sleep(slot - now)
        # Another in-flight request may have found this key invalid, or over its limit, while we waited.
        if i in self.disabled or asyncio.get_running_loop().time() < self.resting_until[i]:
            return await self.acquire()
        return i, self.keys[i]

    def rest(self, i, seconds):
        """Start nothing on this key for a while; other keys take over."""
        until = asyncio.get_running_loop().time() + seconds
        self.resting_until[i] = max(self.resting_until[i], until)
        self.next_start[i] = max(self.next_start[i], until)


async def acomplete(
    inputs: Any,
    model: str = "openrouter/openai/gpt-4.1-nano",
    system: Optional[str] = None,
    json: bool = False,
    show_progress: bool = True,
    caching: bool = False,
    prompt_cache: Union[bool, str, Dict[str, Any]] = False,
    cache_control: Optional[Dict[str, Any]] = None,
    num_retries: int = 3,
    max_tokens: int = 1024,
    timeout: Optional[float] = 60,
    attempt_timeout: Optional[float] = None,
    deadline: Optional[float] = None,
    debug: bool = False,
    max_concurrency: Optional[int] = 64,
    rpm: Optional[float] = None,
    api_key_envs: Optional[Union[str, Sequence[str]]] = None,
    per_key_rpm: Optional[float] = None,
    progress_interval: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    temperature: Optional[float] = None,
    on_result: Optional[Callable[[int, Union[Text, Failure]], None]] = None,
    fallbacks: Optional[Sequence[str]] = None,
    template: Optional[str] = None,
    choices: Optional[Sequence[str]] = None,
    adaptive_concurrency: bool = False,
    decisions: Optional[Union[Dict[str, Any], bool]] = None,
    length_retries: int = 0,
    max_tokens_cap: Optional[int] = None,
    out_of_tokens: Optional[str] = None,
    budget_notes: Optional[Dict[float, str]] = None,
    **kwargs: Any,
) -> Union[Text, Failure, BatchResult, Dict[str, Any], List[Any]]:
    """Complete one prompt or an ordered batch (async; ``complete`` is the sync wrapper).

    Args:
        inputs: A string, message dict, conversation, or batch of those values.
        model: Provider/model name or a bare model name resolved through configured fallbacks.
        system: Optional system message prepended to each prompt.
        json: Request JSON output and parse it before returning.
        show_progress: Display a compact tqdm progress bar for batches; when
            stderr is a log file, a one-line status every 30 seconds instead.
        caching: Cache complete responses locally so identical calls can be reused.
        prompt_cache: Enable provider prompt caching; ``"1h"`` requests a one-hour TTL.
        cache_control: Explicit provider cache-control object.
        num_retries: Retries performed by LiteLLM for each provider request.
        max_tokens: Initial maximum generated tokens per request.
        length_retries: Opt in to retrying finish_reason="length" up to this many
            times with the original prompt, doubling max_tokens per retry. An
            exhausted truncated answer fails, even when it contains partial text.
        max_tokens_cap: Optional ceiling for length retries. Stop at this limit.
        out_of_tokens: What to tell a model whose reply was cut at max_tokens, such
            as ``"Time is up. Give your final answer now."``. It gets its own
            unfinished reasoning back and answers without more reasoning, in at most
            ANSWER_TOKENS. So ``max_tokens`` becomes a thinking budget that always ends
            in an answer, or in a failure if the answer itself is cut. The result has ``.forced`` True, the reasoning before the
            cut, and the cost of both calls. A provider that hides the reasoning can only return the
            visible part, so there the model answers from less than it thought.
        budget_notes: With out_of_tokens, what to tell the model on the way, by share
            of max_tokens: ``{0.5: "Half of your thinking budget is used."}``. It
            gets its reasoning so far and the note, and goes on with the rest. Each
            note is one more call, which sends the prompt again.
        timeout: Timeout in seconds for each provider attempt.
        attempt_timeout: Optional hard wall-clock bound around an entire
            provider attempt. Unlike `timeout`, this also covers providers
            that fail to honor LiteLLM's request timeout.
        deadline: Seconds the whole batch may take. Items unfinished by then
            become ``Failure`` items (retry them with ``resume()``), so a few slow
            calls do not hold back the others.
        debug: Print provider routing and fallback details.
        max_concurrency: Maximum simultaneous batch requests (default 64);
            ``None`` or ``0`` is unbounded.
        adaptive_concurrency: Opt-in slow start and congestion backoff below
            max_concurrency (a positive ceiling is required). RPM limits stay
            fixed. Does not change prompts, batch sizes, retries or models.
        rpm: Maximum request starts per minute; ``None`` disables throttling.
        api_key_envs: Environment variable names of interchangeable keys for
            one exact provider route, or ``"all"`` for every key of the provider
            that is set (KEY, KEY_2, ...). Values are never stored in checkpoints.
            With a pool, litlm does the ``num_retries`` retries itself: a refused
            call (429) rests its key and goes to another one.
        per_key_rpm: Request starts per minute for each key in the pool
            (with ``"all"``, Albert defaults to 45).
        progress_interval: Seconds between compact stderr progress/ETA lines,
            useful for non-terminal batch jobs; None disables these lines.
        reasoning_effort: Reasoning level such as ``"none"``, ``"low"``, or ``"high"``.
        temperature: Sampling temperature forwarded to the provider.
        on_result: Optional callback invoked as each batch item settles. It
            receives the item's original input index and its ``Text`` or
            ``Failure`` result. Callback exceptions abort ``complete``.
        fallbacks: Optional exact, ordered route list. When omitted, a bare
            model uses litlm's free/BYOK-first provider hierarchy.
        template: Optional ``str.format`` template. Dict rows and DataFrame
            rows fill named fields; scalars fill ``{}`` or ``{input}``. With a
            template, a list of dicts is a batch of rows, not a conversation.
        choices: Optional label set. The model is told to answer with one
            label and each result is normalized to exactly that label; replies
            with no or several labels become ``Failure`` items (resumable).
        decisions: Named typed questions for the OpenRouter Decisions API. Inputs
            become states rather than chat messages. Pass True for per-input
            {state, questions} bundles. Native probabilities are in
            result.data. Supports the usual batching, pacing, keys and resume.
        **kwargs: Additional LiteLLM/provider parameters.

    Returns:
        A Text-like scalar for one prompt, or a list-compatible BatchResult.
        ``Text`` also exposes ``.message``, ``.tool_calls``, ``.finish_reason``
        and ``.raw`` (the LiteLLM response); pass ``tools=`` as usual. Call
        ``batch.resume(timeout=...)`` to retry only failed batch positions in place,
        and ``batch.summary()`` for a one-line status. In a batch, replies that
        fail ``json``/``choices`` parsing are ``Failure`` items; a scalar raises.
        So are empty batch replies without a tool call: usually the reasoning used
        up ``max_tokens``, and ``batch.resume(max_tokens=...)`` asks again.
    """
    litlm_health.load_env()
    if type(length_retries) is not int or length_retries < 0:
        raise ValueError("length_retries must be a nonnegative integer")
    if length_retries and (type(max_tokens) is not int or max_tokens <= 0 or decisions is not None):
        raise ValueError("length_retries requires chat completions and positive max_tokens")
    if max_tokens_cap is not None and (type(max_tokens_cap) is not int or type(max_tokens) is not int or max_tokens_cap < max_tokens):
        raise ValueError("max_tokens_cap must be an integer >= max_tokens")
    if out_of_tokens and (length_retries or decisions is not None):
        raise ValueError("out_of_tokens cannot be combined with length_retries or decisions")
    if out_of_tokens and (type(max_tokens) is not int or max_tokens <= 0 or any(map(litlm_harness.is_harness, [model, *(fallbacks or [])]))):
        raise ValueError("out_of_tokens needs a positive max_tokens and a model that obeys it, not a harness")
    budget_notes = {float(share): note for share, note in (budget_notes or {}).items()}
    if budget_notes and (not out_of_tokens or not all(0 < share < 1 for share in budget_notes)):
        raise ValueError("budget_notes requires out_of_tokens and shares between 0 and 1")
    # what is said after how many tokens, the last word included
    stages = [*((int(max_tokens * share), note) for share, note in sorted(budget_notes.items())),
              (max_tokens, out_of_tokens)] if out_of_tokens else []
    if deadline is not None and deadline <= 0:
        raise ValueError("deadline must be positive")
    if decisions is not None:
        if decisions is not True:validate_questions(decisions)
        if not model.startswith('openrouter/') or fallbacks or system or choices or json or prompt_cache or cache_control:
            raise ValueError('decisions requires one exact openrouter route and no chat-only options')
    if json and choices is not None:
        raise ValueError("json and choices cannot be combined")
    if adaptive_concurrency and (type(max_concurrency) is not int or max_concurrency <= 0):
        raise ValueError("adaptive_concurrency requires a positive integer max_concurrency ceiling")
    if litlm_harness.is_harness(model) and not adaptive_concurrency:  # each call is a process on this machine
        max_concurrency = min(max_concurrency or litlm_harness.CONCURRENCY, litlm_harness.CONCURRENCY)
    if choices is not None:
        if isinstance(choices, str) or not choices:
            raise ValueError("choices must be a non-empty sequence of labels")
        choices = list(choices)
    if api_key_envs == "all":
        api_key_envs = litlm_health.key_envs(model)
        if not api_key_envs:
            raise ValueError(f"no API key is set for {model}")
        if per_key_rpm is None:
            per_key_rpm = PER_KEY_RPM.get(model.split("/")[0])
    if api_key_envs is not None:
        if isinstance(api_key_envs, str) or not api_key_envs:
            raise ValueError("api_key_envs must be a non-empty sequence of environment names")
        api_key_envs = list(dict.fromkeys(api_key_envs))
        if any(not os.environ.get(name) for name in api_key_envs):
            raise ValueError("every api_key_envs variable must be set")
        if "api_key" in kwargs:
            raise ValueError("api_key and api_key_envs cannot be combined")
    if per_key_rpm is not None and (per_key_rpm <= 0 or api_key_envs is None):
        raise ValueError("per_key_rpm requires api_key_envs and must be positive")
    if progress_interval is not None and progress_interval <= 0:
        raise ValueError("progress_interval must be positive")
    if template is not None:
        inputs = _apply_template(inputs, template)
    debug = bool(debug or kwargs.pop("debug", False))
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        kwargs["temperature"] = temperature
    if kwargs.get("tools") and "tool_choice" not in kwargs:
        # "auto" is the OpenAI default, but some backends (Albert) only call tools when it is explicit.
        kwargs["tool_choice"] = "auto"
    validate_args(kwargs)
    if caching: _ensure_cache()
    if json and "response_format" not in kwargs: kwargs["response_format"] = {"type": "json_object"}

    # Typed states remain separate from chat messages, including JSON objects/images.
    if decisions is not None:
        if isinstance(inputs,list):reqs,is_batch=inputs,True
        else:reqs,is_batch=[inputs],False
        if not reqs:return []
        if decisions is True:
            for bundle in reqs:
                if not isinstance(bundle,dict) or 'state' not in bundle or 'questions' not in bundle:
                    raise ValueError('decisions=True requires state/questions bundles')
                validate_questions(bundle['questions'])
    else:
        # Normalize Inputs
        if hasattr(inputs, "tolist"): inputs = inputs.tolist()
        is_batch = True
        if isinstance(inputs, str): reqs, is_batch = [[{"role": "user", "content": inputs}]], False
        elif isinstance(inputs, dict): reqs, is_batch = [[inputs]], False
        elif isinstance(inputs, list):
            if not inputs: return []
            if isinstance(inputs[0], str):
                reqs = [[{"role": "user", "content": i}] for i in inputs]
            elif isinstance(inputs[0], dict):
                reqs, is_batch = [inputs], False
            else:
                reqs = [_messages(i) for i in inputs]
        else: raise ValueError("Input must be string, list, dict, or pandas object.")
        reqs = [_messages(r, system) for r in reqs]
        if choices is not None:
            reqs = [_with_instruction(r, _choices_instruction(choices)) for r in reqs]

    call_id = len(_HISTORY)

    # Per-position state survives timeouts and never modifies a sibling's allowance.
    limits = {}
    retry_costs = {}
    unfinished = {}  # position -> what was thought and said before each cut, with out_of_tokens

    def _wrap_result(index, response):
        if isinstance(response, (Text, Failure)):
            result = response
        elif isinstance(response, Exception):
            result = Failure(response, call_id, reqs[index], model)
            _FAILURES.append(result)
        else:
            result = Text(
                response.choices[0].message.content or "",
                response,
                call_id,
                reqs[index],
            )
            try:
                if (length_retries or stages) and result.finish_reason == "length":
                    raise ValueError(f"truncated reply (finish_reason=length, max_tokens={limits[index][-1]})")
                if decisions is not None:
                    result.data = response._litlm_decisions
                elif choices is not None:
                    raw = str(result)
                    result = Text(str(match_choice(raw, choices)), response, call_id, reqs[index])
                    result.raw_text = raw
                elif is_batch and not result.strip() and not result.tool_calls:
                    raise ValueError(f"empty reply (finish_reason={result.finish_reason}, max_tokens={limits.get(index, [max_tokens])[-1]}): "
                                     "reasoning may have used the whole budget")
                elif json:
                    result.data = extract_json(str(result))
            except ValueError as error:
                paid = result
                result = Failure(error, call_id, reqs[index], paid.model_used)
                result.cost, result.reasoning, result.finish_reason = paid.cost or 0.0, paid.reasoning, paid.finish_reason
                _FAILURES.append(result)
        if index in retry_costs:
            result.cost = retry_costs[index]
            result.token_limits = limits[index]
        before = unfinished.get(index, [])
        result.forced = bool(before) and len(before) == len(stages)
        if before:
            result.reasoning = result.reasoning_content = "".join([*before, getattr(result, "reasoning", None) or ""])
        if on_result is not None:
            on_result(index, result)
        return result

    if show_progress and not _draws_bars():
        show_progress, progress_interval = False, progress_interval or 30

    # Async Runner
    adaptive = _AdaptiveConcurrency(max_concurrency) if adaptive_concurrency else None
    async def _runner():
        models = routes(model, fallbacks)
        if debug:
            print(f"litlm fallback models: {models}")
        if api_key_envs and (len(models) != 1 or not model.startswith(("albert/", "openrouter/", "nvidia_nim/", "inferx/", "vercel/", "direct/"))):
            raise ValueError("api_key_envs requires one exact provider route")
        pool = _KeyPool(api_key_envs, per_key_rpm) if api_key_envs else None
        besteffort = model == "besteffort" or model.startswith("besteffort/")
        disabled_routes = set()
        exhausted_keys = set()
        cc = _cache_control(prompt_cache, cache_control)
        # rpm throttle: pace request STARTS to stay under `rpm` (parallel underneath, up to max_concurrency).
        _interval = 60.0 / rpm if rpm else 0.0
        _rl_lock = asyncio.Lock(); _next = [0.0]
        async def _throttle():
            if not _interval: return
            async with _rl_lock:
                now = asyncio.get_running_loop().time()
                wait = _next[0] - now
                if wait > 0: await asyncio.sleep(wait)
                _next[0] = max(now, _next[0]) + _interval
        async def _one(index):
            r = reqs[index]
            allowance, retries_left = stages[0][0] if stages else max_tokens, length_retries
            started = time.perf_counter()
            await _throttle()
            last = None
            for m in models:
                if m in disabled_routes:
                    if debug:
                        print(f"litlm skipping batch-disabled route: {m}")
                    continue
                call_kwargs = _with_provider_env(m, kwargs)
                if stages and len(unfinished.get(index, [])) == len(stages):  # another model was cut before
                    _stop_reasoning(call_kwargs)
                if cc and m.startswith("openrouter/"): call_kwargs["cache_control"] = cc
                litellm_model = _litellm_model(m)
                if m.startswith("nvidia_nim/") and kwargs.get("tools"):
                    # Some LiteLLM releases reject tools for nvidia_nim; NIM itself is OpenAI-compatible.
                    litellm_model = "openai/" + m[len("nvidia_nim/"):]
                    call_kwargs.setdefault("api_base", "https://integrate.api.nvidia.com/v1")

                key_index = key_env = None
                if pool:
                    key_index, key = await pool.acquire()
                    if key_index is None:
                        last = RuntimeError("all configured API keys are disabled for this batch")
                        break
                    call_kwargs["api_key"] = key
                    key_env = pool.names[key_index]
                elif besteffort and "api_key" not in kwargs and litlm_health.key_envs(m):
                    # Spread besteffort calls over every key of the provider (KEY, KEY_2, ...).
                    envs = [k for k in litlm_health.key_envs(m) if k not in exhausted_keys] or litlm_health.key_envs(m)
                    key_env = envs[next(_KEY_TURN) % len(envs)]
                    call_kwargs["api_key"] = os.environ[key_env]
                attempt_started = time.perf_counter()
                pool_retries = 0

                # Retry loop for local parameter dropping (0 network requests wasted)
                while True:
                    try:
                        generation = adaptive.generation if adaptive else None
                        if debug:
                            print(f"litlm trying model: {m}")
                        if decisions is not None:
                            request = adecision_completion(model=m,state=r['state'] if decisions is True else r,
                                questions=r['questions'] if decisions is True else decisions,
                                num_retries=num_retries,timeout=timeout,cache_dir=CACHE_DIR if caching else None,**call_kwargs)
                        else:
                            request = acompletion(
                                model=litellm_model, messages=r, caching=caching,
                                # with a key pool, litlm retries itself: LiteLLM would repeat on the same key, unpaced
                                num_retries=0 if pool else num_retries, max_tokens=allowance,
                                timeout=timeout, **(_cache_scope(call_kwargs, m) if caching else call_kwargs),
                            )
                        res = (
                            await asyncio.wait_for(request, timeout=attempt_timeout)
                            if attempt_timeout else await request
                        )
                        try: res._litlm_model_used = m
                        except Exception: pass
                        if pool:
                            try: res._litlm_key_env = pool.names[key_index]
                            except Exception: pass
                        try: res._litlm_latency_s = time.perf_counter() - started
                        except Exception: pass
                        charge = _record_cost(res, m)
                        if length_retries or out_of_tokens:
                            limits.setdefault(index, []).append(allowance)
                            retry_costs[index] = retry_costs.get(index, 0.0) + charge["cost"]
                        litlm_health.record(m, True, latency_s=time.perf_counter() - attempt_started, key_env=key_env)
                        if adaptive: adaptive.observe(None, generation)
                        before = unfinished.setdefault(index, []) if stages else []
                        if len(before) < len(stages) and _get(res.choices[0], "finish_reason") == "length":
                            message, (used, note) = res.choices[0].message, stages[len(before)]
                            before.append((_reasoning(message) or "") + (message.content or ""))
                            r = [*r, {"role": "assistant", "content": before[-1] or "..."}, {"role": "user", "content": note}]
                            if len(before) < len(stages):
                                allowance = stages[len(before)][0] - used
                            else:
                                allowance = ANSWER_TOKENS
                                _stop_reasoning(call_kwargs)
                        elif (retries_left and _get(res.choices[0], "finish_reason") == "length"
                                and (max_tokens_cap is None or allowance < max_tokens_cap)):
                            retries_left -= 1
                            allowance *= 2
                            if max_tokens_cap is not None:
                                allowance = min(allowance, max_tokens_cap)
                        else:
                            if debug:
                                print(f"litlm succeeded with model: {m}")
                            return res
                        await _throttle()
                        if pool:
                            key_index, key = await pool.acquire()
                            if key_index is None:
                                return res
                            call_kwargs["api_key"] = key
                            key_env = pool.names[key_index]
                        attempt_started = time.perf_counter()
                        continue
                    except _UnsupportedParamsError as e:
                        # This is a local pre-flight error in litellm, no network request was made yet.
                        if "reasoning_effort" in str(e) and _drop_reasoning_effort(call_kwargs):
                            # Automatically ignore reasoning_effort if litellm says it's unsupported
                            if debug:
                                print(f"litlm Dropped reasoning_effort locally for {m} due to UnsupportedParamsError")
                            continue
                        if "response_format" in str(e).lower() and _drop_response_format(call_kwargs):
                            if debug:
                                print(f"litlm Dropped response_format locally for {m}; will parse JSON from free text")
                            continue

                        if debug:
                            print(f"litlm failed with model {m}: {type(e).__name__}: {e}")
                        last = e
                        break
                    except TimeoutError as e:
                        if adaptive: adaptive.observe(e, generation)
                        last = TimeoutError(f"litlm timed out after {timeout}s while calling {m}")
                        litlm_health.record(m, False, "timeout", time.perf_counter() - attempt_started, key_env, last)
                        if debug:
                            print(f"litlm failed with model {m}: TimeoutError: {last}")
                        break
                    except Exception as e:
                        if adaptive: adaptive.observe(e, generation)
                        if _mentions_unsupported_reasoning_effort(e) and _drop_reasoning_effort(call_kwargs):
                            # Some providers reject extra_body.reasoning_effort at request time.
                            if debug:
                                print(f"litlm Dropped reasoning_effort for {m} after provider rejection")
                            continue
                        if _mentions_unsupported_response_format(e) and _drop_response_format(call_kwargs):
                            # Some providers reject response_format=json_object at request time.
                            if debug:
                                print(f"litlm Dropped response_format for {m} after provider rejection")
                            continue
                        if debug:
                            print(f"litlm failed with model {m}: {type(e).__name__}: {e}")
                        kind = _failure_kind(e)
                        litlm_health.record(m, False, kind, time.perf_counter() - attempt_started, key_env, e)
                        if pool and (_quota_exhausted(e) or isinstance(e, litellm.AuthenticationError)):
                            pool.disabled.add(key_index)
                            key_index, key = await pool.acquire()
                            if key_index is not None:
                                call_kwargs["api_key"] = key
                                key_env = pool.names[key_index]
                                attempt_started = time.perf_counter()
                                continue
                        elif pool and decisions is None and pool_retries < num_retries and (
                                kind in ("rate_limit", "timeout") or (getattr(e, "status_code", None) or 0) >= 500):
                            if kind == "rate_limit":
                                pool.rest(key_index, _retry_after(e, pool_retries))
                            pool_retries += 1
                            key_index, key = await pool.acquire()
                            if key_index is not None:
                                call_kwargs["api_key"] = key
                                key_env = pool.names[key_index]
                                attempt_started = time.perf_counter()
                                continue
                        if besteffort and key_env and not pool and kind in ("quota", "auth"):
                            # One exhausted key must not cost the route (e.g. the floor): try its other keys.
                            exhausted_keys.add(key_env)
                            spare = [k for k in litlm_health.key_envs(m) if k not in exhausted_keys]
                            if spare:
                                key_env = spare[0]
                                call_kwargs["api_key"] = os.environ[key_env]
                                attempt_started = time.perf_counter()
                                continue
                        if _quota_exhausted(e) or (besteffort and kind in ("not_found", "auth")):
                            disabled_routes.add(m)
                            if debug:
                                print(f"litlm disabling exhausted route for this batch: {m}")
                        last = e
                        break
            if last is None:
                last = RuntimeError("all configured fallback routes are disabled")
            try: last._litlm_latency_s = time.perf_counter() - started
            except Exception: pass
            raise last from None
        if adaptive:
            async def _bounded(index):
                await adaptive.acquire()
                try:
                    return await _one(index)
                finally:
                    await adaptive.release()
            tasks = [_bounded(i) for i in range(len(reqs))]
        elif max_concurrency and max_concurrency > 0:
            _sem = asyncio.Semaphore(int(max_concurrency))
            async def _bounded(index):
                async with _sem: return await _one(index)
            tasks = [_bounded(i) for i in range(len(reqs))]
        else:
            tasks = [_one(i) for i in range(len(reqs))]
        if deadline:
            end = asyncio.get_running_loop().time() + deadline
            async def _by_deadline(task):
                left = end - asyncio.get_running_loop().time()
                try:
                    return await asyncio.wait_for(task, left)
                except asyncio.TimeoutError:
                    if asyncio.get_running_loop().time() < end:
                        raise  # the call's own timeout
                    raise TimeoutError(f"unfinished at the batch deadline of {deadline:g}s") from None
            tasks = [_by_deadline(task) for task in tasks]
        if (show_progress or on_result is not None or progress_interval) and len(reqs) > 1:
            results = [None] * len(tasks)
            batch_cost = 0.0
            async def _settled(i, task):
                try:
                    response = await task
                except Exception as error:
                    response = error
                # Wrap and notify in the settling task so callbacks observe true
                # completion order rather than as_completed() iteration order.
                return i, _wrap_result(i, response)

            pending = [asyncio.create_task(_settled(i, task)) for i, task in enumerate(tasks)]
            settled = asyncio.as_completed(pending)
            bar = tq(settled, total=len(tasks), desc="Completing") if show_progress else settled
            failed = 0
            completed = 0
            progress_started = last_progress = time.monotonic()
            errors = []
            try:
                for future in bar:
                    i, result = await future
                    results[i] = result
                    completed += 1
                    now = time.monotonic()
                    if progress_interval and now - last_progress >= progress_interval:
                        elapsed = now - progress_started
                        eta = int((len(tasks) - completed) * elapsed / completed)
                        tuning = f", concurrency {adaptive.limit}/{adaptive.ceiling}" if adaptive else ""
                        print(f"litlm: {completed}/{len(tasks)} settled, {failed} failed, "
                              f"ETA {eta // 60}m {eta % 60}s{tuning}", file=sys.stderr)
                        last_progress = now
                    if result.failed:
                        failed += 1
                        errors.append(result.error)
                    batch_cost += float(result.cost or 0)
                    status = f"cost=${batch_cost:.6f}"
                    if failed:
                        status += (
                            f", ⚠ {failed}/{completed} ({failed / completed:.1%}), "
                            f"{_compact_error_breakdown(errors)}"
                        )
                    if show_progress:
                        bar.set_postfix_str(status)
            finally:
                if show_progress:
                    bar.close()
            return results
        if len(reqs) > 1:
            return await asyncio.gather(*tasks, return_exceptions=True)
        return await asyncio.gather(*tasks)

    # Execute
    raw = await _runner()
    out = [
        r if isinstance(r, (Text, Failure)) else _wrap_result(index, r)
        for index, r in enumerate(raw)
    ]
    if not is_batch and out[0].failed:
        raise out[0].error
    failed = sum(x.failed for x in out)
    if failed:
        call_failures = [x for x in out if x.failed]
        summary = [
            f"litlm: ⚠ {failed}/{len(out)} failed ({failed / len(out):.1%})",
            "litlm: representative error(s):",
            *_representative_failure_lines(call_failures),
            f"litlm: inspect the full error with litlm.get_failure({call_id})",
        ]
        print("\n".join(summary), file=sys.stderr)
    res = [x if x.failed else x.data for x in out] if json else out
    if is_batch:
        resume_options = {
            "model": model,
            "json": json,
            "show_progress": show_progress,
            "caching": caching,
            "prompt_cache": prompt_cache,
            "cache_control": cache_control,
            "num_retries": num_retries,
            "max_tokens": max_tokens,
            "length_retries": length_retries,
            "max_tokens_cap": max_tokens_cap,
            "out_of_tokens": out_of_tokens,
            "budget_notes": budget_notes,
            "timeout": timeout,
            "attempt_timeout": attempt_timeout,
            "deadline": deadline,
            "debug": debug,
            "max_concurrency": max_concurrency,
            "rpm": rpm,
            "api_key_envs": api_key_envs,
            "per_key_rpm": per_key_rpm,
            "progress_interval": progress_interval,
            "reasoning_effort": reasoning_effort,
            "temperature": temperature,
            "on_result": on_result,
            "fallbacks": fallbacks,
            "choices": choices,
            "adaptive_concurrency": adaptive_concurrency,
            "decisions": decisions,
            **kwargs,
        }
        res = BatchResult(res, resume_options=resume_options, replies=out)
        if adaptive:
            res.tuning = adaptive.snapshot()
    else:
        res = res[0]
    _HISTORY.append(res)
    return res

def complete(
    inputs: Any,
    model: str = "openrouter/openai/gpt-4.1-nano",
    system: Optional[str] = None,
    json: bool = False,
    show_progress: bool = True,
    caching: bool = False,
    prompt_cache: Union[bool, str, Dict[str, Any]] = False,
    cache_control: Optional[Dict[str, Any]] = None,
    num_retries: int = 3,
    max_tokens: int = 1024,
    timeout: Optional[float] = 60,
    attempt_timeout: Optional[float] = None,
    deadline: Optional[float] = None,
    debug: bool = False,
    max_concurrency: Optional[int] = 64,
    rpm: Optional[float] = None,
    api_key_envs: Optional[Union[str, Sequence[str]]] = None,
    per_key_rpm: Optional[float] = None,
    progress_interval: Optional[float] = None,
    reasoning_effort: Optional[str] = None,
    temperature: Optional[float] = None,
    on_result: Optional[Callable[[int, Union[Text, Failure]], None]] = None,
    fallbacks: Optional[Sequence[str]] = None,
    template: Optional[str] = None,
    choices: Optional[Sequence[str]] = None,
    adaptive_concurrency: bool = False,
    decisions: Optional[Union[Dict[str, Any], bool]] = None,
    length_retries: int = 0,
    max_tokens_cap: Optional[int] = None,
    out_of_tokens: Optional[str] = None,
    budget_notes: Optional[Dict[float, str]] = None,
    **kwargs: Any,
) -> Union[Text, Failure, BatchResult, Dict[str, Any], List[Any]]:
    args = dict(locals())
    extra = args.pop("kwargs")
    return _run_sync(acomplete(**args, **extra))


complete.__doc__ = acomplete.__doc__.replace(
    "(async; ``complete`` is the sync wrapper)",
    "synchronously (``acomplete`` is the async form)")

# Alias for explicit OpenRouter intent (optional, since complete handles it now)
or_complete = complete


# --- Benchmarks ---
def _percentile(values, percentile):
    """Linearly interpolated percentile without a NumPy dependency."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile / 100.0
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _output_tokens(result):
    usage = getattr(result, "usage", None)
    for name in ("completion_tokens", "output_tokens"):
        value = _get(usage, name)
        if value is not None:
            return int(value)
    return 0


class BenchmarkResult(list):
    """List-compatible benchmark rows with Markdown and notebook table renderers."""
    columns = (
        "provider", "model", "mode", "concurrency", "success",
        "wall_s", "mean_s", "p50_s", "p95_s", "req_s", "tok_s", "error",
    )

    def to_markdown(self):
        def display(value):
            if value is None:
                return "-"
            if isinstance(value, float):
                return f"{value:.3f}"
            return str(value)

        header = "| " + " | ".join(self.columns) + " |"
        divider = "| " + " | ".join("---" for _ in self.columns) + " |"
        lines = [header, divider]
        lines.extend(
            "| " + " | ".join(display(row.get(column)) for column in self.columns) + " |"
            for row in self
        )
        return "\n".join(lines)

    def _repr_html_(self):
        import html
        head = "".join(f"<th>{html.escape(column)}</th>" for column in self.columns)
        body = "".join(
            "<tr>" + "".join(
                f"<td>{html.escape(str(row.get(column, '')))}</td>"
                for column in self.columns
            ) + "</tr>"
            for row in self
        )
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def __str__(self):
        return self.to_markdown()

    def save_markdown(self, path, title="litlm benchmark results", notes=None):
        """Write a standalone report and return its path."""
        path = Path(path)
        lines = [
            f"# {title}",
            "",
            f"Generated {datetime.now().astimezone().isoformat(timespec='seconds')}.",
            "",
        ]
        if notes:
            lines.extend([str(notes).strip(), ""])
        lines.extend([
            self.to_markdown(),
            "",
            "`mean_s`, `p50_s`, and `p95_s` are end-to-end request latency; "
            "`req_s` and `tok_s` use whole-scenario wall time.",
            "",
        ])
        path.write_text("\n".join(lines), encoding="utf-8")
        return path


def benchmark(
    models: Union[str, Sequence[str]],
    prompt: Any = "Reply with exactly: OK",
    requests: int = 8,
    concurrency: Sequence[int] = (1, 4, 8),
    warmup: int = 0,
    show_table: bool = True,
    **completion_kwargs: Any,
) -> BenchmarkResult:
    """Benchmark provider/model routes under sequential and parallel workloads.

    Each scenario sends ``requests`` identical prompts. Concurrency 1 measures a
    sequential workload; larger values measure bounded parallel workloads.
    Retries, caching, and progress are disabled by default. Pass an explicit
    provider-prefixed model to prevent normal bare-model fallback routing from
    mixing providers in a comparison.

    Rows contain aggregate metrics plus ``latencies_s``, ``output_tokens``,
    ``cost``, ``failures``, and ``routes`` for programmatic analysis.
    """
    if isinstance(models, str):
        models = [models]
    else:
        models = list(models)
    levels = [int(value) for value in concurrency]
    if not models:
        raise ValueError("models must contain at least one provider/model route")
    if requests < 1:
        raise ValueError("requests must be at least 1")
    if warmup < 0:
        raise ValueError("warmup cannot be negative")
    if not levels or any(value < 1 for value in levels):
        raise ValueError("concurrency values must be positive integers")

    options = dict(completion_kwargs)
    options.setdefault("show_progress", False)
    options.setdefault("caching", False)
    options.setdefault("num_retries", 0)
    if "max_concurrency" in options:
        raise TypeError("benchmark() controls max_concurrency via concurrency")

    rows = BenchmarkResult()
    for requested_model in models:
        for _ in range(warmup):
            complete(prompt, model=requested_model, **options)

        for level in levels:
            started = time.perf_counter()
            results = complete(
                [prompt for _ in range(requests)],
                model=requested_model,
                max_concurrency=level,
                **options,
            )
            wall_s = time.perf_counter() - started
            successes = [result for result in results if not result.failed]
            latencies = [
                result.latency_s for result in successes
                if result.latency_s is not None
            ]
            tokens = sum(_output_tokens(result) for result in successes)
            routes = sorted(set(result.model_used for result in successes))
            route = routes[0] if len(routes) == 1 else ", ".join(routes)
            provider, _, model_name = (route or requested_model).partition("/")
            if not model_name:
                model_name = provider
                provider = "resolved"
            success_count = len(successes)
            failures = [result for result in results if result.failed]
            error_counts = {}
            for failure in failures:
                name = type(failure.error).__name__
                error_counts[name] = error_counts.get(name, 0) + 1
            rows.append({
                "provider": provider,
                "model": model_name,
                "requested_model": requested_model,
                "mode": "sequential" if level == 1 else "parallel",
                "concurrency": level,
                "requests": requests,
                "successes": success_count,
                "failures": len(failures),
                "success": f"{success_count}/{requests}",
                "wall_s": wall_s,
                "mean_s": sum(latencies) / len(latencies) if latencies else None,
                "p50_s": _percentile(latencies, 50),
                "p95_s": _percentile(latencies, 95),
                "req_s": success_count / wall_s if wall_s else 0.0,
                "tok_s": tokens / wall_s if wall_s else 0.0,
                "output_tokens": tokens,
                "cost": sum(float(result.cost or 0) for result in successes),
                "latencies_s": latencies,
                "routes": routes,
                "errors": error_counts,
                "error": ", ".join(
                    f"{name}×{count}" for name, count in error_counts.items()
                ) or "-",
            })

    if show_table:
        print(rows.to_markdown())
    return rows
