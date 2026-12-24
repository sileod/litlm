"""Model-name resolution and provider fallback ordering for litlm.

A bare model name (e.g. "gpt-oss-120b") is resolved into an ordered fallback list, cheapest first:
    albert (free)  ->  nvidia_nim (free)  ->  Gemini BYOK  ->  openrouter :free  ->  openrouter (paid)
A provider-prefixed name ("openrouter/…", "nvidia_nim/…", "albert/…", "inferx/…") is passed through
as-is (no fuzzy fallback). ``direct/<litellm-provider>/<model>`` bypasses litlm routing and is passed
directly to LiteLLM. Albert (albert.api.etalab.gouv.fr) is an OpenAI-compatible endpoint, so it is
reached through litellm's openai/ handler + api_base (see _litellm_model); so is InferX.
``besteffort`` (or ``besteffort/coding``) resolves to the best healthy free routes, ending on a floor
model (see litlm_health). ``vibe/<model>`` asks a coding harness on its subscription (see litlm_harness).
"""
import os
import requests
from datetime import datetime, timedelta
from functools import lru_cache

import litlm_harness
import litlm_health

# --- provider config / caches ---
_NVIDIA_PROVIDER_ALIASES = {"deepseek": "deepseek-ai"}
_NVIDIA_MODELS_TTL = timedelta(days=1)
_NVIDIA_MODELS_CACHE = {}

ALBERT_API_BASE = "https://albert.api.etalab.gouv.fr/v1"
_ALBERT_MODELS_TTL = timedelta(days=1)
_ALBERT_MODELS_CACHE = {}
_ALBERT_CHAT_TYPES = {"text-generation", "image-text-to-text"}

INFERX_API_BASE = "https://model.inferx.net/endpoints/v1"
_INFERX_MODELS_CACHE = {}


# --- model catalogues (per provider) ---
@lru_cache(maxsize=1)
def _fetch_or_models():
    try:
        return [m["id"] for m in requests.get("https://openrouter.ai/api/v1/models", timeout=2).json()["data"]]
    except Exception:
        return []


def _fetch_nvidia_models(api_base, api_key):
    if not api_key:
        return []
    now = datetime.now()
    cache_key = (api_base, api_key)
    cached = _NVIDIA_MODELS_CACHE.get(cache_key)
    if cached and now - cached[0] < _NVIDIA_MODELS_TTL:
        return cached[1]
    try:
        r = requests.get(f"{api_base.rstrip('/')}/models",
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=2)
        models = [m["id"] for m in r.json().get("data", [])]
        _NVIDIA_MODELS_CACHE[cache_key] = (now, models)
        return models
    except Exception:
        return cached[1] if cached else []


def _fetch_albert_models(api_base, api_key):
    """Chat-capable model ids exposed by an Albert (etalab) OpenAI-compatible endpoint."""
    if not api_key:
        return []
    now = datetime.now()
    cache_key = (api_base, api_key)
    cached = _ALBERT_MODELS_CACHE.get(cache_key)
    if cached and now - cached[0] < _ALBERT_MODELS_TTL:
        return cached[1]
    try:
        r = requests.get(f"{api_base.rstrip('/')}/models",
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=2)
        models = [m["id"] for m in r.json().get("data", [])
                  if m.get("type") in _ALBERT_CHAT_TYPES or "type" not in m]
        _ALBERT_MODELS_CACHE[cache_key] = (now, models)
        return models
    except Exception:
        return cached[1] if cached else []


def _fetch_inferx_models(api_base, api_key):
    if not api_key:
        return []
    now = datetime.now()
    cached = _INFERX_MODELS_CACHE.get((api_base, api_key))
    if cached and now - cached[0] < timedelta(days=1):
        return cached[1]
    try:
        r = requests.get(f"{api_base.rstrip('/')}/models",
                         headers={"Authorization": f"Bearer {api_key}"}, timeout=2)
        models = [m["id"] for m in r.json().get("data", [])]
        _INFERX_MODELS_CACHE[(api_base, api_key)] = (now, models)
        return models
    except Exception:
        return cached[1] if cached else []


def _fetch_vercel_free_models():
    """Vercel AI Gateway language models priced $0 (served only once the account has a card on file)."""
    try:
        r = requests.get("https://ai-gateway.vercel.sh/v1/models", timeout=2)
        return [m["id"] for m in r.json().get("data", []) if m.get("type") == "language"
                and all(str((m.get("pricing") or {}).get(k, "1")) in ("0", "0.0") for k in ("input", "output"))]
    except Exception:
        return []


# --- name helpers ---
def _strip_prefix(model):
    for prefix in ("openrouter/", "nvidia_nim/", "albert/", "inferx/", "vercel/"):
        if model.startswith(prefix):
            return model[len(prefix):]
    return model


def _strip_free(model):
    return model[:-5] if model.endswith(":free") else model


def _uniq(items):
    out = []
    for item in items:
        if item not in out:
            out.append(item)
    return out


def _nvidia_slug(model):
    if "/" not in model:
        return model
    provider, rest = model.split("/", 1)
    return f"{_NVIDIA_PROVIDER_ALIASES.get(provider, provider)}/{rest}"


def _albert_slug(target, models):
    """Best Albert model id for a bare `target`, or None. Exact (full id or basename) then substring."""
    if not target or not models:
        return None
    t = _strip_free(_strip_prefix(target)).lower()
    for m in models:
        if m.lower() == t or m.split("/")[-1].lower() == t:
            return m
    cands = [m for m in models if t in m.lower()]
    return sorted(cands, key=len)[0] if cands else None


def _resolve_or_model(model, free=False):
    target = _strip_free(_strip_prefix(model))
    models = _fetch_or_models()
    pool = [m for m in models if m.endswith(":free") == free]
    exact = f"{target}:free" if free else target
    if exact in pool:
        return exact
    cands = [m for m in pool if target in _strip_free(m)]
    if cands:
        return sorted(cands, key=lambda m: ("latest" not in m, _strip_free(m) != target, len(m)))[0]
    return exact


def _known_or_model(model):
    target = _strip_free(_strip_prefix(model))
    return any(target in _strip_free(m) for m in _fetch_or_models())


def _gemini_route(base, openrouter_slug):
    """Direct LiteLLM Gemini route when the resolved model is a Google Gemini model."""
    target = openrouter_slug if openrouter_slug.startswith("google/") else base
    if target.startswith("google/"):
        target = target.split("/", 1)[1]
    if target.startswith("gemini-") and os.environ.get("GEMINI_API_KEY"):
        return f"direct/gemini/{target}"
    return None


# --- routing ---
def _litellm_model(m):
    if m.startswith("direct/"):
        return m[len("direct/"):]
    # albert/<id> and inferx/<id> are OpenAI-compatible endpoints; litellm reaches them via its
    # openai/ handler + api_base.
    for prefix in ("albert/", "inferx/", "vercel/"):
        if m.startswith(prefix):
            return f"openai/{m[len(prefix):]}"
    return m


def _free_catalogue():
    """Exact routes listed by the free providers whose keys are set."""
    albert = _fetch_albert_models(os.environ.get("ALBERT_API_BASE", ALBERT_API_BASE), os.environ.get("ALBERT_API_KEY"))
    nvidia = _fetch_nvidia_models(
        os.environ.get("NVIDIA_NIM_API_BASE", "https://integrate.api.nvidia.com/v1"),
        os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("NVIDIA_API_KEY"))
    inferx = _fetch_inferx_models(os.environ.get("INFERX_API_BASE", INFERX_API_BASE), os.environ.get("INFERX_API_KEY"))
    vercel = _fetch_vercel_free_models() if os.environ.get("AI_GATEWAY_API_KEY") else []
    return ([f"albert/{m}" for m in albert] + [f"nvidia_nim/{m}" for m in nvidia]
            + [f"inferx/{m}" for m in inferx] + [f"vercel/{m}" for m in vercel])


def _besteffort_models(model, healthy=True):
    """Best free routes first (AA-ranked or LITLM_BESTEFFORT), unhealthy ones skipped, floor last."""
    index = model.split("/", 1)[1] if "/" in model else "intelligence"
    floor = os.environ.get("LITLM_BESTEFFORT_FLOOR", litlm_health.BESTEFFORT_FLOOR)
    override = os.environ.get("LITLM_BESTEFFORT")
    if override:
        ladder = [r.strip() for r in override.split(",") if r.strip()]
    else:
        ladder = litlm_health.ladder(_free_catalogue(), index=index, floor=floor)
    if healthy:
        records = litlm_health.read()
        ladder = [r for r in ladder if not litlm_health.cooldown(r, records)]
    return _uniq([r for r in ladder if r != floor] + [floor])


def _fallback_models(model):
    """Resolve a bare model through free/BYOK routes before OpenRouter."""
    if model.startswith("direct/"):
        if model.count("/") < 2:
            raise ValueError("direct routes require direct/<litellm-provider>/<model>")
        return [model]
    if model.startswith("openrouter/"):
        return [model]
    if model.startswith("nvidia_nim/"):
        return [f"nvidia_nim/{_nvidia_slug(_strip_prefix(model))}"]
    if model.startswith(("albert/", "inferx/", "vercel/")) or litlm_harness.is_harness(model):
        return [model]
    if model == "besteffort" or model.startswith("besteffort/"):
        return _besteffort_models(model)
    if "/" in model:
        return [f"openrouter/{model}"]

    base = _strip_free(_strip_prefix(model))

    # 1) albert (free)
    albert_slug = _albert_slug(base, _fetch_albert_models(
        os.environ.get("ALBERT_API_BASE", ALBERT_API_BASE), os.environ.get("ALBERT_API_KEY")))
    albert = [f"albert/{albert_slug}"] if albert_slug else []

    # bare names must fuzzy-match *some* provider; only error if nothing matched anywhere
    if not albert and _fetch_or_models() and not _known_or_model(model):
        raise ValueError(f"Unknown model '{model}'. Use an exact provider/model name to bypass fuzzy matching.")

    # OpenRouter resolution also gives provider-qualified names used by NIM/Gemini.
    free_or = f"openrouter/{_resolve_or_model(base, free=True)}"
    paid_slug = _resolve_or_model(base)
    paid_or = f"openrouter/{paid_slug}"

    # 2) nvidia_nim (free)
    nvidia_slug = _nvidia_slug(paid_slug)
    nvidia_models = _fetch_nvidia_models(
        os.environ.get("NVIDIA_NIM_API_BASE", "https://integrate.api.nvidia.com/v1"),
        os.environ.get("NVIDIA_NIM_API_KEY") or os.environ.get("NVIDIA_API_KEY"))
    nvidia = [f"nvidia_nim/{nvidia_slug}"] if nvidia_slug in nvidia_models else []

    # 3) direct Gemini BYOK, before any OpenRouter route.
    gemini_route = _gemini_route(base, paid_slug)
    gemini = [gemini_route] if gemini_route else []

    return _uniq(albert + nvidia + gemini + [free_or, paid_or])
