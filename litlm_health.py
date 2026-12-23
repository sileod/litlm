"""Route health log and the ``besteffort`` model ladder.

Every provider attempt made by ``complete()`` appends one line to a JSONL log
(``~/.cache/litlm/health.jsonl``; ``LITLM_HEALTH_LOG`` overrides the path, ``0``
disables it). ``besteffort`` ranks the free routes whose keys are set by their
Artificial Analysis index, keeps those scoring above the floor model, skips routes
whose latest attempt put them in a cooldown, and always ends on the floor.
"""
import json
import os
import re
import time
from pathlib import Path
from statistics import median

import requests

BESTEFFORT_FLOOR = "albert/deepseek-v4-flash-0731"

# Seconds a route is skipped by besteffort after its latest attempt failed this way.
COOLDOWN_S = {
    "not_found": 24 * 3600,   # listed in a catalogue but nothing serves it (NIM "Function not found")
    "auth": 24 * 3600,
    "quota": 3 * 3600,
    "timeout": 15 * 60,
    "rate_limit": 2 * 60,
    "error": 5 * 60,
}

# Used when no Artificial Analysis key is available: AA intelligence index snapshot (2026-10-27),
# free routes scoring above the floor (deepseek-v4-flash, 34.3), best first.
DEFAULT_LADDER = [
    "inferx/qwen3.8-max",                          # 45.4
    "inferx/deepseek-v4.1-flash-1017",             # 45.1
    "inferx/glm-5.3",                              # 44.8
    "nvidia_nim/z-ai/glm-5.3",
    "nvidia_nim/stepfun-ai/step-5-preview",        # 43.7
    "inferx/kimi-k3",                              # 43.6
    "nvidia_nim/minimaxai/minimax-m3.1-flash",     # 42.7
    "inferx/glm-5.3-flash",                        # 41.8
    "nvidia_nim/z-ai/glm-5.3-flash",
    "inferx/deepseek-v4.1-flash",                  # 39.5
    "nvidia_nim/deepseek-ai/deepseek-v4.1-flash",
]

PROVIDER_KEY_ENVS = {
    "albert/": "ALBERT_API_KEY",
    "nvidia_nim/": "NVIDIA_API_KEY",
    "inferx/": "INFERX_API_KEY",
    "vercel/": "AI_GATEWAY_API_KEY",
}

AA_URL = "https://artificialanalysis.ai/api/v2/language/models/free"
_AA_TTL_S = 24 * 3600
_CONFIG_ENV = Path.home() / ".config" / "litlm" / "env"


def _cache_dir():
    return Path(os.environ.get("LITLM_CACHE_DIR", Path.home() / ".cache" / "litlm"))


def config_env(name):
    """Environment value, else the ``NAME=value`` line of ~/.config/litlm/env."""
    if os.environ.get(name):
        return os.environ[name]
    try:
        for line in _CONFIG_ENV.read_text().splitlines():
            key, _, value = line.strip().removeprefix("export ").partition("=")
            if key == name and value:
                return value.strip().strip("'\"")
    except OSError:
        pass
    return None


def load_env():
    """Set the ``..._API_KEY`` variables (also ``_2``, ``_3``, ...) of ~/.config/litlm/env that the environment lacks."""
    try:
        lines = _CONFIG_ENV.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        found = re.match(r"\s*(?:export\s+)?(\w+_API_KEY(?:_\d+)?)=(.+)", line)
        if found:
            os.environ.setdefault(found[1], found[2].strip().strip("'\""))


def key_envs(route):
    """Set environment names holding keys for a route's provider: BASE, BASE_2, ... BASE_9."""
    if route.startswith("nvidia_nim/") and os.environ.get("NVIDIA_NIM_API_KEY"):
        return ["NVIDIA_NIM_API_KEY"]
    base = next((env for prefix, env in PROVIDER_KEY_ENVS.items() if route.startswith(prefix)), None)
    if base is None:
        return []
    return [name for name in [base] + [f"{base}_{i}" for i in range(2, 10)] if os.environ.get(name)]


# --- health log ---
def log_path():
    value = os.environ.get("LITLM_HEALTH_LOG")
    if value in ("0", ""):
        return None
    return Path(value) if value else _cache_dir() / "health.jsonl"


def record(route, ok, kind=None, latency_s=None, key_env=None, error=None):
    """Append one attempt; logging failures never affect the completion."""
    path = log_path()
    if path is None:
        return
    rec = {"t": round(time.time(), 3), "route": route, "ok": bool(ok)}
    if kind:
        rec["kind"] = kind
    if latency_s is not None:
        rec["latency_s"] = round(latency_s, 3)
    if key_env:
        rec["key_env"] = key_env
    if error:
        rec["error"] = re.sub(r"\s+", " ", str(error))[:160]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except OSError:
        pass


def read(since_s=7 * 24 * 3600, max_bytes=4 << 20):
    """Recent records (reads only the tail of the log)."""
    path = log_path()
    if path is None or not path.exists():
        return []
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(max(0, size - max_bytes))
        lines = f.read().decode("utf-8", "replace").splitlines()
    if size > max_bytes:
        lines = lines[1:]
    cutoff = time.time() - since_s
    out = []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if rec.get("t", 0) >= cutoff:
            out.append(rec)
    return out


def cooldown(route, records=None, now=None):
    """Seconds left before besteffort retries `route` (0 when available)."""
    now = time.time() if now is None else now
    records = [r for r in (read() if records is None else records) if r.get("route") == route]
    if not records or records[-1].get("ok"):
        return 0.0

    def left(rec):
        return rec["t"] + COOLDOWN_S.get(rec.get("kind"), COOLDOWN_S["error"]) - now

    last = records[-1]
    if last.get("kind") in ("quota", "auth") and last.get("key_env"):
        # Key-scoped failures: the route cools down only while every one of its keys does.
        lefts = []
        for env in key_envs(route):
            rec = next((r for r in reversed(records) if r.get("key_env") == env), None)
            if rec is None or rec.get("ok") or rec.get("kind") not in ("quota", "auth"):
                return 0.0
            lefts.append(left(rec))
        return max(0.0, min(lefts, default=left(last)))
    return max(0.0, left(last))


def stats(since_s=24 * 3600):
    """Per-route summary of recent attempts, best success rate first."""
    records = read(since_s)
    now = time.time()
    rows = {}
    for r in records:
        rows.setdefault(r["route"], []).append(r)
    out = []
    for route, rs in rows.items():
        ok = [r for r in rs if r.get("ok")]
        fails = [r for r in rs if not r.get("ok")]
        out.append({
            "route": route,
            "attempts": len(rs),
            "ok_rate": len(ok) / len(rs),
            "p50_latency_s": round(median(r["latency_s"] for r in ok if "latency_s" in r), 2)
            if any("latency_s" in r for r in ok) else None,
            "last": "ok" if rs[-1].get("ok") else rs[-1].get("kind", "error"),
            "last_error": fails[-1].get("error") if fails else None,
            "cooldown_s": round(cooldown(route, rs, now)),
        })
    return sorted(out, key=lambda row: (-row["ok_rate"], row["p50_latency_s"] or 1e9))


# --- agent checks (tool calling) ---
def _checks_path():
    return _cache_dir() / "agent_checks.json"


def record_check(route, result):
    """Remember the latest agent check of a route (see litlm.probe(agent=True))."""
    path = _checks_path()
    try:
        checks = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        checks = {}
    checks[route] = {**result, "t": round(time.time(), 3)}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(checks, indent=1))
        tmp.replace(path)
    except OSError:
        pass


def agent_check(route, max_age_s=6 * 3600):
    """Latest agent check of `route` if younger than `max_age_s`, else None."""
    try:
        rec = json.loads(_checks_path().read_text()).get(route)
    except (OSError, ValueError):
        return None
    return rec if rec and time.time() - rec.get("t", 0) < max_age_s else None


# --- Artificial Analysis ranking ---
def aa_models(refresh=False):
    """AA free-API model list, cached for a day; [] without a key or network."""
    path = _cache_dir() / "aa_models.json"
    if not refresh and path.exists() and time.time() - path.stat().st_mtime < _AA_TTL_S:
        try:
            return json.loads(path.read_text())
        except ValueError:
            pass
    key = config_env("ARTIFICIAL_ANALYSIS_API_KEY")
    if not key:
        return []
    models, page = [], 1
    try:
        while True:
            r = requests.get(AA_URL, headers={"x-api-key": key}, params={"page": page}, timeout=10)
            r.raise_for_status()
            data = r.json()
            models += data["data"]
            if not data["pagination"]["has_more"]:
                break
            page += 1
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(models))
    except (requests.RequestException, ValueError, KeyError):
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            return []
    return models


_NOISE = re.compile(r"-(fp8|fp4|int4|int8|autoround|awq|instruct|it|preview|chat|free|\d{4})$")


def _norm(model_id):
    return model_id.split("/")[-1].lower().replace(".", "-").replace("_", "-")


def aa_score(route, models, index="intelligence"):
    """AA index for a route's model, matched by slug after stripping quantization/date suffixes."""
    field = f"artificial_analysis_{index}_index"
    scores = {m["slug"]: (m.get("evaluations") or {}).get(field) for m in models}
    name = _norm(route)
    while True:
        for slug in (name, f"nvidia-{name}"):
            if scores.get(slug) is not None:
                return scores[slug]
        stripped = _NOISE.sub("", name)
        if stripped == name:
            return None
        name = stripped


def ladder(catalogue, index="intelligence", floor=None, models=None):
    """Routes from `catalogue` scoring strictly above the floor on AA `index`, best first."""
    floor = floor or os.environ.get("LITLM_BESTEFFORT_FLOOR", BESTEFFORT_FLOOR)
    models = aa_models() if models is None else models
    if not models:
        return [r for r in DEFAULT_LADDER if key_envs(r)]
    threshold = aa_score(floor, models, index)
    scored = [(aa_score(r, models, index), r) for r in catalogue]
    scored = [(s, r) for s, r in scored if s is not None and (threshold is None or s > threshold)]
    return [r for s, r in sorted(scored, key=lambda sr: -sr[0])]
