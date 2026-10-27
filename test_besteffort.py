import asyncio
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

import litlm
import litlm_health
from litlm_health import aa_score, cooldown, ladder
from litlm_providers import _besteffort_models, _fallback_models, _litellm_model

AA = [
    {"slug": slug, "evaluations": {"artificial_analysis_intelligence_index": ii,
                                    "artificial_analysis_coding_index": code}}
    for slug, ii, code in [
        ("deepseek-v4-flash", 34.3, 69.1),
        ("glm-5-3", 44.8, 74.8),
        ("step-5", 43.7, None),
        ("minimax-m3-1-flash", 42.7, None),
        ("nvidia-nemotron-3-ultra-550b-a55b", 22.9, 49.3),
        ("qwen3-8-27b", 33.7, 68.1),
    ]
]
FLOOR = "albert/deepseek-v4-flash-0731"
CATALOGUE = [
    FLOOR,
    "nvidia_nim/z-ai/glm-5.3",
    "nvidia_nim/stepfun-ai/step-5-preview",
    "nvidia_nim/minimaxai/minimax-m3.1-flash",
    "nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b",
    "inferx/Qwen3.8-27B-FP8",
    "inferx/unknown-model",
]


def _response(text="ok"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text, reasoning_content=None))],
        usage={}, _hidden_params={},
    )


def test_aa_score_strips_dates_previews_quantization_and_vendor_prefix():
    assert aa_score(FLOOR, AA) == 34.3
    assert aa_score("nvidia_nim/stepfun-ai/step-5-preview", AA) == 43.7
    assert aa_score("inferx/Qwen3.8-27B-FP8", AA) == 33.7
    assert aa_score("nvidia_nim/nvidia/nemotron-3-ultra-550b-a55b", AA) == 22.9
    assert aa_score("nvidia_nim/minimaxai/minimax-m3.1-flash", AA, "coding") is None
    assert aa_score("inferx/unknown-model", AA) is None


def test_ladder_keeps_only_models_above_the_floor_best_first():
    assert ladder(CATALOGUE, models=AA, floor=FLOOR) == [
        "nvidia_nim/z-ai/glm-5.3",
        "nvidia_nim/stepfun-ai/step-5-preview",
        "nvidia_nim/minimaxai/minimax-m3.1-flash",
    ]
    assert ladder(CATALOGUE, index="coding", models=AA, floor=FLOOR) == ["nvidia_nim/z-ai/glm-5.3"]


def test_ladder_without_aa_data_uses_default_ladder_for_set_keys():
    with patch.dict("os.environ", {"NVIDIA_API_KEY": "k"}, clear=True):
        out = ladder(CATALOGUE, models=[], floor=FLOOR)
    assert out and all(r.startswith("nvidia_nim/") for r in out)


def test_besteffort_skips_cooling_routes_but_never_the_floor():
    now = time.time()
    litlm_health.record("nvidia_nim/z-ai/glm-5.3", False, "not_found")
    litlm_health.record(FLOOR, False, "timeout")
    with (
        patch.dict("os.environ", {}, clear=True),
        patch("litlm_providers._free_catalogue", return_value=CATALOGUE),
        patch("litlm_health.aa_models", return_value=AA),
    ):
        assert _fallback_models("besteffort") == [
            "nvidia_nim/stepfun-ai/step-5-preview",
            "nvidia_nim/minimaxai/minimax-m3.1-flash",
            FLOOR,
        ]
        assert _besteffort_models("besteffort", healthy=False)[0] == "nvidia_nim/z-ai/glm-5.3"
    assert cooldown("nvidia_nim/z-ai/glm-5.3", now=now + 25 * 3600) == 0


def test_besteffort_override_and_floor_env():
    env = {"LITLM_BESTEFFORT": "inferx/kimi-k3, nvidia_nim/z-ai/glm-5.3", "LITLM_BESTEFFORT_FLOOR": "albert/x"}
    with patch.dict("os.environ", env, clear=True):
        assert _fallback_models("besteffort") == ["inferx/kimi-k3", "nvidia_nim/z-ai/glm-5.3", "albert/x"]


def test_quota_cooldown_is_per_key():
    route = "nvidia_nim/z-ai/glm-5.3"
    with patch.dict("os.environ", {"NVIDIA_API_KEY": "a", "NVIDIA_API_KEY_2": "b"}, clear=True):
        litlm_health.record(route, False, "quota", key_env="NVIDIA_API_KEY")
        assert cooldown(route) == 0          # the second key has no failure yet
        litlm_health.record(route, False, "quota", key_env="NVIDIA_API_KEY_2")
        assert cooldown(route) > 0


def test_inferx_route_uses_openai_handler():
    assert _fallback_models("inferx/kimi-k3") == ["inferx/kimi-k3"]
    assert _litellm_model("inferx/kimi-k3") == "openai/kimi-k3"
    with patch.dict("os.environ", {"INFERX_API_KEY": "secret"}, clear=True):
        kw = litlm._with_provider_env("inferx/kimi-k3", {})
    assert kw["api_key"] == "secret" and kw["api_base"].startswith("https://model.inferx.net")


def test_besteffort_falls_through_dead_route_logs_health_and_disables_it_for_the_batch():
    calls = []

    async def fake(**kw):
        calls.append(kw["model"])
        if kw["model"] == "openai/dead":
            raise RuntimeError('{"status":404,"title":"Not Found","detail":"Function abc not found"}')
        return _response("42")

    env = {"LITLM_BESTEFFORT": "inferx/dead", "ALBERT_API_KEY": "a", "INFERX_API_KEY": "x"}
    with patch.dict("os.environ", env, clear=True), patch("litlm.acompletion", side_effect=fake):
        out = litlm.complete(["q1", "q2", "q3"], model="besteffort", max_concurrency=1, show_progress=False)
    assert [str(x) for x in out] == ["42"] * 3
    assert {x.model_used for x in out} == {FLOOR}
    assert calls.count("openai/dead") == 1          # disabled for the rest of the batch
    recs = litlm_health.read()
    assert recs[0]["route"] == "inferx/dead" and recs[0]["kind"] == "not_found"
    assert sum(r["ok"] for r in recs) == 3 and all(r["key_env"] == "ALBERT_API_KEY" for r in recs if r["ok"])


def test_besteffort_rotates_keys_and_survives_an_exhausted_floor_key():
    used = []

    async def fake(**kw):
        used.append(kw["api_key"])
        if kw["api_key"] == "k1":
            raise RuntimeError("quota exceeded for this key")
        return _response("ok")

    env = {"LITLM_BESTEFFORT": FLOOR, "ALBERT_API_KEY": "k1", "ALBERT_API_KEY_2": "k2"}
    with patch.dict("os.environ", env, clear=True), patch("litlm.acompletion", side_effect=fake):
        out = litlm.complete(["a", "b", "c", "d"], model="besteffort", max_concurrency=1, show_progress=False)
    assert not out.failures and all(x.model_used == FLOOR for x in out)
    assert used.count("k1") == 1                    # the exhausted key is not rotated in again


def test_probe_reports_each_route():
    async def fake(**kw):
        if kw["model"] == "openai/bad":
            raise RuntimeError("tenant quota exceeded")
        return _response("42")

    env = {"ALBERT_API_KEY": "a", "INFERX_API_KEY": "x"}
    with patch.dict("os.environ", env, clear=True), patch("litlm.acompletion", side_effect=fake):
        rows = {r["route"]: r for r in litlm.probe(["albert/good", "inferx/bad"])}
    assert rows["albert/good"]["ok"] and rows["albert/good"]["correct"]
    assert rows["inferx/bad"]["kind"] == "quota"
    stats = {s["route"]: s for s in litlm.health()}
    assert stats["inferx/bad"]["last"] == "quota" and stats["inferx/bad"]["cooldown_s"] > 0


def test_vercel_route_uses_ai_gateway():
    assert _fallback_models("vercel/deepseek/deepseek-v4-flash") == ["vercel/deepseek/deepseek-v4-flash"]
    assert _litellm_model("vercel/deepseek/deepseek-v4-flash") == "openai/deepseek/deepseek-v4-flash"
    with patch.dict("os.environ", {"AI_GATEWAY_API_KEY": "v"}, clear=True):
        kw = litlm._with_provider_env("vercel/deepseek/deepseek-v4-flash", {})
    assert kw["api_key"] == "v" and kw["api_base"] == "https://ai-gateway.vercel.sh/v1"


def _tool_response(name, arguments):
    call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=name, arguments=arguments))
    msg = SimpleNamespace(content="", reasoning_content=None, tool_calls=[call])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg, finish_reason="tool_calls")], usage={}, _hidden_params={})


def test_agent_probe_requires_tool_call_and_round_trip_and_caches_result():
    async def fake(**kw):
        model, msgs = kw["model"], kw["messages"]
        if msgs[-1]["role"] == "tool":
            return _response("It is PAPAYA-42." if model == "openai/good" else "I don't know.")
        if model == "openai/notools":
            return _response("Sure, here is the file.")
        return _tool_response("read_file", '{"path": "notes.txt"}')

    env = {"ALBERT_API_KEY": "a"}
    with patch.dict("os.environ", env, clear=True), patch("litlm.acompletion", side_effect=fake):
        rows = {r["route"]: r for r in litlm.probe(["albert/good", "albert/notools", "albert/forgets"], agent=True)}
    assert rows["albert/good"]["ok"]
    assert not rows["albert/notools"]["ok"] and not rows["albert/notools"]["tool_call"]
    assert rows["albert/forgets"]["tool_call"] and not rows["albert/forgets"]["round_trip"]
    assert litlm_health.agent_check("albert/good")["ok"]
    assert litlm_health.agent_check("albert/forgets", max_age_s=0) is None


def test_tools_default_to_auto_and_nim_tools_use_openai_handler():
    seen = {}

    async def fake(**kw):
        seen.update(kw)
        return _response("ok")

    with patch.dict("os.environ", {"NVIDIA_API_KEY": "n"}, clear=True), patch("litlm.acompletion", side_effect=fake):
        litlm.complete("hi", model="nvidia_nim/z-ai/glm-5.3", tools=[litlm._AGENT_TOOL])
    assert seen["model"] == "openai/z-ai/glm-5.3" and seen["tool_choice"] == "auto"
    assert seen["api_base"] == "https://integrate.api.nvidia.com/v1"


def test_free_suffix_is_matched_and_vercel_keys_are_known():
    assert aa_score("vercel/nvidia/nemotron-3.5-ultra-550b-a55b-free", [
        {"slug": "nvidia-nemotron-3-5-ultra-550b-a55b", "evaluations": {"artificial_analysis_intelligence_index": 30}}]) == 30
    with patch.dict("os.environ", {"AI_GATEWAY_API_KEY": "v"}, clear=True):
        assert litlm_health.key_envs("vercel/x/y") == ["AI_GATEWAY_API_KEY"]
