import asyncio
import io
import os
import time
from contextlib import redirect_stderr
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import litlm
import litlm_cli


def _response(content):
    message = SimpleNamespace(content=content)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message)], usage=None,
        model="test-model", _hidden_params={"response_cost": 0.5},
    )


@pytest.fixture(autouse=True)
def clean_state():
    for store in (litlm._HISTORY, litlm._COSTS, litlm._FAILURES, litlm._MODEL_USED):
        store.clear()


def fake(replies, calls=None):
    """acompletion stub answering from `replies`, keyed by the last user message."""
    async def acompletion(**kwargs):
        content = kwargs["messages"][-1]["content"]
        if calls is not None:
            calls.append(content)
        await asyncio.sleep(0)
        reply = replies(content) if callable(replies) else replies
        return _response(reply)
    return acompletion


def run(inputs, replies, calls=None, **kwargs):
    kwargs.setdefault("model", "openrouter/test")
    kwargs.setdefault("show_progress", False)
    with patch.object(litlm, "acompletion", fake(replies, calls)), redirect_stderr(io.StringIO()):
        return litlm.complete(inputs, **kwargs)


def test_template_fills_dict_rows_as_a_batch():
    calls = []
    out = run([{"name": "Ada"}, {"name": "Alan"}], lambda c: c.upper(), calls, template="Hi {name}")
    assert calls == ["Hi Ada", "Hi Alan"]
    assert out == ["HI ADA", "HI ALAN"]


def test_template_fills_scalars_and_single_rows():
    assert run("x", lambda c: c, template="<{input}>") == "<x>"
    assert run({"a": 1}, lambda c: c, template="a={a}") == "a=1"


def test_template_accepts_dataframe_rows():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"q": ["one", "two"]})
    assert run(df, lambda c: c, template="Q: {q}") == ["Q: one", "Q: two"]


def test_choices_normalize_labels_and_instruct_once():
    calls = []
    out = run(["a", "b"], lambda c: "**Positive**." if c.startswith("a") else "I'd say negative here",
              calls, choices=["positive", "negative"])
    assert out == ["positive", "negative"]
    assert out[1].raw_text == "I'd say negative here"
    assert calls[0].endswith("Answer with exactly one of: positive, negative.")


def test_unparseable_choice_becomes_resumable_failure():
    replies = iter(["maybe", "positive"])
    calls = []
    out = run(["a"] * 1 + ["b"], lambda c: "negative" if c.startswith("b") else next(replies),
              calls, choices=["positive", "negative"])
    assert out[0].failed and isinstance(out[0].error, ValueError)
    assert out[1] == "negative"
    with patch.object(litlm, "acompletion", fake(lambda c: next(replies), calls)), redirect_stderr(io.StringIO()):
        out.resume()
    assert out == ["positive", "negative"]
    # the instruction is not appended a second time on resume
    assert calls[-1].count("Answer with exactly one of") == 1


def test_json_parse_failure_does_not_discard_batch():
    out = run(["a", "b"], lambda c: '{"k": 1}' if c == "a" else "no json", json=True)
    assert out[0] == {"k": 1}
    assert out[1].failed


def test_scalar_parse_failure_still_raises():
    with pytest.raises(ValueError):
        run("a", "not json", json=True)


def test_json_and_choices_are_exclusive():
    with pytest.raises(ValueError):
        litlm.complete("a", json=True, choices=["x"])


def test_summary_is_one_line():
    out = run(["a", "b"], lambda c: "ok")
    summary = out.summary()
    assert "\n" not in summary
    assert summary.startswith("2/2 ok | cost=$1.000000 | routes: openrouter/test×2")


def test_routes_and_doctor(monkeypatch):
    assert litlm.routes("openrouter/x/y") == ["openrouter/x/y"]
    assert litlm.routes("x", fallbacks=["direct/a/b", "direct/a/b", "openrouter/c"]) == [
        "direct/a/b", "openrouter/c"]
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    status = litlm.doctor()
    assert status["gemini"] is True and status["anthropic"] is False


# --- async API, tool calls, concurrency, import hygiene ---
import inspect
import subprocess
import sys


def test_sync_and_async_signatures_match():
    assert inspect.signature(litlm.complete) == inspect.signature(litlm.acomplete)
    assert "synchronously" in litlm.complete.__doc__


def test_acomplete_runs_inside_a_running_loop_without_nest_asyncio():
    async def main():
        with patch.object(litlm, "acompletion", fake(lambda c: c * 2)):
            batch = await litlm.acomplete(["a", "b"], model="openrouter/t", show_progress=False)
            return batch, getattr(asyncio.get_running_loop(), "_nest_patched", False)

    batch, patched = asyncio.run(main())
    assert batch == ["aa", "bb"] and not patched


def test_aresume_retries_failures_in_a_running_loop():
    replies = iter(["no json", '{"ok": 1}'])

    async def main():
        with patch.object(litlm, "acompletion", fake(lambda c: '{"ok": 0}' if c == "a" else next(replies))), \
                redirect_stderr(io.StringIO()):
            batch = await litlm.acomplete(["a", "b"], model="openrouter/t", json=True, show_progress=False)
            assert batch[1].failed
            await batch.aresume()
            return batch

    assert asyncio.run(main()) == [{"ok": 0}, {"ok": 1}]


def test_import_does_not_patch_asyncio_or_environment():
    code = (
        "import os, asyncio; before = dict(os.environ); import litlm; "
        "assert dict(os.environ) == before; "
        "assert not hasattr(asyncio, '_nest_patched'); print('ok')"
    )
    env = {k: v for k, v in __import__("os").environ.items() if k != "NVIDIA_NIM_API_KEY"}
    env["NVIDIA_API_KEY"] = "x"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
    assert out.stdout.strip() == "ok", out.stderr


def test_tool_calls_are_first_class():
    call = SimpleNamespace(id="c1", type="function",
                           function=SimpleNamespace(name="f", arguments='{"x": 1}'))

    async def acompletion(**kwargs):
        assert kwargs["tools"] == [{"type": "function"}]
        message = SimpleNamespace(content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="tool_calls")],
                               usage=None, model="m", _hidden_params={})

    with patch.object(litlm, "acompletion", acompletion):
        answer = litlm.complete("hi", model="openrouter/t", tools=[{"type": "function"}])
    assert answer == "" and answer.tool_calls == [call]
    assert answer.finish_reason == "tool_calls"
    assert answer.message.tool_calls == [call] and answer.raw.model == "m"


def test_default_concurrency_is_bounded():
    active = peak = 0

    async def acompletion(**kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.001)
        active -= 1
        return _response("ok")

    with patch.object(litlm, "acompletion", acompletion):
        litlm.complete(["x"] * 200, model="openrouter/t", show_progress=False)
        assert peak == 64
        peak = 0
        litlm.complete(["x"] * 200, model="openrouter/t", show_progress=False, max_concurrency=None)
        assert peak == 200


def _reply(text, finish="stop"):
    message = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason=finish)], usage=None, model="t",
                           _hidden_params={})


def test_empty_batch_reply_is_a_failure_that_resume_repairs():
    async def request(**kwargs):
        return _reply("" if kwargs["max_tokens"] < 100 and kwargs["messages"][0]["content"] == "hard" else "ok", "length")
    with patch.object(litlm, "acompletion", request):
        batch = litlm.complete(["easy", "hard"], model="direct/openai/t", max_tokens=10, show_progress=False)
        assert [x.failed for x in batch] == [False, True] and "empty reply" in str(batch[1].error)
        assert batch.resume(max_tokens=1000) == ["ok", "ok"]
        assert litlm.complete("hard", model="direct/openai/t", max_tokens=10) == ""


def test_deadline_returns_what_is_done():
    async def request(**kwargs):
        if kwargs["messages"][0]["content"] == "slow":
            await asyncio.sleep(30)
        return _reply("ok")
    started = time.monotonic()
    with patch.object(litlm, "acompletion", request):
        batch = litlm.complete(["fast", "slow", "fast"], model="direct/openai/t", deadline=1, show_progress=False)
    assert time.monotonic() - started < 10
    assert [x.failed for x in batch] == [False, True, False] and "deadline" in str(batch[1].error)


def test_keys_come_from_the_config_file_when_unset(monkeypatch):
    import litlm_health
    monkeypatch.setenv("ALBERT_API_KEY", "from-shell")
    monkeypatch.setenv("ALBERT_API_KEY_2", "x")
    monkeypatch.delenv("ALBERT_API_KEY_2")  # registered with monkeypatch, so the loaded value is undone
    litlm_health._CONFIG_ENV.write_text("export ALBERT_API_KEY='file'\nALBERT_API_KEY_2=\"second\"\nPATH=/nowhere\n")
    path = os.environ["PATH"]
    litlm_health.load_env()
    assert os.environ["ALBERT_API_KEY"] == "from-shell" and os.environ["ALBERT_API_KEY_2"] == "second"
    assert os.environ["PATH"] == path


def test_length_retries_isolate_items_and_bill_attempts(monkeypatch):
    calls, saved = [], []
    monkeypatch.setenv("KEY_A", "a")
    monkeypatch.setenv("KEY_B", "b")

    async def request(**kwargs):
        name = kwargs["messages"][0]["content"]
        limit = kwargs["max_tokens"]
        calls.append((name, limit, kwargs["api_key"]))
        reply = _reply("partial" if limit == 20 else "", "length") if name == "hard" and limit < 35 else _reply("done")
        reply._hidden_params["response_cost"] = 0.25
        return reply

    with patch.object(litlm, "acompletion", request):
        result = litlm.complete(["hard", "easy"], model="openrouter/t", api_key_envs=["KEY_A", "KEY_B"],
            max_tokens=10, length_retries=2, max_tokens_cap=35, num_retries=0, max_concurrency=1,
            show_progress=False, on_result=lambda i, x: saved.append((i,x)))
    assert result == ["done", "done"]
    assert saved == [(0,"done"), (1,"done")]
    assert calls == [("hard",10,"a"), ("hard",20,"b"), ("hard",35,"a"), ("easy",10,"b")]
    assert [r.cost for r in result] == [.75,.25]
    assert len(litlm._COSTS) == 4


def test_a_reply_cut_at_the_budget_ends_in_an_answer():
    calls = []

    async def request(**kwargs):
        calls.append(kwargs)
        cut = kwargs["messages"][0]["content"] == "hard" and len(kwargs["messages"]) == 1
        reply = _reply("", "length") if cut else _reply("neutral")
        reply.choices[0].message.reasoning_content = "so far" if cut else None
        reply._hidden_params["response_cost"] = 0.25
        return reply

    with patch.object(litlm, "acompletion", request):
        hard, easy = litlm.complete(["hard", "easy"], model="openrouter/t", max_tokens=10, reasoning_effort="low",
                                    out_of_tokens="Answer now.", max_concurrency=1, show_progress=False)
    assert (hard, hard.forced, hard.reasoning, hard.cost) == ("neutral", True, "so far", .5)
    assert (easy, easy.forced, easy.cost) == ("neutral", False, .25)
    last = calls[1]
    assert [m["content"] for m in last["messages"]] == ["hard", "so far", "Answer now."]
    assert last["max_tokens"] == litlm.ANSWER_TOKENS and last["extra_body"]["reasoning_effort"] == "none"
    assert calls[0]["extra_body"]["reasoning_effort"] == calls[2]["extra_body"]["reasoning_effort"] == "low"


def test_a_forced_answer_that_is_cut_is_a_failure_with_its_cost():
    async def request(**kwargs):
        reply = _reply("neut", "length")
        reply._hidden_params = {"response_cost": .25}
        reply.choices[0].message.reasoning_content = "so far"
        return reply

    with patch.object(litlm, "acompletion", request):
        batch = litlm.complete(["x"], model="openrouter/t", max_tokens=10, out_of_tokens="Answer now.", show_progress=False)
    assert batch[0].failed and batch[0].forced and batch[0].cost == .5 and "truncated" in str(batch[0].error)
    record = litlm_cli._record(batch[0])
    assert record["failed"] and record["forced"] and record["truncated"]


@pytest.mark.parametrize("options, sent", [
    ({"reasoning": {"max_tokens": 2000}}, {"reasoning": {"max_tokens": 2000}}),
    ({"reasoning": {"max_tokens": 8000}, "reasoning_effort": "low"}, {"reasoning": {"effort": "low", "max_tokens": 8000}}),
    ({"reasoning": {"effort": "high"}}, {"reasoning_effort": "high"}),
])
def test_reasoning_options_reach_the_provider_and_stop_for_the_forced_answer(options, sent):
    calls = []

    async def request(**kwargs):
        calls.append(kwargs)
        return _reply("", "length") if len(calls) == 1 else _reply("yes")

    with patch.object(litlm, "acompletion", request):
        litlm.complete("x", model="openrouter/t", max_tokens=10, out_of_tokens="Answer now.", **options)
    assert [c["extra_body"] for c in calls] == [sent, {"reasoning_effort": "none"}]


def test_a_json_batch_keeps_its_costs_and_routes():
    replies = iter(['{"a": 1}', "no json", '{"a": 2}'])

    async def request(**kwargs):
        reply = _reply(next(replies))
        reply._hidden_params = {"response_cost": .25}
        return reply

    with patch.object(litlm, "acompletion", request):
        batch = litlm.complete(["x", "y"], model="openrouter/t", json=True, max_concurrency=1, show_progress=False)
        assert batch[0] == {"a": 1} and batch[1].failed
        assert [r.cost for r in batch.replies] == [.25, .25] and "cost=$0.500000" in batch.summary() and "openrouter/t" in batch.summary()
        assert batch.resume() == [{"a": 1}, {"a": 2}]
    assert [r.cost for r in batch.replies] == [.25, .5] and "cost=$0.750000" in batch.summary()


def test_notes_on_the_way_share_one_budget():
    calls = []

    async def request(**kwargs):
        calls.append(kwargs)
        n = len(kwargs["messages"]) // 2
        stops = 1 if kwargs["messages"][0]["content"] == "easy" else 2
        reply = _reply("done") if n == stops else _reply("", "length")
        reply.choices[0].message.reasoning_content = f"part {n};" if n < 2 else None
        return reply

    with patch.object(litlm, "acompletion", request):
        hard, easy = litlm.complete(["hard", "easy"], model="openrouter/t", max_tokens=100, reasoning_effort="low", max_concurrency=1,
                                    out_of_tokens="Answer now.", budget_notes={.3: "30% used."}, show_progress=False)
        with pytest.raises(ValueError, match="budget_notes"):
            litlm.complete("x", budget_notes={.5: "half"})
    assert (hard, hard.forced, hard.reasoning) == ("done", True, "part 0;part 1;")
    assert (easy, easy.forced, easy.reasoning) == ("done", False, "part 0;part 1;")       # it finished after the note
    assert [c["max_tokens"] for c in calls] == [30, 70, litlm.ANSWER_TOKENS, 30, 70]
    assert [m["content"] for m in calls[2]["messages"]] == ["hard", "part 0;", "30% used.", "part 1;", "Answer now."]
    assert [c["extra_body"]["reasoning_effort"] for c in calls[:3]] == ["low", "low", "none"]


def test_a_second_model_answers_for_one_that_was_cut():
    calls = []

    async def request(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            raise RuntimeError("down")
        reply = _reply("", "length") if len(calls) == 1 else _reply("neutral")
        reply.choices[0].message.reasoning_content = "so far" if len(calls) == 1 else None
        return reply

    with patch.object(litlm, "acompletion", request):
        reply = litlm.complete("x", model="openrouter/a", fallbacks=["openrouter/a", "openrouter/b"], max_tokens=10,
                               reasoning_effort="low", num_retries=0, out_of_tokens="Answer now.")
    assert reply == "neutral" and reply.forced and reply.reasoning == "so far"
    assert calls[2]["extra_body"]["reasoning_effort"] == "none" and calls[2]["max_tokens"] == litlm.ANSWER_TOKENS
    with pytest.raises(ValueError, match="harness"):
        litlm.complete("x", model="vibe/glm-5-3", out_of_tokens="Answer now.")


def test_exhausted_length_failure_and_resume():
    limits = []

    async def request(**kwargs):
        limits.append(kwargs["max_tokens"])
        return _reply("unfinished", "length") if len(limits) < 5 else _reply("done")

    with patch.object(litlm, "acompletion", request):
        batch = litlm.complete(["x"], model="direct/openai/t", max_tokens=4,
                               length_retries=5, max_tokens_cap=14)
        assert batch[0].failed and "max_tokens=14" in str(batch[0].error)
        assert limits == [4,8,14]
        assert batch.resume() == ["done"]
        assert limits == [4,8,14,4,8]


def test_length_retries_respect_k_and_finish_reason():
    limits = []

    async def request(**kwargs):
        limits.append(kwargs["max_tokens"])
        return _reply("", "stop" if len(limits) == 4 else "length")

    with patch.object(litlm, "acompletion", request):
        with pytest.raises(ValueError, match="max_tokens=40"):
            litlm.complete("x", model="direct/openai/t", max_tokens=10, length_retries=2)
        assert litlm.complete(["x"],model="direct/openai/t",max_tokens=10,length_retries=2)[0].failed
        assert limits == [10,20,40,10]
        with pytest.raises(ValueError, match="length_retries"):
            litlm.complete("x",length_retries=-1)
        with pytest.raises(ValueError, match="max_tokens_cap"):
            litlm.complete("x",max_tokens=10,max_tokens_cap=8)


def test_length_retries_async_json_preserve_original_prompt():
    calls = []

    async def request(**kwargs):
        calls.append((kwargs["messages"], kwargs["max_tokens"]))
        if len(calls) == 1:
            return _reply('{"answer":', "length")
        return _reply('{"answer": "ok"}')

    with patch.object(litlm, "acompletion", request):
        result = asyncio.run(litlm.acomplete("x", json=True, model="direct/openai/t",
                                             max_tokens=50, length_retries=1))
    assert result == {"answer": "ok"}
    assert calls[0][0] == calls[1][0]
    assert [tokens for _, tokens in calls] == [50, 100]
