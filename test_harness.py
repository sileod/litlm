import json, os, stat, sys, time

import pytest

import litlm
import litlm_harness

FAKE = f'''#!{sys.executable}
import json, os, sys, time
a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
prompt, system = open(a["--prompt-file"]).read(), open(a["--system-prompt-file"]).read()
if "SLEEP" in prompt:
    open(os.environ["FAKE_PID"], "w").write(str(os.getpid())); time.sleep(60)
bad = "LIMIT" in prompt
os.makedirs(a["--output-dir"])
json.dump(dict(outcome="error" if bad else "finished", error="usage limit reached" if bad else None,
               usage=dict(input_tokens=7, output_tokens=2, total_tokens=9)), open(a["--output-dir"] + "/export.json", "w"))
print(json.dumps([a["--model"], a.get("--thinking"), a["--enabled-tools"], a["--max-turns"], system, prompt, os.listdir(".")]))
sys.exit(3 if bad else 0)
'''


@pytest.fixture(autouse=True)
def fake_vibe(tmp_path, monkeypatch):
    exe = tmp_path / "bin" / "vibe"
    exe.parent.mkdir()
    exe.write_text(FAKE)
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{exe.parent}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_PID", str(tmp_path / "pid"))


def ask(x, **kw):
    return litlm.complete(x, model="vibe/some-model", caching=False, num_retries=0, **kw)


def test_a_harness_answers_like_a_model():
    r = ask("hello", system="Be brief.", reasoning_effort="high")
    model, thinking, tools, turns, system, prompt, files = json.loads(r)
    assert (model, thinking, tools, turns, prompt, files) == ("some-model", "high", "none", "1", "hello", [])  # one turn: code cannot run
    assert system.startswith("Be brief.") and system.endswith(litlm_harness.NO_TOOLS)
    assert r.usage.total_tokens == 9


def test_a_batch_keeps_order():
    assert [json.loads(r)[5] for r in ask(["a", "b", "c"])] == ["a", "b", "c"]


def test_a_longer_exchange_is_a_transcript():
    turns = [{"role": "system", "content": "S"}, {"role": "user", "content": "x"},
             {"role": "assistant", "content": "y"}, {"role": "user", "content": "z"}]
    assert litlm_harness.split_messages(turns) == ("S", "USER: x\n\nASSISTANT: y\n\nUSER: z\n\nASSISTANT:")


def test_a_failed_run_is_a_failure_not_an_answer():
    good, bad = ask(["a", "LIMIT"])
    assert json.loads(good)[5] == "a"
    assert isinstance(bad, litlm.Failure) and "usage limit reached" in str(bad.error)


def test_a_timeout_kills_the_process(tmp_path):
    good, late = ask(["a", "SLEEP"], timeout=5)
    assert json.loads(good)[5] == "a" and isinstance(late, litlm.Failure) and "no answer in 5" in str(late.error)
    time.sleep(.3)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "pid").read_text()), 0)


def test_another_harness_can_be_added(monkeypatch):
    monkeypatch.setitem(litlm_harness.HARNESSES, "echo", lambda folder, model, effort: ["cat", f"{folder}/prompt.txt"])
    litlm_harness.register()
    assert litlm.complete("hello", model="echo/any", caching=False) == "hello"


def test_cached_replies_differ_by_effort(tmp_path, monkeypatch):
    monkeypatch.setattr(litlm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(litlm, "_CACHE_READY", False)
    monkeypatch.setattr(litlm.litellm, "cache", None)
    thinking = lambda effort: json.loads(litlm.complete("same", model="vibe/some-model", caching=True, num_retries=0, reasoning_effort=effort))[1]
    assert [thinking(e) for e in ("low", "high", "low", None)] == ["low", "high", "low", None]
    monkeypatch.setitem(os.environ, "PATH", str(tmp_path))                     # no harness any more: only the cache can answer
    assert [thinking(e) for e in ("low", "high", None)] == ["low", "high", None]


def test_a_cached_reply_does_not_survive_new_instructions(tmp_path, monkeypatch):
    monkeypatch.setattr(litlm, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(litlm, "_CACHE_READY", False)
    monkeypatch.setattr(litlm.litellm, "cache", None)
    call = lambda: litlm.complete("same", model="vibe/some-model", caching=True, num_retries=0)
    first = call()
    assert call() == first
    monkeypatch.setattr(litlm_harness, "NO_TOOLS", "New instructions.")
    assert call() != first and "New instructions." in call()
