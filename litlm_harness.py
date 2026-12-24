"""Coding harnesses as models: ``vibe/glm-5-3`` asks Mistral Vibe, on its subscription, instead of an API.

Each call is one headless process in an empty folder with every tool off, so the harness only answers. It goes
through LiteLLM as a custom provider: batches, cache, retries, timeouts and fallbacks work as for any other route.
``reasoning_effort`` becomes the harness's thinking level. ``max_tokens``, ``temperature`` and the like have no
equivalent there and are ignored. A call costs a few seconds of CPU, so batches run at most CONCURRENCY at a time.
"""
import asyncio
import json
import os
import signal
import tempfile
from pathlib import Path

import litellm

CONCURRENCY = int(os.environ.get("LITLM_HARNESS_CONCURRENCY", 12))
SYSTEM = "Answer the user's message directly."
# Vibe 3.2 offers `run_typescript` and `bash` whatever --enabled-tools says. With one turn, a model that calls a tool gets no
# result and no second turn: the call fails, and no answer can come from code.
NO_TOOLS = ("Tools are switched off, including run_typescript and bash, even if they are listed. Calling one ends the conversation "
            "without an answer. Work everything out yourself and reply in text.")


class HarnessError(RuntimeError):
    pass


def _text(content):
    return content if isinstance(content, str) else "\n".join(p.get("text", "") for p in content or [])


def split_messages(messages):
    """(system, prompt): a lone user message is sent as it is, a longer exchange as a labelled transcript."""
    system = "\n\n".join(_text(m["content"]) for m in messages if m["role"] == "system")
    turns = [(m["role"], _text(m["content"])) for m in messages if m["role"] != "system"]
    if len(turns) == 1:
        return system or SYSTEM, turns[0][1]
    return system or SYSTEM, "\n\n".join(f"{role.upper()}: {text}" for role, text in turns) + "\n\nASSISTANT:"


def _vibe(folder, model, effort):
    return ["vibe", "--prompt-file", f"{folder}/prompt.txt", "--system-prompt-file", f"{folder}/system.txt",
            "--model", model, *(["--thinking", effort] if effort else []), "--enabled-tools", "none",
            "--max-turns", "1", "--approval-policy", "ask", "--output", "text", "--output-dir", f"{folder}/out"]


# name -> f(folder, model, effort): the command that answers folder/prompt.txt under folder/system.txt on its output.
# It may write out/export.json with `usage` and `outcome`, as Vibe does. Call register() after adding one.
HARNESSES = {"vibe": _vibe}


def is_harness(route):
    return route.split("/", 1)[0] in HARNESSES


def call_signature(route):
    """What a reply depends on besides the messages, the model and the effort: the command and the fixed instructions."""
    return [HARNESSES[route.split("/", 1)[0]]("", "", None), SYSTEM, NO_TOOLS]


async def ask(harness, model, messages, effort=None, timeout=None):
    """(reply, usage dict) of one headless call. The process group is killed on timeout or cancellation."""
    system, prompt = split_messages(messages)
    with tempfile.TemporaryDirectory(prefix="litlm-harness-") as folder:
        Path(folder, "prompt.txt").write_text(prompt)
        Path(folder, "system.txt").write_text(f"{system}\n\n{NO_TOOLS}")
        Path(folder, "work").mkdir()
        p = await asyncio.create_subprocess_exec(
            *HARNESSES[harness](folder, model, effort), cwd=f"{folder}/work", start_new_session=True,
            stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            out, err = await asyncio.wait_for(p.communicate(), timeout)
        finally:
            if p.returncode is None:
                os.killpg(p.pid, signal.SIGKILL)
                await p.wait()
        export = Path(folder, "out", "export.json")
        info = json.loads(export.read_text()) if export.exists() else {}
    if p.returncode or info.get("outcome", "finished") != "finished":
        why = info.get("error") or info.get("stop_reason") or err.decode(errors="replace")[-500:]
        raise HarnessError(f"{harness} exited with {p.returncode}: {why}")
    return out.decode(errors="replace").strip(), info.get("usage") or {}


class HarnessLLM(litellm.CustomLLM):
    async def acompletion(self, model, messages, model_response, optional_params, timeout=None, custom_llm_provider=None,
                          **kwargs):
        params = {**kwargs.get("litellm_params", {}), **optional_params}
        harness = params.get("custom_llm_provider") or custom_llm_provider
        effort = (params.get("extra_body") or {}).get("reasoning_effort")
        timeout = timeout if isinstance(timeout, (int, float)) else None
        try:
            text, usage = await ask(harness, model, messages, effort, timeout)
        except TimeoutError:
            raise litellm.Timeout(f"{harness} gave no answer in {timeout} s", model=model, llm_provider=harness) from None
        model_response.model = model
        model_response.choices[0].message.content = text
        model_response.choices[0].finish_reason = "stop"
        model_response.usage = litellm.Usage(prompt_tokens=usage.get("input_tokens", 0),
                                             completion_tokens=usage.get("output_tokens", 0),
                                             total_tokens=usage.get("total_tokens", 0))
        return model_response


def register():
    known = {p["provider"] for p in litellm.custom_provider_map}
    litellm.custom_provider_map += [{"provider": h, "custom_handler": HarnessLLM()} for h in HARNESSES if h not in known]
    litellm.utils.custom_llm_setup()
