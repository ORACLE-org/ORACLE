"""The two-level verifier: the free runtime rule, the graded LLM judge, and the evidence the proxy collects for it."""
import json
import math
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from oracle import DISC, Oracle, ProgramOutcome, Router
from oracle.config import ModelConfig, OracleConfig, ServerConfig, VerifierConfig, build
from oracle.server import create_app
from oracle.verification import CallableVerifier, GradedLLMJudge, RuntimeRule, TwoLevelVerifier
from oracle.verification.twolevel import cap, fit_steps, split_messages


def out(payload=None, **kw):
    return ProgramOutcome("p", payload=dict(payload or {}), **kw)


# --- level 1: the runtime rule --------------------------------------------------
def test_runtime_rule_rejects_cut_off_and_empty_runs():
    rule = RuntimeRule(time_limit_s=900, max_steps=50)
    assert rule.check(out({"final": "patch applied"})) is None
    assert rule.check(out({"answer": "42"})) is None and rule.check(out({"patch": "diff --git a b"})) is None
    assert rule.check(out()) == "no_output" and rule.check(out({"final": "   "})) == "no_output"
    assert rule.check(out({"trajectory": "ran the tests"})) == "no_output"  # work without a final output is not an answer
    assert rule.check(out({"final": "x", "timed_out": True})) == "limit"
    assert rule.check(out({"final": "x", "status": "Timeout"})) == "limit" and rule.check(out({"final": "x", "status": "max_steps"})) == "limit"
    assert rule.check(out({"final": "x", "status": "completed"})) is None
    assert rule.check(out({"final": "x"}, wall_time_s=900.0)) == "limit" and rule.check(out({"final": "x"}, wall_time_s=899.0)) is None
    assert rule.check(out({"final": "x", "steps": 50})) == "limit" and rule.check(out({"final": "x", "steps": "n/a"})) is None
    assert RuntimeRule(require_output=False).check(out()) is None


# --- level 2: the graded judge --------------------------------------------------
def _reply(text, top=None):
    msg = {"choices": [{"message": {"role": "assistant", "content": text}}]}
    if top is not None:
        msg["choices"][0]["logprobs"] = {"content": [{"token": " ", "top_logprobs": []}, {"token": text.strip(), "top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in top.items()]}]}
    return msg


def test_judge_score_is_the_expected_rating():
    p = GradedLLMJudge.parse
    assert p(_reply(" 7", {"7": 0.8, "8": 0.2})) == pytest.approx(7.2 / 9)  # graded: the expectation over the digit's distribution
    assert p(_reply(" 9", {"9": 0.5, " 9": 0.25, "0": 0.25, "PASS": 0.9})) == pytest.approx(6.75 / 9)  # non-digit tokens are ignored
    assert p(_reply("Score: 6")) == pytest.approx(6 / 9) and p(_reply("3")) == pytest.approx(3 / 9)  # no log-probabilities: the written digit
    assert p(_reply("no idea")) is None and p(_reply("10")) is None and p({}) is None and p({"choices": []}) is None


def test_judge_prompt_shows_the_run_and_fits_a_budget():
    j = GradedLLMJudge("http://judge/v1", "judge-model", caps=(200, 200, 400, 200))
    msgs = [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Fix the bug."}]
    msgs += [m for i in range(40) for m in ({"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": json.dumps({"cmd": f"pytest -k t{i}"})}}]}, {"role": "tool", "content": f"result {i} " + "x" * 50})]
    text = j.render(out({"request": "Fix the bug.", "trajectory": msgs, "final": "All tests pass.", "extra": {"Final database state": "orders=3"}}))
    assert "## Instructions given to the agent\nYou are a coding agent." in text and "## User request\nFix the bug." in text
    assert 'bash({"cmd": "pytest -k t0"})' in text and "result 39" in text and "intermediate steps omitted" in text  # first and last steps kept
    assert "## Final database state\norders=3" in text and "## Final output\nAll tests pass." in text and text.endswith("## How the run ended\nThe agent ended on its own.")
    assert len(j.render(out({"trajectory": "y" * 5000, "final": "z"}), shrink=0.5)) < len(j.render(out({"trajectory": "y" * 5000, "final": "z"})))
    body = j.request(out({"final": "z"}))
    assert body["messages"][-1] == {"role": "assistant", "content": "Score:"} and body["continue_final_message"] and body["logprobs"] and body["messages"][0]["role"] == "system"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    j.mode = 1  # an endpoint that refuses chat-template arguments keeps the prefix and the log-probabilities
    kept = j.request(out({"final": "z"}))
    assert kept["messages"][-1]["content"] == "Score:" and kept["logprobs"] and "chat_template_kwargs" not in kept
    j.mode = 3
    plain = j.request(out({"final": "z"}))
    assert plain["messages"][-1]["role"] == "user" and "logprobs" not in plain and "chat_template_kwargs" not in plain
    system, steps = split_messages(msgs[:4])
    assert system == "You are a coding agent." and len(steps) == 2 and steps[1].startswith("[tool] result 0")
    assert cap("a" * 100, 10).startswith("aaaaa\n...[90 chars omitted]") and fit_steps(["a", "b"], 10) == "a\nb"


def _judge_endpoint(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))


def test_judge_adapts_to_the_endpoint(run, monkeypatch):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if "continue_final_message" in body:  # an endpoint without assistant prefixes
            return httpx.Response(400, json={"error": "unknown field continue_final_message"})
        if len(body["messages"][1]["content"]) > 3000:
            return httpx.Response(400, json={"error": "This model's maximum context length is exceeded"})
        return httpx.Response(200, json=_reply("7", {"7": 1.0}))

    _judge_endpoint(monkeypatch, handler)
    j = GradedLLMJudge("http://judge/v1", "judge-model")
    assert run(j.verify(out({"trajectory": "w" * 4000, "final": "done"}))) == pytest.approx(7 / 9)
    assert j.mode == 2 and len(seen) == 4 and len(seen[3]["messages"][1]["content"]) < len(seen[2]["messages"][1]["content"])  # dropped the thinking switch, then the prefix, then shrank the record
    assert run(j.verify(out({"final": "done"}))) == pytest.approx(7 / 9) and len(seen) == 5  # the working mode is remembered
    assert j.describe()["mode"] == "logprobs" and j.describe()["calls"] == 5


def test_judge_keeps_the_prefix_when_only_template_arguments_are_refused(run, monkeypatch):
    seen = []

    def handler(request):  # a server that takes assistant prefixes but no chat-template arguments
        body = json.loads(request.content)
        seen.append(body)
        if "chat_template_kwargs" in body:
            return httpx.Response(400, json={"error": "chat_template_kwargs is not supported"})
        return httpx.Response(200, json=_reply("6", {"6": 0.5, "8": 0.5}))

    _judge_endpoint(monkeypatch, handler)
    j = GradedLLMJudge("http://judge/v1", "judge-model")
    assert run(j.verify(out({"final": "done"}))) == pytest.approx(7 / 9)
    assert j.describe()["mode"] == "prefix+logprobs" and len(seen) == 2 and seen[1]["messages"][-1] == {"role": "assistant", "content": "Score:"}


def test_judge_failure_is_a_failed_verification_not_a_zero(run, monkeypatch):
    _judge_endpoint(monkeypatch, lambda request: httpx.Response(200, json=_reply("I cannot say")))

    async def go():
        r = Router(["a", "b"], "ucb", verifier=TwoLevelVerifier.with_llm_judge("http://judge/v1", "m", max_attempts=2))
        r.bind("p", "do the thing")
        assert math.isnan(await r.complete("p", ProgramOutcome("p", payload={"final": "done"})))
        assert r.feedback.failed == 1 and r.selector.n_update == 0  # an unreadable judge teaches the selector nothing

    run(go())


# --- the two levels together ----------------------------------------------------
def test_two_level_verifier_calls_the_judge_only_when_the_rule_passes(run):
    calls = []

    async def judge(outcome):
        calls.append(outcome.program_id)
        return 0.7

    v = TwoLevelVerifier(CallableVerifier("judge", judge), RuntimeRule(time_limit_s=900))
    assert run(v.verify(out({"final": "done"}))) == 0.7 and calls == ["p"]
    assert run(v.verify(out({"final": "done"}, wall_time_s=950.0))) == 0.0 and run(v.verify(out())) == 0.0 and calls == ["p"]  # rejected for free
    assert run(v.verify(out({"final": "done"}, success=1.0))) == 1.0 and run(v.verify(out(success=0.0))) == 0.0 and calls == ["p"]  # the harness's own score wins
    d = v.describe()
    assert d["rule_rejected"] == {"limit": 1, "no_output": 1} and d["judged"] == 1 and d["reported"] == 2 and d["mean_judge_score"] == 0.7
    strict = TwoLevelVerifier(CallableVerifier("judge", judge), prefer_reported=False)
    assert run(strict.verify(out({"final": "done"}, success=1.0))) == 0.7 and len(calls) == 2


def test_router_feeds_the_first_request_and_the_wall_time_to_the_verifier(run):
    seen = {}

    async def judge(outcome):
        seen.update(outcome.payload, wall=outcome.wall_time_s)
        return 0.9

    async def go():
        r = Router(["a", "b"], "ucb", verifier=TwoLevelVerifier(CallableVerifier("judge", judge)))
        b = r.bind("p", "summarise the report")
        assert b.verifier == "two_level"
        assert await r.complete("p", ProgramOutcome("p", payload={"final": "a summary"})) == 0.9
        assert seen["request"] == "summarise the report" and seen["wall"] >= 0.0
        assert r.feedback.state()["verifier_details"]["two_level"]["judged"] == 1

    run(go())


# --- evidence collected by the proxy ----------------------------------------------
def _backend() -> FastAPI:
    """A stand-in model server.  The content of the last message scripts an abnormal reply."""
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(req: Request):
        p = await req.json()
        mode = (p.get("messages") or [{}])[-1].get("content")
        if mode == "[backend down]":
            return JSONResponse({"error": "backend down"}, status_code=500)
        if p.get("stream"):
            async def gen():
                yield b'data: {"choices":[{"delta":{"content":"The fix "}}]}\n\ndata: {"choices":[{"delta":{"content":"is in."}}]}\n\n'
                yield b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"submit","arguments":"{\\"ok\\":"}}]}}]}\n\ndata: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"true}"}}]}}]}\n\n'
                yield b'data: {"choices":[],"usage":{"prompt_tokens":3,"completion_tokens":7}}\n\ndata: [DONE]\n\n'

            return StreamingResponse(gen(), media_type="text/event-stream")
        if mode == "[no choices]":
            return JSONResponse({"choices": []})
        if mode == "[no choices key]":
            return JSONResponse({"usage": {"prompt_tokens": 3, "completion_tokens": 0}})
        return JSONResponse({"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "bash", "arguments": "{\"cmd\": \"pytest\"}"}}]}}], "usage": {"prompt_tokens": 3, "completion_tokens": 5}})

    return app


class _Cut(httpx.AsyncByteStream):
    """A response stream that breaks off after its first chunk."""

    async def __aiter__(self):
        yield b'data: {"choices":[{"delta":{"content":"The fix "}}]}\n\n'
        raise httpx.ReadError("connection lost")


class _Mux(httpx.AsyncBaseTransport):
    def __init__(self, apps):
        self.t = {host: httpx.ASGITransport(app=a) for host, a in apps.items()}

    async def handle_async_request(self, request):
        if b"[stream breaks]" in request.content:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Cut())
        return await self.t[request.url.host].handle_async_request(request)


def _proxy(capture=True):
    judged = []

    async def judge(outcome):
        judged.append(dict(outcome.payload))
        return 0.8

    router = Router(["strong", "weak"], "round_robin", verifier=TwoLevelVerifier(CallableVerifier("judge", judge)))
    o = Oracle(router, DISC({"strong": 100_000, "weak": 100_000}, policy=None))
    models = [ModelConfig("strong", "http://strong/v1"), ModelConfig("weak", "http://weak/v1")]
    client = httpx.AsyncClient(transport=_Mux({"strong": _backend(), "weak": _backend()}))
    return create_app(o, models, ServerConfig(capture_evidence=capture), client=client), o, judged


def test_proxy_collects_the_evidence_the_judge_reads(run):
    app, o, judged = _proxy()
    first = [{"role": "system", "content": "You are an agent."}, {"role": "user", "content": "fix the test"}]
    last = first + [{"role": "assistant", "content": "running"}, {"role": "tool", "content": "1 passed"}]

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c, app.router.lifespan_context(app):
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "p1"})
            assert o.lookup("p1").evidence == {"trajectory": first, "final": 'bash({"cmd": "pytest"})'}
            r = await c.post("/v1/chat/completions", json={"messages": last, "program_id": "p1", "program_done": True, "stream": True})
            assert r.status_code == 200
            await o.router.feedback.drain()
            assert o.router.finished["p1"].score == 0.8 and len(judged) == 1 and o.router.finished["p1"].evidence == {}  # the transcript is not kept
            assert judged[0]["request"] == "fix the test" and judged[0]["trajectory"] == last and judged[0]["final"] == 'The fix is in.\nsubmit({"ok":true})'
            # the harness's own payload wins over what the proxy saw, and its score skips the judge
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "p2"})
            await c.post("/programs/p2/complete", json={"payload": {"final": "my own answer", "status": "timeout"}})
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "p3", "program_done": True, "program_success": 1.0})
            await o.router.feedback.drain()
            assert o.router.finished["p2"].score == 0.0 and o.router.finished["p3"].score == 1.0 and len(judged) == 1
            assert (await c.get("/state")).json()["router"]["feedback"]["verifier_details"]["two_level"]["rule_rejected"]["limit"] == 1

    run(go())


@pytest.mark.parametrize("empty", ["[no choices]", "[no choices key]"])
def test_last_response_without_output_is_not_graded_on_an_earlier_turn(run, empty):
    """The program's last response carries no output: the verifier must not see the tool call of the turn before."""
    app, o, judged = _proxy()
    first = [{"role": "user", "content": "fix the test"}]
    last = first + [{"role": "assistant", "content": "running"}, {"role": "tool", "content": empty}]

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c, app.router.lifespan_context(app):
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "p"})
            assert o.lookup("p").evidence["final"] == 'bash({"cmd": "pytest"})'  # the first turn answered with a tool call
            r = await c.post("/v1/chat/completions", json={"messages": last, "program_id": "p", "program_done": True})
            assert r.status_code == 200 and not r.json().get("choices")
            await o.router.feedback.drain()
            fb = o.router.feedback.state()
            assert judged == [], f"the judge was shown {judged[0].get('final')!r}, the output of the turn before"
            assert o.router.finished["p"].score == 0.0 and fb["verifier_details"]["two_level"]["rule_rejected"]["no_output"] == 1
            assert fb["completed"] == 1 and fb["failed"] == 0 and o.lookup("p") is None  # credited once, slot released
            assert (await c.post("/programs/p/complete", json={})).status_code == 404 and o.router.feedback.state()["completed"] == 1

    run(go())


def test_backend_failure_on_the_last_request_is_not_a_quality_label(run):
    """An error status or a broken stream on the last request: no stale output is graded, and the failure itself is not scored."""
    app, o, judged = _proxy()
    first = [{"role": "user", "content": "fix the test"}]

    def last(mark):
        return first + [{"role": "assistant", "content": "running"}, {"role": "tool", "content": mark}]

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c, app.router.lifespan_context(app):
            for pid, stream in (("e1", False), ("e2", True)):  # the backend answers 500
                await c.post("/v1/chat/completions", json={"messages": first, "program_id": pid})
                r = await c.post("/v1/chat/completions", json={"messages": last("[backend down]"), "program_id": pid, "program_done": True, "stream": stream})
                assert r.status_code == 500 and r.json() == {"error": "backend down"}  # the error reaches the client unchanged
                assert o.lookup(pid) is None and pid not in o.scheduler.where and pid not in o.router.finished  # slot released, nothing to verify
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "e3"})  # the stream breaks off
            with pytest.raises(httpx.ReadError):
                await c.post("/v1/chat/completions", json={"messages": last("[stream breaks]"), "program_id": "e3", "program_done": True, "stream": True})
            assert o.lookup("e3") is None and "e3" not in o.scheduler.where and "e3" not in o.router.finished
            await o.router.feedback.drain()
            fb = o.router.feedback.state()
            assert judged == [] and fb["completed"] == 0 and fb["failed"] == 0 and fb["verifier_details"]["two_level"]["rule_rejected"] == {"limit": 0, "no_output": 0}
            # the harness's own score or evidence still counts when the backend fails
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "e4"})
            await c.post("/v1/chat/completions", json={"messages": last("[backend down]"), "program_id": "e4", "program_done": True, "program_success": 1.0})
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "e5"})
            await c.post("/v1/chat/completions", json={"messages": last("[backend down]"), "program_id": "e5", "program_done": True, "program_payload": {"final": "my own answer"}})
            await o.router.feedback.drain()
            assert o.router.finished["e4"].score == 1.0 and o.router.finished["e5"].score == 0.8 and [j["final"] for j in judged] == ["my own answer"]
            # a failed request in the middle of a program leaves no output behind for a later completion
            await c.post("/v1/chat/completions", json={"messages": first, "program_id": "e6"})
            await c.post("/v1/chat/completions", json={"messages": last("[backend down]"), "program_id": "e6"})
            assert o.lookup("e6").evidence == {"trajectory": last("[backend down]")}
            await c.post("/programs/e6/complete", json={})
            await o.router.feedback.drain()
            assert o.router.finished["e6"].score == 0.0 and len(judged) == 1  # no output: level 1, no judge call

    run(go())


def test_evidence_of_one_exchange_stays_together(run):
    """The response on record belongs to the request on record; a tool-only last response is still judged."""
    app, o, judged = _proxy()
    a, b = [{"role": "user", "content": "first"}], [{"role": "user", "content": "first"}, {"role": "user", "content": "second"}]

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c, app.router.lifespan_context(app):
            await c.post("/v1/chat/completions", json={"messages": a, "program_id": "p"})
            o.record_exchange("p", messages=b, begin=True)  # a second request starts ...
            assert o.lookup("p").evidence == {"trajectory": b}
            o.record_exchange("p", messages=a, final="answer to the first")  # ... while an earlier one finishes: its own pair is stored
            assert o.lookup("p").evidence == {"trajectory": a, "final": "answer to the first"}
            o.record_exchange("p", messages=b, final="answer to the second")
            assert o.lookup("p").evidence == {"trajectory": b, "final": "answer to the second"}
            await c.post("/v1/chat/completions", json={"messages": a, "program_id": "t", "program_done": True})  # one request, answered with a tool call only
            await o.router.feedback.drain()
            assert o.router.finished["t"].score == 0.8 and judged[-1]["final"] == 'bash({"cmd": "pytest"})' and judged[-1]["trajectory"] == a

    run(go())


def test_proxy_evidence_capture_can_be_switched_off(run):
    app, o, judged = _proxy(capture=False)

    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c, app.router.lifespan_context(app):
            await c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}], "program_id": "p", "program_done": True})
            await o.router.feedback.drain()
            assert o.router.finished["p"].evidence == {} and o.router.finished["p"].score == 0.0 and not judged  # no evidence: the rule rejects

    run(go())


# --- config ----------------------------------------------------------------------
def test_config_builds_the_two_level_verifier():
    cfg = OracleConfig.from_dict({
        "models": [{"name": "s", "url": "http://x/v1"}, {"name": "w", "url": "http://y/v1"}],
        "verification": {"verifiers": [{"name": "two_level", "type": "two_level", "options": {"url": "http://judge/v1", "model": "judge-model", "time_limit_s": 900}}]},
        "scheduler": {"enabled": False},
    })
    o = build(cfg)
    v = o.router.verifiers["two_level"]
    assert isinstance(v, TwoLevelVerifier) and isinstance(v.judge, GradedLLMJudge) and v.judge.model == "judge-model" and v.rule.time_limit_s == 900
    assert o.router.bind("p", "anything").verifier == "two_level" and o.router.task_adaptive
    with pytest.raises(ValueError, match="url"):
        build(OracleConfig.from_dict({"models": [{"name": "s", "url": "http://x/v1"}], "verification": {"verifiers": [{"name": "v", "type": "two_level"}]}}))


@pytest.mark.parametrize("name", ["full", "router_only", "scheduler_only", "task_specific_verifiers", "llm_selector"])
def test_example_configs_build_with_and_without_a_judge(run, monkeypatch, name):
    """The two-level verifier is on only when a judge is configured; without one the router learns from reported scores."""
    monkeypatch.setenv("API_KEY", "test")
    path = Path(__file__).resolve().parent.parent / "examples" / "configs" / f"{name}.yaml"
    assert build(OracleConfig.load(path)) is not None  # as shipped
    bare = OracleConfig.load(path)
    bare.verification.verifiers = []  # no judge, no verifier
    judged = OracleConfig.load(path)  # a judge added the way `oracle serve --judge model=url` adds it
    judged.verification.verifiers = [VerifierConfig(name="two_level", type="two_level", options={"url": "http://judge/v1", "model": "judge"})] + [v for v in judged.verification.verifiers if v.name != "two_level"]
    o, j = build(bare), build(judged)
    assert isinstance(j.router.verifiers["two_level"], TwoLevelVerifier) and j.router.verifiers["two_level"].prefer_reported
    if o.router is None:  # scheduler only: nothing learns
        return
    assert o.router.verifiers == {} and o.router.bind("p", "anything").verifier == "reported"

    async def go():
        assert await o.router.complete("p", ProgramOutcome("p", success=0.0)) is not None  # a reported score, 0 included, is learned from
        o.router.bind("q", "anything")
        assert math.isnan(await o.router.complete("q", ProgramOutcome("q", payload={"final": "an answer"})))  # no score, no verifier: not learned from
        fb = o.router.feedback.state()
        assert fb["completed"] == 1 and fb["failed"] == 1

    run(go())
