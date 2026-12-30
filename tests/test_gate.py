"""The selector gate (per-type learning over a frozen selector) and the LLM selector adapter."""
import json
import math
import random

import httpx
import numpy as np
import pytest

from oracle import ProgramOutcome, Router, RoutingContext
from oracle.routing import CallableSelector, LLMSelector, SelectorGate, TaskAdaptive
from oracle.routing.gate import ADVICE, FOLLOW, SCORES

MODELS = ["big", "small"]


def ctx(pid="p", prompt="x", task_type=None, **md):
    return RoutingContext(program_id=pid, prompt=prompt, features=np.ones(1), task_type=task_type, metadata=dict(md))


def advisor(fn):
    return CallableSelector(MODELS, fn)


# --- the gate -----------------------------------------------------------------
def test_choices_gate_cold_start_and_own_play_credit():
    g = SelectorGate(MODELS, advisor(lambda c: "big"), mode="choices", cold_start=2)
    assert g.choices == ["small", FOLLOW, "big"]  # tie-break order: force the cheapest, follow, then the stronger model
    cs = [ctx(f"p{i}") for i in range(6)]
    picks = [g.select(c) for c in cs]
    assert picks == ["small", "big", "big", "small", "big", "big"] and all(c.metadata[ADVICE] == "big" for c in cs)  # small, follow, force big, twice
    assert g.tries == {"small": 2, FOLLOW: 2, "big": 2}
    for c, m, r in zip(cs, picks, [0.2, 0.9, 0.5, 0.2, 0.9, 0.5]):
        g.update(c, m, r)
    # each outcome is credited to the choice that was played, although "follow" and "force big" ran the same model here
    assert g.n == {"small": 2, FOLLOW: 2, "big": 2} and g.value(FOLLOW) == pytest.approx(1.8 / 3) and g.value("big") == pytest.approx(1.0 / 3) and g.value("small") == pytest.approx(0.4 / 3)
    assert g.select(ctx("p6")) == "big" and g.follow_rate == pytest.approx(5 / 7) and g.estimate(ctx(), "big") == pytest.approx(1 / 3)
    st = g.state()
    assert st["advisor"] == "callable" and st["mode"] == "choices" and set(st["choices"]) == {"force small", "follow", "force big"} and st["behaviour"] == "follows the advisor"
    with pytest.raises(ValueError, match="advisor"):
        SelectorGate(MODELS, advisor(lambda c: "big"), fn=1)
    with pytest.raises(ValueError, match="already a gate"):
        SelectorGate(MODELS, g)
    with pytest.raises(ValueError, match="not in the gate"):
        SelectorGate(MODELS, CallableSelector(["big", "other"], lambda c: "big"))
    with pytest.raises(ValueError, match="mode"):
        SelectorGate(MODELS, advisor(lambda c: "big"), mode="nope")


def test_context_gate_uses_pick_or_score_as_context():
    g = SelectorGate(MODELS, advisor(lambda c: "big"), cold_start=1)
    assert g.mode == "context" and g.encode("big").tolist() == [1.0, 1.0] and g.encode("small").tolist() == [1.0, 0.0]
    assert g.encode("small", {"big": 0.7, "small": 0.3}).tolist() == [1.0, 0.7]  # a reported score replaces the one-hot pick
    three = SelectorGate(["l", "m", "s"], CallableSelector(["l", "m", "s"], lambda c: "m"))
    assert three.encode("l").tolist() == [1.0, 1.0, 0.0] and three.encode("m").tolist() == [1.0, 0.0, 1.0] and three.encode("s").tolist() == [1.0, 0.0, 0.0]
    c1, c2 = ctx("p1"), ctx("p2")
    assert [g.select(c1), g.select(c2)] == ["small", "big"] and g.tries == {"big": 1, "small": 1}  # cold start over the models, cheapest first
    g.update(c1, "small", 0.1)
    g.update(c2, "big", 0.9)
    assert g.estimate(c2, "big") > g.estimate(c2, "small") and g.learned() == {"big": "big", "small": "big"} and g.state()["behaviour"] == "forces big"
    scored = ctx("p3", advisor_scores={"big": 0.25, "small": 0.75})
    SelectorGate(MODELS, advisor(lambda c: "small")).select(scored)
    assert scored.metadata["_gate_x"].tolist() == [1.0, 0.25]


@pytest.mark.parametrize("mode", ["context", "choices"])
def test_gate_follows_an_informative_advisor_and_overrides_an_uninformative_one(mode):
    def play(adv, reward, n=600, seed=0):
        rng = random.Random(seed)
        g = SelectorGate(MODELS, advisor(adv), mode=mode)
        last = []
        for i in range(n):
            c = ctx(f"p{i}", hard=rng.random() < 0.5, coin=rng.random())
            m = g.select(c)
            g.update(c, m, reward(c, m))
            last.append((m, c.metadata[ADVICE]))
        return g, last[-200:]

    # the advisor knows which tasks need the big model: following it beats forcing either model (forcing small is worth 0.5, big 0.7, following 0.85)
    def need(c, m):
        return (0.7 if m == "big" else 0.0) if c.metadata["hard"] else (0.7 if m == "big" else 1.0)

    g, last = play(lambda c: "big" if c.metadata["hard"] else "small", need)
    assert sum(m == a for m, a in last) / len(last) > 0.95 and g.state()["behaviour"] == "follows the advisor"
    if mode == "choices":
        assert g.value(FOLLOW) > g.value("big") > g.value("small") and g.value("small") < 0.6  # no credit leaks from followed picks into "force small"

    # the advisor is a coin flip and the big model is simply better: the gate forces it
    g, last = play(lambda c: "big" if c.metadata["coin"] < 0.5 else "small", lambda c, m: 0.8 if m == "big" else 0.3)
    assert sum(m == "big" for m, _ in last) / len(last) > 0.95 and 0.3 < sum(m == a for m, a in last) / len(last) < 0.7  # agreement with the advisor is coincidence
    assert g.state()["behaviour"] == "forces big"


# A small replay fixture in the shape of the paper's pool: three task types whose accuracy gain per extra dollar differs
# by an order of magnitude, and a frozen advisor whose picks carry no information (40% big on every type).
# Per type: P(success) of small / big, cost of small / big in dollars.
POOL = {"sql": (0.30, 0.54, 0.0022, 0.0089), "code": (0.17, 0.57, 0.086, 0.228), "terminal": (0.18, 0.37, 0.101, 0.147)}


def replay(selector, n=3000, a=0.5, scale=0.1, seed=0):
    rng = random.Random(seed)
    total, tail = 0.0, 0
    for i in range(n):
        t = rng.choice(sorted(POOL))
        ps, pb, cs, cb = POOL[t]
        c = ctx(f"p{i}", task_type=t, u=rng.random())
        m = selector.select(c)
        r = float(rng.random() < (pb if m == "big" else ps)) - a * (cb if m == "big" else cs) / scale
        selector.update(c, m, r)
        if i >= n // 3:
            total, tail = total + r, tail + 1
    return total / tail


def type_blind(c):
    return "big" if c.metadata["u"] < 0.4 else "small"


@pytest.mark.parametrize("mode", ["context", "choices"])
def test_replay_per_type_gate_beats_one_shared_gate(mode):
    gains = []
    for seed in range(5):
        per_type = TaskAdaptive(SelectorGate(MODELS, advisor(type_blind), mode=mode))
        shared = SelectorGate(MODELS, advisor(type_blind), mode=mode)
        alone = advisor(type_blind)
        r3, r2, r1 = replay(per_type, seed=seed), replay(shared, seed=seed), replay(alone, seed=seed)
        gains.append((r3 - r2, r3 - r1))
        assert set(per_type.states) == set(POOL)
    mean = [sum(g[j] for g in gains) / len(gains) for j in (0, 1)]
    assert mean[0] > 0.03 and mean[1] > 0.05 and min(g[0] for g in gains) > -0.01  # per type beats one shared state, and the advisor alone
    if mode == "context":
        assert min(g[0] for g in gains) > 0.02  # on every seed
    # what each type's gate learned: the big model where it is nearly free, the small one where it is not, whatever the advisor says
    per_type = TaskAdaptive(SelectorGate(MODELS, advisor(type_blind), mode=mode))
    replay(per_type)
    assert per_type.states["sql"].state()["behaviour"] == "forces big" and per_type.states["code"].state()["behaviour"] == "forces small"
    assert 0.25 < per_type.states["sql"].follow_rate < 0.55  # the gate overrides the advisor; what agreement is left is coincidence, and the gate reports it


def test_task_adaptive_keeps_one_gate_per_type_and_one_advisor():
    calls = []
    adv = advisor(lambda c: calls.append(c.program_id) or "big")
    ta = TaskAdaptive(SelectorGate(MODELS, adv), cold_start=2)
    assert ta.base.cold_start == 2  # the gate explores by itself: the layer hands it the setting ...
    for i in range(12):
        ta.select(ctx(f"p{i}", task_type="a" if i % 2 else "b"))
    assert ta.cold_picks == 0 and len(calls) == 12  # ... and adds no cold start of its own; the advisor is asked once per program
    ga, gb = ta.states["a"], ta.states["b"]
    assert ga is not gb and ga.advisor is adv and gb.advisor is adv and ga.cold_start == 2 and ga.lin is not gb.lin
    assert ga.decisions == gb.decisions == 6 and "follow_rate" in ta.state()["task_types"]["a"]["policy"]


def test_router_and_config_build_the_gate(run):
    from oracle.config import OracleConfig, build

    r = Router(MODELS, selector=SelectorGate(MODELS, advisor(lambda c: "small")), task_typer={"sql": ["Write a SQL query for the orders table."], "code": ["Fix the bug in the repository."]})
    assert isinstance(r.selector, TaskAdaptive) and isinstance(r.selector.base, SelectorGate)
    b = r.bind("p1", prompt="Write a SQL query that counts the orders.")
    assert b.task_type == "sql" and b.model in MODELS and b.context.metadata[ADVICE] == "small"
    r.complete_sync("p1", ProgramOutcome("p1", success=1.0))
    assert r.selector.states["sql"].n_update == 1 and r.state()["selector"]["task_types"]["sql"]["policy"]["advisor"] == "callable"
    blind = Router(MODELS, selector=SelectorGate(MODELS, advisor(lambda c: "small")), task_adaptive=False)
    assert isinstance(blind.selector, SelectorGate)  # one shared gate

    cfg = {"models": [{"name": "big", "url": "http://x/v1"}, {"name": "small", "url": "http://y/v1"}], "scheduler": {"enabled": False},
           "router": {"selector": "gate", "selector_kwargs": {"advisor": "llm", "url": "http://selector/v1", "model": "selector-llm", "objective": "maximise score minus 0.1 x cost_usd."}}}
    o = build(OracleConfig.from_dict(cfg))
    g = o.router.selector.base
    assert isinstance(o.router.selector, TaskAdaptive) and isinstance(g, SelectorGate) and isinstance(g.advisor, LLMSelector) and g.advisor.model == "selector-llm"


# --- the LLM selector -----------------------------------------------------------
def _endpoint(monkeypatch, handler):
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))

    def post(url, **kw):
        kw.pop("timeout", None)
        with httpx.Client(transport=httpx.MockTransport(handler)) as c:
            return c.post(url, **kw)

    monkeypatch.setattr(httpx, "post", post)


def _lp(letter, probs):
    top = [{"token": k, "logprob": math.log(v)} for k, v in probs.items()]
    return {"choices": [{"message": {"role": "assistant", "content": letter + '"}'}, "logprobs": {"content": [{"token": letter, "logprob": math.log(probs[letter]), "top_logprobs": top}, {"token": '"}', "logprob": 0.0, "top_logprobs": []}]}}]}


def test_llm_selector_asks_once_and_reads_pick_and_scores(run, monkeypatch):
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=_lp("A", {"A": 0.8, "B": 0.2}))

    _endpoint(monkeypatch, handler)
    s = LLMSelector(MODELS, "http://selector/v1", "selector-llm", descriptions={"big": "27B, $0.32 / $3.20 per 1M tokens"}, objective="maximise score minus 0.1 x cost_usd.")
    c = ctx(prompt="Fix the failing test in the repository.")
    assert s.select(c) == "big" and c.metadata[SCORES] == pytest.approx({"big": 0.8, "small": 0.2}) and len(seen) == 1
    body = seen[0]
    user = body["messages"][0]["content"]
    assert "A: big - 27B" in user and "B: small" in user and "Objective: maximise score minus 0.1 x cost_usd." in user and "Fix the failing test" in user
    assert body["messages"][-1] == {"role": "assistant", "content": '{"model": "'} and body["logprobs"] and body["continue_final_message"]
    s.update(c, "big", 1.0)  # frozen: feedback changes neither the prompt nor the pick
    assert s.prompt(c) == user and not s.learns
    c2 = ctx(prompt="Write a SQL query.")
    assert run(s.aselect(c2)) == "big" and len(seen) == 2 and s.state()["calls"] == 2 and s.state()["mode"] == "prefix+logprobs+thinking-off"
    with pytest.raises(ValueError, match="url"):
        LLMSelector(MODELS)


def test_llm_selector_adapts_to_the_endpoint_and_falls_back(run, monkeypatch):
    seen = []

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        if "chat_template_kwargs" in body or "continue_final_message" in body:  # a plain OpenAI-style endpoint
            return httpx.Response(400, json={"error": "unknown request field"})
        task = body["messages"][0]["content"]
        if "garbage" in task:
            return httpx.Response(200, json={"choices": [{"message": {"content": "I think it depends."}}]})
        if "down" in task:
            return httpx.Response(503, text="overloaded")
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"model": "A"}' if "hard" in task else "small"}}]})

    _endpoint(monkeypatch, handler)
    s = LLMSelector(MODELS, "http://selector/v1", "selector-llm")
    c = ctx(prompt="a hard task")
    assert s.select(c) == "big" and SCORES not in c.metadata and len(seen) == 3 and s.state()["mode"] == "text"  # dropped the thinking switch, then prefix and log-probabilities
    assert s.select(ctx(prompt="an easy task")) == "small" and len(seen) == 4  # the working mode is remembered; a model name is accepted as well as a letter
    assert s.select(ctx(prompt="garbage")) == "small" and s.fallbacks == 1  # no model named: the cheapest
    assert run(s.aselect(ctx(prompt="down"))) == "small" and s.fallbacks == 2

    g = SelectorGate(MODELS, s, cold_start=0)  # the gate over the LLM: one LLM call per program, also on the async path
    c = ctx(prompt="a hard task")
    n = len(seen)
    assert run(g.aselect(c)) in MODELS and c.metadata[ADVICE] == "big" and len(seen) == n + 1
