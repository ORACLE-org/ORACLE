"""Task-adaptive policy learning: task types, one policy state per type, cold start, and the router wiring."""
import numpy as np
import pytest

from oracle import ProgramOutcome, Reward, Router, RoutingContext, sim
from oracle.routing import (ACRouterSelector, BiasFeatures, CallableTaskTyper, HashingFeatures, LinUCB, MetadataTaskTyper, OnlineTaskTyper, PrototypeTaskTyper,
                            SingleTaskType, TaskAdaptive, TypeUCB, load_exemplars, make_task_typer)
from oracle.verification import PrototypeVerifierSelector, ReportedVerifier


def ctx(task_type=None, prompt="x"):
    return RoutingContext(program_id="p", prompt=prompt, features=np.ones(1), task_type=task_type)


# --- task types ---------------------------------------------------------------
EXEMPLARS = {
    "sql": ["Write a SQL query that returns the ten customers with the highest total order value.", "Which SQL query lists every table row whose price is above the average price?"],
    "code": ["Fix the failing unit test in the repository and open a pull request with the patch.", "The function raises a TypeError in the repository; find the bug and patch the code."],
}


def test_prototype_typer_assigns_the_nearest_prototype():
    t = PrototypeTaskTyper(EXEMPLARS)
    assert t.assign(RoutingContext("p", "Write a SQL query that counts the orders of each customer.")) == "sql"
    c = RoutingContext("q", "There is a bug in the repository: the unit test fails. Patch the code.")
    assert t.assign(c) == "code" and set(c.metadata["task_type_similarities"]) == {"sql", "code"}  # Eq. 2: argmax of the similarity to each prototype
    sims = t.similarities("Write a SQL query for the orders table.")
    assert sims["sql"] > sims["code"] and all(-1.0001 <= v <= 1.0001 for v in sims.values())
    assert t.assign(RoutingContext("e", "")) == "unknown"  # an empty request matches no prototype
    assert t.state() == {"type": "prototypes", "exemplars": {"sql": 2, "code": 2}, "min_sim": None, "task_types": {"sql": 1, "code": 1, "unknown": 1}}


def test_prototype_typer_adds_types_and_can_abstain():
    t = PrototypeTaskTyper({"sql": EXEMPLARS["sql"]}, min_sim=0.2)
    booking = "Book a flight from Atlanta to Paris for the customer and confirm the seat."
    assert t.assign(RoutingContext("p", booking)) == "unknown"  # far from the only prototype
    t.add_task_type("booking", ["Book a flight for the customer.", "Change the customer's flight and confirm the new seat."])  # a new type needs only its exemplars
    assert t.assign(RoutingContext("p", booking)) == "booking" and t.task_types == ["sql", "booking"]
    before = t.similarities(booking)["booking"]
    t.add_task_type("booking", [booking])  # more exemplars refine an existing prototype
    assert t.similarities(booking)["booking"] > before and len(t.exemplars["booking"]) == 3
    with pytest.raises(ValueError, match="exemplar"):
        PrototypeTaskTyper({})
    with pytest.raises(ValueError, match="exemplar"):
        t.add_task_type("empty", [])


def test_router_and_config_take_exemplars(tmp_path):
    import json

    from oracle.config import OracleConfig, build

    r = Router(["strong", "weak"], "ucb", task_typer=EXEMPLARS, cold_start=0)  # a mapping of exemplars = the nearest-prototype rule
    assert isinstance(r.task_typer, PrototypeTaskTyper)
    b = r.bind("p1", prompt="Write a SQL query that returns the newest order of each customer.")
    assert b.task_type == "sql" and r.state()["task_typer"]["type"] == "prototypes"
    r.complete_sync("p1", ProgramOutcome("p1", success=1.0))
    assert set(r.selector.states) == {"sql"}  # the outcome updated the policy state of the program's own type

    f = tmp_path / "exemplars.json"
    f.write_text(json.dumps(EXEMPLARS))
    assert load_exemplars(str(f)) == EXEMPLARS and isinstance(make_task_typer("prototypes", exemplars=str(f)), PrototypeTaskTyper)
    models = [{"name": "s", "url": "http://x/v1"}, {"name": "w", "url": "http://y/v1"}]
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_type_exemplars": EXEMPLARS, "task_type_min_sim": 0.1}}))
    assert isinstance(o.router.task_typer, PrototypeTaskTyper) and o.router.task_typer.min_sim == 0.1 and o.router.task_typer.task_types == ["sql", "code"]
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_types": "prototypes", "task_type_exemplars": str(f)}}))
    assert isinstance(o.router.task_typer, PrototypeTaskTyper)
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_types": "online", "task_type_exemplars": EXEMPLARS}}))
    assert isinstance(o.router.task_typer, OnlineTaskTyper)  # an explicit choice wins over the exemplars
    with pytest.raises(ValueError, match="task_type_exemplars"):
        build(OracleConfig.from_dict({"models": models, "router": {"task_types": "prototypes"}}))
    cfg = tmp_path / "oracle.yaml"  # an exemplars file named relative to the config is found from any working directory
    cfg.write_text("models: [{name: s, url: 'http://x/v1'}, {name: w, url: 'http://y/v1'}]\nscheduler: {enabled: false}\nrouter: {task_type_exemplars: exemplars.json}\n")
    assert OracleConfig.load(str(cfg)).router.task_type_exemplars == str(f) and isinstance(build(OracleConfig.load(str(cfg))).router.task_typer, PrototypeTaskTyper)
    with pytest.raises(ValueError, match="exemplars"):
        make_task_typer("prototypes")


def test_online_typer_separates_directions_and_reuses_types():
    t = OnlineTaskTyper()
    a, b, c = np.eye(3)
    assert [t.assign_embedding(e) for e in (a, b, c)] == [0, 1, 2]  # three unrelated requests found three types
    assert [t.assign_embedding(e) for e in (a, b, c, a)] == [0, 1, 2, 0]  # and later ones rejoin them
    near_a = (a + 0.2 * b) / np.linalg.norm(a + 0.2 * b)
    assert t.assign_embedding(near_a) == 0
    assert t.state()["task_types"] == {"type-0": 4, "type-1": 2, "type-2": 2} and t.state()["programs"] == 8


def test_online_typer_edge_cases():
    t = OnlineTaskTyper()
    same = [t.assign(RoutingContext("p", "book a flight to Paris")) for _ in range(4)]
    assert same == ["type-0"] * 4  # identical requests never split into several types
    assert t.assign(RoutingContext("p", "")) == "unknown"  # an empty request carries no signal and founds no type
    assert t.state()["task_types"] == {"type-0": 4, "unknown": 1}


def test_online_typer_keeps_a_distinct_family_apart():
    t = OnlineTaskTyper()
    members = {}
    for task in sim.make_tasks(600, seed=0):
        members.setdefault(t.assign(RoutingContext(task.program_id, task.prompt)), set()).add(task.family)
    sql_types = [fams for fams in members.values() if "sql" in fams]
    assert sql_types and all(fams == {"sql"} for fams in sql_types)  # SQL requests never share a type with the other families
    assert 2 <= len(members) <= 16


def test_other_typers():
    assert SingleTaskType().assign(ctx()) == "all"
    m = MetadataTaskTyper("kind", default="misc")
    assert m.assign(RoutingContext("p", metadata={"kind": "swe"})) == "swe" and m.assign(RoutingContext("p")) == "misc"
    assert CallableTaskTyper(lambda c: "long" if len(c.prompt) > 3 else "short").assign(ctx(prompt="hello")) == "long"
    assert isinstance(make_task_typer("online"), OnlineTaskTyper) and isinstance(make_task_typer("single"), SingleTaskType)
    with pytest.raises(ValueError):
        make_task_typer("nope")


# --- one policy state per type --------------------------------------------------
def test_each_task_type_learns_its_own_policy():
    sel = TaskAdaptive("ucb", ["strong", "weak"], cold_start=3)
    good = {"sql": "strong", "chat": "weak"}
    for _ in range(150):
        for t in good:
            m = sel.select(ctx(t))
            sel.update(ctx(t), m, 1.0 if m == good[t] else 0.0)
    assert set(sel.states) == {"sql", "chat"} and sel.n_update == 300 and sel.name == "ucb"
    assert sel.estimate(ctx("sql"), "strong") > sel.estimate(ctx("sql"), "weak")
    assert sel.estimate(ctx("chat"), "weak") > sel.estimate(ctx("chat"), "strong")
    assert sel.estimate(ctx("never seen"), "strong") is None  # no state, so DISC does not divert on it
    blind = TypeUCB(["strong", "weak"], contextual=False)  # one state for both types cannot hold both preferences
    for _ in range(150):
        for t in good:
            m = blind.select(ctx(t))
            blind.update(ctx(t), m, 1.0 if m == good[t] else 0.0)
    assert all(blind.estimate(ctx("sql"), m) == blind.estimate(ctx("chat"), m) for m in ("strong", "weak"))
    s = sel.state()
    assert s["task_adaptive"] and set(s["task_types"]) == {"sql", "chat"} and sum(s["pulls"].values()) == 300


def test_cold_start_tries_every_model_before_the_policy_decides():
    picks = []
    sel = TaskAdaptive(LinUCB(["strong", "mid", "weak"], dim=1, alpha_ucb=0.0), cold_start=2)
    for _ in range(6):
        picks.append(sel.select(ctx("a")))
    assert picks == ["weak", "mid", "strong", "weak", "mid", "strong"]  # least tried first, ties to the cheapest
    assert sel.cold_picks == 6 and sel.tries["a"] == [2, 2, 2]
    sel.select(ctx("a"))
    assert sel.cold_picks == 6  # the type's own policy decides from here on
    assert sel.select(ctx("b")) == "weak" and sel.cold_picks == 7  # a new type starts its own cold start
    no_cold = TaskAdaptive("fixed", ["strong", "weak"], cold_start=0)
    assert no_cold.select(ctx("a")) == "strong" and no_cold.cold_picks == 0


def test_task_adaptive_argument_checks():
    used = LinUCB(["a", "b"], dim=1)
    used.select(ctx())
    with pytest.raises(ValueError, match="unused"):
        TaskAdaptive(used)
    with pytest.raises(ValueError):
        TaskAdaptive("linucb")  # a name needs the model list
    with pytest.raises(ValueError):
        TaskAdaptive(TaskAdaptive("ucb", ["a", "b"]))
    with pytest.raises(ValueError):
        TaskAdaptive("ucb", ["a", "b"]).update(ctx("t"), "a", float("nan"))
    with pytest.raises(KeyError):
        TaskAdaptive("ucb", ["a", "b"]).update(ctx("t"), "zzz", 1.0)


def test_acrouter_policy_states_share_the_embedder_not_the_memory():
    base = ACRouterSelector(["strong", "weak"], k=5, min_sim=0.1, explore=0.0)
    sel = TaskAdaptive(base, cold_start=0)
    for _ in range(4):
        sel.update(ctx("a", "book a flight to Rome"), "weak", 1.0)
        sel.update(ctx("a", "book a flight to Rome"), "strong", 0.0)
    assert sel.states["a"].embedder is base.embedder and len(sel.states["a"]._mem) == 8 and not base._mem
    assert sel.select(ctx("a", "book a flight to Paris")) == "weak"
    assert sel.select(ctx("b", "book a flight to Paris")) == "strong"  # another type has an empty memory
    assert len(sel.states["b"]._mem) == 0


# --- router wiring --------------------------------------------------------------
def test_router_applies_the_layer_to_selectors_that_learn():
    r = Router(["strong", "weak"], "linucb")
    assert r.task_adaptive and isinstance(r.selector, TaskAdaptive) and r.selector.name == "linucb"
    assert isinstance(r.features, BiasFeatures) and isinstance(r.task_typer, OnlineTaskTyper)
    b = r.bind("p1", "fix the failing test in repo foo")
    assert b.task_type == "type-0" and b.to_dict()["task_type"] == "type-0" and b.context.metadata["task_type"] == "type-0"
    assert r.state()["task_adaptive"] and r.state()["task_typer"]["task_types"] == {"type-0": 1}

    fixed = Router(["strong", "weak"], "fixed")
    assert not fixed.task_adaptive and not isinstance(fixed.selector, TaskAdaptive)
    assert [fixed.bind(f"p{i}", "anything").model for i in range(8)] == ["strong"] * 8  # no cold start on a policy that does not learn

    blind = Router(["strong", "weak"], "linucb", task_adaptive=False)
    assert isinstance(blind.selector, LinUCB) and isinstance(blind.features, HashingFeatures) and isinstance(blind.task_typer, SingleTaskType)

    own = Router(["strong", "weak"], LinUCB(["strong", "weak"], dim=64))  # an instance keeps the feature size it was built for
    assert own.task_adaptive and own.bind("p", "hello").model in ("strong", "weak")


def test_task_types_come_from_the_verifier_selector_when_one_is_given():
    r = Router(["strong", "weak"], "ucb", verifiers={f: ReportedVerifier(f) for f in sim.FAMILIES}, verifier_selector=PrototypeVerifierSelector(sim.exemplars()))
    b = r.bind("p", "fix the failing test in repo x")
    assert (b.task_type, b.verifier) == ("swe", "swe")
    assert r.bind("q", "write a SQL query that returns the top customers by revenue in the sales database").task_type == "sql"


def test_feedback_reaches_only_the_programs_task_type(run):
    async def go():
        r = Router(["strong", "weak"], "ucb", verifier=ReportedVerifier(), task_typer=MetadataTaskTyper("kind"))
        r.bind("p1", "x", {"kind": "sql"})
        r.bind("p2", "x", {"kind": "chat"})
        assert await r.complete("p1", ProgramOutcome("p1", success=1.0)) == 1.0
        assert r.selector.states["sql"].n_update == 1 and r.selector.states["chat"].n_update == 0
        assert r.feedback.history[-1]["task_type"] == "sql"

    run(go())


def test_per_type_policies_split_a_mixed_stream_by_what_spending_buys(run):
    async def go():
        # with a cost-aware reward the strong model pays on sql and not on tau2 (see oracle.sim.FAMILIES)
        r = Router(["strong", "weak"], "linucb", selector_kwargs={"alpha_ucb": 0.6}, verifier=ReportedVerifier(), reward=Reward(0.5, 0.14), task_typer=MetadataTaskTyper("family"))
        await sim.run(r, sim.make_tasks(2000, seed=3), concurrency=8, seed=3)
        est = lambda t, m: r.selector.estimate(ctx(t), m)  # noqa: E731
        assert est("sql", "strong") > est("sql", "weak") and est("tau2", "weak") > est("tau2", "strong")
        tries = r.selector.state()["task_types"]
        assert tries["sql"]["tries"]["strong"] > tries["sql"]["tries"]["weak"] and tries["tau2"]["tries"]["weak"] > tries["tau2"]["tries"]["strong"]

    run(go())


def test_config_task_adaptive_options():
    from oracle.config import OracleConfig, build

    models = [{"name": "s", "url": "http://x/v1"}, {"name": "w", "url": "http://y/v1"}]
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}}))
    assert o.router.task_adaptive and isinstance(o.router.task_typer, OnlineTaskTyper) and isinstance(o.router.features, BiasFeatures) and o.router.selector.cold_start == 3
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_types": "metadata", "task_type_key": "kind", "cold_start": 1, "task_type_tau": 0.2}}))
    assert isinstance(o.router.task_typer, MetadataTaskTyper) and o.router.task_typer.key == "kind" and o.router.selector.cold_start == 1
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_adaptive": False, "feature_dim": 32}}))
    assert not o.router.task_adaptive and isinstance(o.router.selector, LinUCB) and o.router.features.dim == 32
    o = build(OracleConfig.from_dict({"models": models, "scheduler": {"enabled": False}, "router": {"task_types": "online", "task_type_tau": 0.3, "features": "hashing"}}))
    assert o.router.task_typer.tau == 0.3 and o.router.features.dim == 64 and o.router.selector.base.d == 64
    with pytest.raises(ValueError, match="task_types"):
        build(OracleConfig.from_dict({"models": models, "router": {"task_types": "nope"}}))
