"""Routing only: bind programs to models and learn from their outcomes.  No server, no GPUs.

The router assigns every program a task type from its first request and keeps one
policy state of the selector per type (task-adaptive policy learning).  The same
selector with a single policy state runs next to it for comparison.

Run:  python examples/01_router_only.py
"""
import asyncio

from oracle import Router, ProgramOutcome, ReportedVerifier, Reward
from oracle.routing import BiasFeatures
from oracle import sim

MODELS = ["strong", "weak"]  # strongest first

# The synthetic harness reports each program's success itself.  With real agents, plug in the
# two-level verifier (see 05_custom_verifier.py) and no harness-side grading is needed.
verifier = ReportedVerifier()

# A cost-aware reward: accuracy against dollars.  With accuracy alone the strong model wins on
# every task type and there is nothing to adapt to.
reward = Reward(alpha=0.5, cost_ref=0.14)


async def main():
    tasks = sim.make_tasks(2000)

    blind = Router(MODELS, selector="linucb", verifier=verifier, reward=reward, task_adaptive=False, features=BiasFeatures())
    res = await sim.run(blind, tasks, concurrency=16)
    print("linucb, one policy state  :", res.summary())

    router = Router(MODELS, selector="linucb", verifier=verifier, reward=reward)  # task-adaptive by default
    res = await sim.run(router, tasks, concurrency=16)
    print("linucb + task-adaptive    :", res.summary())
    print("task types found          :", router.task_typer.state()["task_types"])
    for t, s in router.selector.state()["task_types"].items():
        print(f"  {t}: tried {s['tries']}")

    # The three calls you would make from your own harness:
    b = router.bind("my-task", "write a SQL query that lists late orders in the sales database")
    print("bound", b.program_id, "-> task type", b.task_type, "| model", b.model, "| verifier", b.verifier)
    t = router.complete("my-task", ProgramOutcome(program_id="my-task", success=1.0, cost=0.004))
    print("reward", round(await t, 3))


asyncio.run(main())
