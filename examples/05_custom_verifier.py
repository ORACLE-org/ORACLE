"""Verifiers: anything that scores a finished program, run off the critical path.

Part 1 is ORACLE's default feedback source, the task-agnostic two-level verifier: a free
runtime rule, then a graded LLM judge.  Part 2 plugs in task-specific checkers instead
and picks one per program.

Run:  python examples/05_custom_verifier.py
"""
import asyncio

from oracle import Router, ProgramOutcome, TwoLevelVerifier, RuntimeRule
from oracle.verification import CallableVerifier, CommandVerifier, PrototypeVerifierSelector


# --- 1. the two-level verifier ------------------------------------------------------------
# With a judge model behind an OpenAI-compatible endpoint this is one line:
#     verifier = TwoLevelVerifier.with_llm_judge("http://localhost:8003/v1", "judge", time_limit_s=900)
# To stay offline, this example uses a stand-in for level 2: any Verifier (or function) works.
async def stand_in_judge(outcome: ProgramOutcome) -> float:
    """Pretend to rate the run from 0 to 9 (a real judge reads request, trajectory and final output)."""
    return 8 / 9 if "tests pass" in outcome.payload.get("final", "") else 2 / 9


two_level = TwoLevelVerifier(CallableVerifier("judge", stand_in_judge), RuntimeRule(time_limit_s=900))


async def part1():
    router = Router(["strong", "weak"], "ucb", verifier=two_level)
    runs = {
        "a": dict(payload={"final": "Patched parser.py; all 14 tests pass."}),                   # judged: high rating
        "b": dict(payload={"final": "I could not find the bug."}),                               # judged: low rating
        "c": dict(payload={"final": "Patched parser.py; all 14 tests pass."}, wall_time_s=900),  # hit the time limit: rule, no judge call
        "d": dict(payload={}),                                                                   # no output: rule, no judge call
    }
    for pid, fields in runs.items():
        router.bind(pid, "Fix the failing test in src/parser.py")
        print(f"  run {pid}: reward {await router.complete(pid, ProgramOutcome(program_id=pid, **fields)):.2f}")
    d = two_level.describe()
    print("  rule rejected", d["rule_rejected"], "| judged", d["judged"], "| mean judge score", d["mean_judge_score"])


# --- 2. task-specific verifiers, one chosen per program -------------------------------------
async def check_state(outcome: ProgramOutcome) -> float:
    """A state checker: compare the environment's final state to the expected one."""
    await asyncio.sleep(0.01)  # pretend to query the environment
    return 1.0 if outcome.payload.get("final_state") == outcome.payload.get("expected_state") else 0.0


verifiers = {
    # patch verifier: run the tests; exit code 0 -> 1.0
    "tests": CommandVerifier("tests", "python3 -c 'import sys; sys.exit(0 if {expect_pass} else 1)'"),
    "state": CallableVerifier("state", check_state),
}
vsel = PrototypeVerifierSelector(
    {"swe": ["fix the failing test in the repo", "patch the bug so pytest passes"], "booking": ["book a flight for the user", "update the hotel reservation"]},
    verifier_of={"swe": "tests", "booking": "state"},
)


async def part2():
    router = Router(["strong", "weak"], "ucb", verifiers=verifiers, verifier_selector=vsel)  # the selector's classes are the task types here
    b1 = router.bind("t1", "please fix the failing test in repo foo")
    b2 = router.bind("t2", "book a flight to Paris for next week")
    print(f"  t1 -> type {b1.task_type}, verified by {b1.verifier} | t2 -> type {b2.task_type}, verified by {b2.verifier}")
    r1 = router.complete("t1", ProgramOutcome(program_id="t1", cost=0.1, payload={"expect_pass": True}))
    r2 = router.complete("t2", ProgramOutcome(program_id="t2", cost=0.02, payload={"final_state": "booked", "expected_state": "booked"}))
    print("  rewards:", await r1, await r2)


async def main():
    print("two-level verifier (runtime rule -> graded judge):")
    await part1()
    print("task-specific verifiers:")
    await part2()


asyncio.run(main())
