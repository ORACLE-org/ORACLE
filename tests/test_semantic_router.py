"""The vLLM Semantic Router adapter: one verified outcome per finished task, against a local stand-in for the outcomes API."""
import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from oracle import ProgramOutcome
from oracle.integrations.semantic_router import MAX_KEY_CHARS, OUTCOMES_PATH, OutcomeReporter
from oracle.verification import CallableVerifier, TwoLevelVerifier


class FakeRouter:
    """Checks what the router checks: the key, the required fields, the verdict, the rate; and answers a repeated key as a duplicate."""

    def __init__(self, limit=60, window_s=60.0, script=()):
        self.limit, self.window_s, self.script = limit, window_s, list(script)
        self.requests, self.recorded, self.hits, self.lock = [], {}, [], threading.Lock()
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    code, reply, headers, delay = fake.answer(self.path, self.headers, body)
                time.sleep(delay)
                data = json.dumps(reply).encode()
                try:
                    self.send_response(code)
                    for k, v in headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except OSError:  # the client timed out
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, path, headers, body):
        key, now = headers.get("Idempotency-Key"), time.monotonic()
        self.requests.append({"path": path, "key": key, "auth": headers.get("Authorization"), "body": body})
        step = self.script.pop(0) if self.script else {}
        if "status" in step:
            return step["status"], {"error": {"code": "SCRIPTED"}}, step.get("headers", {}), 0
        self.hits = [t for t in self.hits if now - t < self.window_s]
        if not key or len(key) > MAX_KEY_CHARS or not {"replay_id", "target", "verdict"} <= body.keys() or body["verdict"] not in ("good_fit", "underpowered", "overprovisioned", "failed"):
            return 400, {"error": {"code": "INVALID_OUTCOME"}}, {}, 0
        if len(self.hits) >= self.limit:
            return 429, {"error": {"code": "RATE_LIMITED"}}, {}, 0
        self.hits.append(now)
        duplicate = key in self.recorded
        self.recorded.setdefault(key, body)
        return 200, {"success": True, "updated": 0 if duplicate else 1, "recorded": not duplicate, "duplicate": duplicate}, {}, step.get("delay", 0)


@pytest.fixture
def router():
    made = []

    def make(**kw):
        made.append(FakeRouter(**kw))
        return made[-1]

    yield make
    for f in made:
        f.server.shutdown()
        f.server.server_close()


def two_level(score, calls=None):
    def judge(outcome):
        if calls is not None:
            calls.append(outcome.program_id)
        if isinstance(score, Exception):
            raise score
        return score

    return TwoLevelVerifier(CallableVerifier("judge", judge))


def done(pid="task-1", **payload):
    return ProgramOutcome(pid, payload={"final": "patch applied", **payload})


def test_one_post_per_finished_task(run, router):
    fake, calls = router(), []
    rep = OutcomeReporter(fake.url + "/", two_level(0.8, calls), threshold=0.6, token="secret")

    async def go():
        first = await asyncio.gather(*(rep.report(done(), "replay-1", model="strong", metadata={"attempt": 1}) for _ in range(3)))  # reported three times at once
        return first + [await rep.report(done(), "replay-1", model="strong")]

    posts = run(go())
    assert {p.status for p in posts} == {"posted"} and posts[0].recorded and posts[0].http_status == 200
    assert len(fake.requests) == 1 and calls == ["task-1"]  # verified once, posted once
    sent = fake.requests[0]
    assert sent["path"] == OUTCOMES_PATH and sent["auth"] == "Bearer secret" and sent["key"] == "oracle:task-1:replay-1"
    assert sent["body"] == {"replay_id": "replay-1", "target": "model", "target_ref": "strong", "verdict": "good_fit", "score": 0.8, "reason": "llm_judge", "metadata": {"attempt": "1"}}


def test_score_becomes_a_verdict_at_the_threshold(run, router):
    fake, calls = router(), []

    async def go():
        for i, score in enumerate((0.0, 0.59, 0.6, 1.0)):
            await OutcomeReporter(fake.url, two_level(score), threshold=0.6).report(done(f"t{i}"), "r")
        rep = OutcomeReporter(fake.url, two_level(1.0, calls), threshold=0.6)
        await rep.report(done("cut", timed_out=True), "r")
        await rep.report(ProgramOutcome("empty", payload={"trajectory": "worked"}), "r")
        await rep.report(ProgramOutcome("graded", success=0.0, payload={"final": "x"}), "r")

    run(go())
    assert [r["body"]["verdict"] for r in fake.requests] == ["underpowered", "underpowered", "good_fit", "good_fit", "underpowered", "underpowered", "underpowered"]
    assert [r["body"]["reason"] for r in fake.requests[-3:]] == ["runtime_rule_limit", "runtime_rule_no_output", "reported_by_harness"]
    assert calls == []  # the rule and the harness decided; the judge was not asked


def test_no_verdict_no_post(run, router):
    fake = router()

    async def go():
        broken = OutcomeReporter(fake.url, two_level(RuntimeError("judge down")))
        return [await broken.report(done(), "r"), await OutcomeReporter(fake.url, two_level(float("nan"))).report(done(), "r")]

    posts = run(go())
    assert [p.status for p in posts] == ["no_verdict", "no_verdict"] and "judge down" in posts[0].detail
    assert fake.requests == [] and not posts[0].recorded


def test_key_is_stable_across_retries_and_bounded(run, router):
    fake = router(script=[{"status": 503}, {"status": 500}])
    rep = OutcomeReporter(fake.url, two_level(1.0), backoff_s=0.01)
    post = run(rep.report(done(), "r"))
    assert post.status == "posted" and post.attempts == 3
    assert len({r["key"] for r in fake.requests}) == 1 and len({json.dumps(r["body"], sort_keys=True) for r in fake.requests}) == 1

    long = rep.key("x" * 500, "r")
    assert len(long) <= MAX_KEY_CHARS and long == rep.key("x" * 500, "r") != rep.key("x" * 501, "r")
    assert rep.key("tâche\n1", "r").isascii() and rep.key("tâche\n1", "r").isprintable()  # safe as a header value
    assert len(OutcomeReporter(fake.url, two_level(1.0), key_prefix="p" * 400).key("t", "r")) <= MAX_KEY_CHARS


def test_timeout_is_retried_and_counted_once(run, router):
    fake = router(script=[{"delay": 0.5}])  # recorded, but the answer comes too late
    post = run(OutcomeReporter(fake.url, two_level(1.0), timeout_s=0.1, backoff_s=0.01).report(done(), "r"))
    assert post.status == "duplicate" and post.recorded and post.attempts == 2
    assert len(fake.requests) == 2 and len(fake.recorded) == 1


def test_refused_outcomes_are_not_retried(run, router):
    fake = router(script=[{"status": 400}, {"status": 404}, {"status": 409}, {}])
    rep = OutcomeReporter(fake.url, two_level(1.0), backoff_s=0.01)

    async def go():
        return [await rep.report(done(), "r") for _ in range(4)]

    posts = run(go())
    assert [(p.status, p.http_status, p.attempts) for p in posts] == [("rejected", 400, 1), ("rejected", 404, 1), ("rejected", 409, 1), ("posted", 200, 1)]  # a refused task can be reported again


def test_429_waits_for_retry_after_or_a_full_window(run, router):
    fake = router(script=[{"status": 429, "headers": {"Retry-After": "0.05"}}, {"status": 429}])
    t = time.monotonic()
    post = run(OutcomeReporter(fake.url, two_level(1.0), backoff_s=0.0, window_s=0.3).report(done(), "r"))
    assert post.status == "posted" and post.attempts == 3 and time.monotonic() - t >= 0.35


def test_stays_within_the_rate_limit(run, router):
    fake = router(limit=5, window_s=0.4)
    rep = OutcomeReporter(fake.url, two_level(1.0), max_per_minute=5, window_s=0.45, max_attempts=1)

    async def go():
        return await asyncio.gather(*(rep.report(done(f"t{i}"), f"r{i}") for i in range(12)))

    t = time.monotonic()
    posts = run(go())
    assert {p.status for p in posts} == {"posted"} and len(fake.recorded) == 12  # no 429 was provoked
    assert time.monotonic() - t >= 0.9


def test_unreachable_router_gives_up(run, router):
    fake = router(script=[{"status": 503}] * 3)
    post = run(OutcomeReporter(fake.url, two_level(1.0), max_attempts=3, backoff_s=0.0).report(done(), "r"))
    assert post.status == "unreachable" and post.http_status == 503 and len(fake.requests) == 3
    dead = OutcomeReporter("http://127.0.0.1:9", two_level(1.0), max_attempts=2, backoff_s=0.0)
    post = run(dead.report(done(), "r"))
    assert post.status == "unreachable" and post.http_status is None and post.attempts == 2


def test_arguments_are_checked(run):
    with pytest.raises(ValueError):
        OutcomeReporter("http://x", two_level(1.0), threshold=0.0)
    with pytest.raises(ValueError):
        run(OutcomeReporter("http://x", two_level(1.0)).report(done(), ""))
