"""Post verified task outcomes to vLLM Semantic Router's Router Learning.

Router Learning picks a model per decision from outcome counts.  Something has to grade a
finished task and report it to ``POST /api/v1/observability/outcomes``.  :class:`OutcomeReporter`
does that with an ORACLE verifier: it scores a finished task, turns the score into one of the
router's verdicts and posts it once, linked to the replay record of the task's first request
(response header ``x-vsr-replay-id``).

    from oracle import ProgramOutcome, TwoLevelVerifier
    from oracle.integrations.semantic_router import OutcomeReporter

    verifier = TwoLevelVerifier.with_llm_judge("http://localhost:8003/v1", "judge", time_limit_s=900)
    reporter = OutcomeReporter("http://localhost:8080", verifier, threshold=0.5)
    post = await reporter.report(ProgramOutcome("task-1", payload={"request": ..., "trajectory": ..., "final": ...}), replay_id)

**From score to verdict.**  The router counts each outcome as one, whatever its ``score``, so a
graded score has to become a verdict:

* score >= ``threshold``: ``good_fit``;
* score < ``threshold``, which includes every run the runtime rule rejects: ``underpowered``.

The other two verdicts are never sent.  ``overprovisioned`` says that a cheaper model would have
been enough, which one run of one model cannot show.  ``failed`` lowers a model's reliability
and not its quality, and the router sees backend errors itself.

Choose ``threshold`` on graded runs of your own; judges differ in how they use the scale.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any, Deque, Dict, Mapping, Optional

from ..types import ProgramOutcome
from ..verification.base import Verifier
from ..verification.twolevel import TwoLevelVerifier

logger = logging.getLogger(__name__)

OUTCOMES_PATH = "/api/v1/observability/outcomes"
MAX_KEY_CHARS = 256
"""Longest ``Idempotency-Key`` the router accepts."""


@dataclass(frozen=True)
class OutcomePost:
    """What became of one finished task."""

    status: str
    """``posted``, ``duplicate`` (the router already had it), ``no_verdict`` (the verifier gave no
    score, nothing was sent), ``rejected`` (the router refused it) or ``unreachable``."""
    key: str
    verdict: Optional[str] = None
    score: Optional[float] = None
    http_status: Optional[int] = None
    attempts: int = 0
    detail: str = ""

    @property
    def recorded(self) -> bool:
        return self.status in ("posted", "duplicate")


class OutcomeReporter:
    """Verify finished tasks and post one outcome each.

    Args:
        url: base URL of the router's management API.
        verifier: scores a finished task in [0, 1], usually a :class:`TwoLevelVerifier`.
        threshold: a score at or above it is ``good_fit``, below it ``underpowered``.
        token: management bearer token, when the API requires one.
        max_per_minute: the router accepts 60 outcomes a minute per principal; the reporter waits rather than exceed it.
        max_attempts: requests per outcome before it is given up as ``unreachable``.
        backoff_s: wait before the second attempt after an error or a timeout, doubled each time.
        window_s: length of the rate window, also the wait after a 429 without ``Retry-After``.
        remember: how many finished tasks are remembered, so that reporting one again does not verify or post it again.
    """

    def __init__(self, url: str, verifier: Verifier, threshold: float = 0.5, token: Optional[str] = None, max_per_minute: int = 60, timeout_s: float = 10.0, max_attempts: int = 5, backoff_s: float = 1.0, window_s: float = 60.0, key_prefix: str = "oracle", remember: int = 10000) -> None:
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        if max_per_minute < 1 or max_attempts < 1:
            raise ValueError("max_per_minute and max_attempts must be at least 1")
        self.url, self.verifier, self.threshold, self.token = url.rstrip("/") + OUTCOMES_PATH, verifier, float(threshold), token
        self.max_per_minute, self.timeout_s, self.max_attempts = int(max_per_minute), timeout_s, int(max_attempts)
        self.backoff_s, self.window_s, self.key_prefix, self.remember = backoff_s, window_s, key_prefix, int(remember)
        self._answered: Deque[float] = deque()
        """When the requests of the current window were answered (or given up)."""
        self._in_flight = 0
        self._tasks: "OrderedDict[str, asyncio.Future[OutcomePost]]" = OrderedDict()

    # --- verdict ------------------------------------------------------------
    def verdict(self, score: float) -> str:
        return "good_fit" if score >= self.threshold else "underpowered"

    def key(self, program_id: str, replay_id: str) -> str:
        """The ``Idempotency-Key``: the same for every attempt and every report of one finished task."""
        key = f"{self.key_prefix}:{program_id}:{replay_id}"
        if len(key) <= MAX_KEY_CHARS and key.isascii() and key.isprintable():
            return key
        return f"{self.key_prefix[:64].encode('ascii', 'replace').decode()}:sha256:{hashlib.sha256(key.encode()).hexdigest()}"

    def _reason(self, outcome: ProgramOutcome) -> str:
        v = self.verifier
        if not isinstance(v, TwoLevelVerifier):
            return "verifier"
        if v.prefer_reported and outcome.success is not None:
            return "reported_by_harness"
        rejected = v.rule.check(outcome)
        return f"runtime_rule_{rejected}" if rejected else "llm_judge"

    # --- report -------------------------------------------------------------
    async def report(self, outcome: ProgramOutcome, replay_id: str, model: Optional[str] = None, metadata: Optional[Mapping[str, str]] = None) -> OutcomePost:
        """Verify ``outcome`` and post it. ``replay_id`` names the task's first request, ``model`` the model that served the task."""
        if not replay_id:
            raise ValueError("replay_id is required: read the x-vsr-replay-id header of the task's first response")
        key = self.key(outcome.program_id, replay_id)
        known = self._tasks.get(key)
        if known is not None:
            return await asyncio.shield(known)
        task = asyncio.ensure_future(self._report(key, outcome, replay_id, model, metadata))
        self._tasks[key] = task
        while len(self._tasks) > self.remember:
            self._tasks.popitem(last=False)
        try:
            post = await asyncio.shield(task)
        except BaseException:
            if task.done():
                self._tasks.pop(key, None)
            raise
        if not post.recorded:
            self._tasks.pop(key, None)  # a later report of the same task may try again, under the same key
        return post

    async def _report(self, key: str, outcome: ProgramOutcome, replay_id: str, model: Optional[str], metadata: Optional[Mapping[str, str]]) -> OutcomePost:
        try:
            score = float(await self.verifier.verify(outcome))
        except Exception as e:
            logger.warning("no verdict for program %s, nothing posted: %s", outcome.program_id, e)
            return OutcomePost("no_verdict", key, detail=f"{type(e).__name__}: {e}")
        if not math.isfinite(score):
            logger.warning("no verdict for program %s, nothing posted: score %s", outcome.program_id, score)
            return OutcomePost("no_verdict", key, detail=f"score {score}")
        score = min(max(score, 0.0), 1.0)
        body: Dict[str, Any] = {"replay_id": replay_id, "target": "model", "verdict": self.verdict(score), "score": round(score, 4), "reason": self._reason(outcome)}
        if model:
            body["target_ref"] = model
        if metadata:
            body["metadata"] = {str(k): str(v) for k, v in metadata.items()}
        return await self._post(key, body)

    async def _take_slot(self) -> None:
        """Wait until one more request fits the window. A request counts from its start until ``window_s`` after its answer:
        the router stamps it somewhere in between, so counting from the start alone could overrun the router's window."""
        while True:
            now = time.monotonic()
            while self._answered and now - self._answered[0] >= self.window_s:
                self._answered.popleft()
            if self._in_flight + len(self._answered) < self.max_per_minute:
                self._in_flight += 1
                return
            left = self.window_s - (now - self._answered[0]) if self._answered else self.window_s
            await asyncio.sleep(min(left + 0.001, 0.05) if self._in_flight else left + 0.001)

    def _free_slot(self) -> None:
        self._in_flight -= 1
        self._answered.append(time.monotonic())

    async def _post(self, key: str, body: Dict[str, Any]) -> OutcomePost:
        import httpx

        r: Optional[httpx.Response]
        headers = {"Idempotency-Key": key}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        verdict, score, status, detail = body["verdict"], body["score"], None, ""
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(1, self.max_attempts + 1):
                await self._take_slot()
                wait, r = self.backoff_s * 2 ** (attempt - 1), None
                try:
                    r = await client.post(self.url, json=body, headers=headers)
                except httpx.HTTPError as e:
                    status, detail = None, f"{type(e).__name__}: {e}"
                finally:
                    self._free_slot()
                if r is not None:
                    status, detail = r.status_code, r.text[:300]
                    if status == 200:
                        return OutcomePost("duplicate" if _json(r).get("duplicate") else "posted", key, verdict, score, status, attempt)
                    if status == 429:
                        wait = _retry_after(r.headers.get("retry-after"), self.window_s)
                    elif status < 500:  # a bad request, an unknown replay id or another model's task: a retry cannot help
                        logger.warning("the router refused the outcome of %s: HTTP %d %s", key, status, detail)
                        return OutcomePost("rejected", key, verdict, score, status, attempt, detail)
                if attempt < self.max_attempts:
                    await asyncio.sleep(wait)
        logger.warning("outcome of %s not delivered after %d attempts: %s", key, self.max_attempts, detail)
        return OutcomePost("unreachable", key, verdict, score, status, self.max_attempts, detail)


def _json(response: Any) -> Dict[str, Any]:
    try:
        data = response.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def _retry_after(value: Optional[str], default: float) -> float:
    try:
        return max(0.0, float(value)) if value is not None else default
    except ValueError:  # an HTTP date
        return default
