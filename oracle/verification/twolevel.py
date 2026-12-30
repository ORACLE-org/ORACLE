"""The two-level verifier: a task-agnostic feedback source for the router.

A router that learns from outcomes needs a score for every finished program,
and a benchmark's own checker exists only for that benchmark.  The two-level
verifier scores any agentic run without knowing what kind of task it was:

* **Level 1, the runtime rule** (:class:`RuntimeRule`).  A run that hit its time
  or step limit, or ended without producing an output, has failed.  The signals
  are free: no model is called.
* **Level 2, the graded judge** (:class:`GradedLLMJudge`).  Every other run is
  read by an LLM judge, which sees the agent's instructions, the request, a
  record of the work, the final output and how the run ended, and rates how
  likely the task was completed.  The rating is graded (0 to 9, scaled to
  [0, 1]), not a pass/fail verdict, and it is the reward the selector learns from.

Evidence is read from ``ProgramOutcome.payload``:

===============  ================================================================
``request``      the user's request (filled from the program's first request)
``system``       the instructions the agent ran under
``trajectory``   the record of the work: a string, or a list of chat messages
``final``        the final output (also read from ``answer``, ``output``,
                 ``patch`` or ``submission``)
``status``       how the run ended (``"timeout"``, ``"max_steps"``, ... or free text)
``timed_out``    ``true`` if the harness stopped the run at a limit
``steps``        number of agent steps, for the rule's ``max_steps``
``extra``        optional ``{title: text}`` sections shown to the judge
===============  ================================================================

``oracle serve`` fills ``request``, ``system``, ``trajectory`` and ``final``
from the requests it forwarded, so a client only marks the program as done.
"""
from __future__ import annotations

import json
import logging
import math
import re
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..types import ProgramOutcome
from .base import Verifier

logger = logging.getLogger(__name__)

OUTPUT_KEYS: Tuple[str, ...] = ("final", "answer", "output", "patch", "submission")
"""Payload keys that may hold the run's final output, in order of preference."""

FAIL_STATUSES: Tuple[str, ...] = ("timeout", "timed_out", "time_limit", "step_limit", "max_steps", "too_many_errors")
"""``payload["status"]`` values that mean the run was cut off or ended abnormally."""

STATUS_OK = "The agent ended on its own."
STATUS_LIMIT = "The agent hit its time or step limit before it finished."
STATUS_NO_OUTPUT = "The agent ended without producing a final output."

_ANSI = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]|\x1b\][^\x07]*\x07|[\x00-\x08\x0b-\x1f]")


def _text(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    try:
        return json.dumps(v, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(v)


def final_output(payload: Mapping[str, Any], keys: Sequence[str] = OUTPUT_KEYS) -> str:
    """The run's final output: the first non-empty value among ``keys``."""
    for k in keys:
        t = _text(payload.get(k)).strip()
        if t:
            return t
    return ""


def cap(s: Any, n: int) -> str:
    """Keep the head and the tail of a long text (the middle is the least informative part of a record)."""
    s = _text(s)
    if len(s) <= n:
        return s
    h = n // 2
    return s[:h] + "\n...[%d chars omitted]...\n" % (len(s) - 2 * h) + s[-h:]


def _content_text(c: Any) -> str:
    if isinstance(c, list):  # OpenAI content parts
        return "\n".join(_text(p.get("text")) if isinstance(p, dict) and p.get("type") == "text" else ("[%s]" % p.get("type", "part") if isinstance(p, dict) else _text(p)) for p in c)
    return _text(c)


def message_text(m: Mapping[str, Any]) -> str:
    """One chat message as text: its content, then any tool calls as ``name(arguments)``."""
    parts = [_content_text(m.get("content")).strip()]
    for tc in m.get("tool_calls") or []:
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            parts.append("%s(%s)" % (fn.get("name", "tool"), _text(fn.get("arguments"))))
    return "\n".join(p for p in parts if p)


def split_messages(messages: Sequence[Any]) -> Tuple[str, List[str]]:
    """``(system text, steps)`` from a chat transcript; the first user message is the request and is not a step."""
    system, steps, seen_user = "", [], False
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        text = message_text(m)
        if role in ("system", "developer") and not steps and not seen_user:
            system = (system + "\n" + text).strip()
            continue
        if role == "user" and not seen_user:
            seen_user = True
            continue
        if text:
            steps.append("[%s] %s" % (role or "message", text))
    return system, steps


def fit_steps(steps: Sequence[str], budget: int, head: int = 2, step_cap: int = 4000) -> str:
    """Keep the first ``head`` steps and as many of the last steps as fit in ``budget`` characters."""
    steps = [cap(s, step_cap) for s in steps]
    if sum(len(s) for s in steps) <= budget:
        return "\n".join(steps)
    first = list(steps[:head])
    used = sum(len(s) for s in first)
    tail: List[str] = []
    for s in reversed(steps[head:]):
        if used + len(s) > budget:
            break
        tail.append(s)
        used += len(s)
    omitted = len(steps) - len(first) - len(tail)
    return "\n".join(first + ["...[%d intermediate steps omitted]..." % omitted] + tail[::-1])


class RuntimeRule:
    """Level 1: reject a run from runtime signals alone, at no model cost.

    A run fails the rule if it hit its time or step limit, ended abnormally, or
    produced no final output.  In the paper's study every run the rule rejected
    was a true failure, so these runs get score 0 without a judge call.

    Args:
        time_limit_s: the execution budget; a run whose ``wall_time_s`` reaches it timed out.
        max_steps: the step budget, compared with ``payload["steps"]``.
        fail_statuses: ``payload["status"]`` values that mean the run was cut off.
        require_output: reject runs without a final output.
        output_keys: payload keys that may hold the final output.
    """

    def __init__(self, time_limit_s: Optional[float] = None, max_steps: Optional[int] = None, fail_statuses: Sequence[str] = FAIL_STATUSES, require_output: bool = True, output_keys: Sequence[str] = OUTPUT_KEYS) -> None:
        self.time_limit_s, self.max_steps = time_limit_s, max_steps
        self.fail_statuses = tuple(str(s).lower() for s in fail_statuses)
        self.require_output, self.output_keys = require_output, tuple(output_keys)

    def check(self, outcome: ProgramOutcome) -> Optional[str]:
        """``None`` if the run passes to the judge; otherwise the reason it is rejected (``"limit"`` or ``"no_output"``)."""
        p = outcome.payload
        status = str(p.get("status") or "").strip().lower()
        if p.get("timed_out") is True or (status and status in self.fail_statuses):
            return "limit"
        if self.time_limit_s is not None and outcome.wall_time_s is not None and outcome.wall_time_s >= self.time_limit_s:
            return "limit"
        if self.max_steps is not None:
            try:
                if int(p.get("steps") or 0) >= int(self.max_steps):
                    return "limit"
            except (TypeError, ValueError):
                pass
        if self.require_output and not final_output(p, self.output_keys):
            return "no_output"
        return None

    def describe(self) -> Dict[str, Any]:
        return {"time_limit_s": self.time_limit_s, "max_steps": self.max_steps, "require_output": self.require_output}


class GradedLLMJudge(Verifier):
    """Level 2: an OpenAI-compatible model rates how likely the task was completed.

    The judge answers with one digit from 0 to 9.  When the endpoint returns token
    log-probabilities the score is the *expected* digit over them divided by 9, a
    graded value that keeps the judge's uncertainty; otherwise it is the digit it
    wrote divided by 9.  The first request pins the answer slot with an assistant
    prefix (``Score:``) and switches model "thinking" off, which vLLM supports.  An
    endpoint that rejects an option is retried without it, one option at a time:
    first the thinking switch (not every server or tokenizer mode takes chat-template
    arguments, and a judge without a thinking mode does not need it), then the prefix,
    then the log-probabilities.  The combination that works is remembered.

    Args:
        url: OpenAI-compatible base URL (ends with ``/v1``).
        model: the judge model.  Prefer a model from another family than the agents it judges.
        caps: character budgets for the instructions, the request, the record and the final output.
        max_attempts: requests per run before the verification counts as failed.

    A reply that cannot be parsed, or an endpoint that keeps failing, raises: the
    feedback loop counts a failed verification and the selector is not updated.
    """

    SYSTEM = (
        "You are a strict verifier of work done by an AI agent. You receive the instructions the agent "
        "operated under, the user's request, a possibly truncated record of what the agent did, its final "
        "output, and how the run ended. Judge the outcome the way an expert with access to the ground "
        "truth would: the task counts as completed only if the final result is correct and complete. "
        "Partial progress, unverified claims of success, violations of the instructions, wrong or "
        "missing actions, and stopping early all count as not completed."
    )
    QUESTION = (
        "How likely is it that the task was fully and correctly completed? Answer with a single "
        "digit from 0 to 9, where 0 means certainly not completed and 9 means certainly completed."
    )
    PREFIX = "Score:"
    MODES: Tuple[str, ...] = ("prefix+logprobs+thinking-off", "prefix+logprobs", "logprobs", "text")
    _DIGIT = re.compile(r"(?<![\d.])[0-9](?![\d.])")
    _TOO_LONG = ("context", "maximum", "too long", "too many tokens")

    def __init__(self, url: str, model: str, name: str = "judge", api_key: str = "EMPTY", timeout_s: float = 300.0, caps: Tuple[int, int, int, int] = (12000, 6000, 26000, 8000), max_attempts: int = 5) -> None:
        self.name, self.url, self.model, self.api_key, self.timeout_s = name, url.rstrip("/"), model, api_key, timeout_s
        self.caps, self.max_attempts = tuple(caps), int(max_attempts)
        self.mode = 0
        """Index into :attr:`MODES`.  Raised by one each time the endpoint rejects an option."""
        self.calls = 0

    # --- prompt -------------------------------------------------------------
    def render(self, outcome: ProgramOutcome, shrink: float = 1.0) -> str:
        """The evidence shown to the judge; ``shrink`` < 1 cuts the record of the work to that share (for a small context window)."""
        p = outcome.payload
        sys_cap, req_cap, traj_cap, final_cap = self.caps
        traj = p.get("trajectory")
        system = _text(p.get("system"))
        if isinstance(traj, list):
            sys_from_msgs, steps = split_messages(traj)
            system = system or sys_from_msgs
            record = fit_steps(steps, int(min(traj_cap, sum(len(x) for x in steps)) * shrink))
        else:
            traj = _text(traj)
            record = cap(traj, int(min(traj_cap, len(traj)) * shrink))
        status = _text(p.get("status")).strip() or STATUS_OK
        extra = p.get("extra")
        sections = extra.items() if isinstance(extra, dict) else []
        parts = [
            "## Instructions given to the agent\n" + (cap(system, sys_cap) or "(none recorded)"),
            "## User request\n" + (cap(p.get("request") or p.get("task"), req_cap) or "(none recorded)"),
            "## Record of the agent's work\n" + (record or "(none recorded)"),
            *["## %s\n%s" % (t, cap(x, final_cap)) for t, x in sections],
            "## Final output\n" + (cap(final_output(p), final_cap) or "(none)"),
            "## How the run ended\n" + status,
        ]
        return _ANSI.sub("", "\n\n".join(parts))

    def request(self, outcome: ProgramOutcome, shrink: float = 1.0) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": 3,
            "messages": [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": self.render(outcome, shrink) + "\n\n## Question\n" + self.QUESTION}],
        }
        if self.mode <= 2:
            body.update(logprobs=True, top_logprobs=20)
        if self.mode <= 1:
            body["messages"].append({"role": "assistant", "content": self.PREFIX})
            body.update(add_generation_prompt=False, continue_final_message=True)
        if self.mode == 0:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    # --- answer -------------------------------------------------------------
    @classmethod
    def parse(cls, response: Mapping[str, Any]) -> Optional[float]:
        """The score in [0, 1] from a chat-completions response, ``None`` if it holds no rating."""
        try:
            choice = response["choices"][0]
        except (KeyError, IndexError, TypeError):
            return None
        tokens = ((choice.get("logprobs") or {}).get("content") or []) if isinstance(choice, dict) else []
        for t in tokens:  # the first token that is a digit holds the rating (after the prefix the first token may be a space)
            tok = str(t.get("token", "")).strip()
            if len(tok) == 1 and tok in "0123456789":
                w: Dict[int, float] = {}
                for alt in t.get("top_logprobs") or []:
                    s = str(alt.get("token", "")).strip()
                    if len(s) == 1 and s in "0123456789":
                        w[int(s)] = w.get(int(s), 0.0) + math.exp(float(alt.get("logprob", -math.inf)))
                z = sum(w.values())
                if z > 0:
                    return sum(k * v for k, v in w.items()) / z / 9.0
                return int(tok) / 9.0
        text = str(((choice.get("message") or {}).get("content") if isinstance(choice, dict) else "") or "")
        m = cls._DIGIT.search(text)
        return int(m.group()) / 9.0 if m else None

    async def verify(self, outcome: ProgramOutcome) -> float:
        import httpx

        shrink, last = 1.0, "no attempt"
        async with httpx.AsyncClient(timeout=self.timeout_s) as c:
            for _ in range(self.max_attempts):
                self.calls += 1
                try:
                    r = await c.post(f"{self.url}/chat/completions", json=self.request(outcome, shrink), headers={"Authorization": f"Bearer {self.api_key}"})
                except httpx.HTTPError as e:
                    last = f"{type(e).__name__}: {e}"
                    continue
                if r.status_code == 400:
                    msg = r.text[:300]
                    last = f"HTTP 400 {msg}"
                    if any(k in msg.lower() for k in self._TOO_LONG):
                        shrink *= 0.6  # the evidence does not fit the judge's context window
                    elif self.mode < len(self.MODES) - 1:
                        self.mode += 1  # the endpoint does not take one of the options: drop the next one
                    continue
                if r.status_code != 200:
                    last = f"HTTP {r.status_code} {r.text[:200]}"
                    continue
                score = self.parse(r.json())
                if score is not None:
                    return score
                last = "the judge's reply holds no rating"
        raise RuntimeError(f"judge {self.name!r} gave no score for program {outcome.program_id}: {last}")

    def describe(self) -> Dict[str, Any]:
        return {"name": self.name, "type": type(self).__name__, "model": self.model, "calls": self.calls, "mode": self.MODES[self.mode]}


class TwoLevelVerifier(Verifier):
    """Runtime rule first, graded judge second: the router's task-agnostic feedback source.

    Args:
        judge: level 2, any :class:`Verifier` (a :class:`GradedLLMJudge` by default; see :meth:`with_llm_judge`).
        rule: level 1; the default :class:`RuntimeRule` when omitted.
        prefer_reported: when the harness reports its own score (``outcome.success``,
            e.g. from a benchmark's checker), use it instead of rule and judge.
    """

    def __init__(self, judge: Verifier, rule: Optional[RuntimeRule] = None, name: str = "two_level", prefer_reported: bool = True) -> None:
        self.name, self.judge, self.rule, self.prefer_reported = name, judge, rule or RuntimeRule(), prefer_reported
        self.stats: Dict[str, Any] = {"reported": 0, "rule_rejected": {"limit": 0, "no_output": 0}, "judged": 0, "judge_score_sum": 0.0}
        self._warned = False

    @classmethod
    def with_llm_judge(cls, url: str, model: str, name: str = "two_level", api_key: str = "EMPTY", time_limit_s: Optional[float] = None, max_steps: Optional[int] = None, prefer_reported: bool = True, **judge_kwargs: Any) -> "TwoLevelVerifier":
        """The paper's configuration: :class:`RuntimeRule`, then a :class:`GradedLLMJudge` at ``url``."""
        return cls(GradedLLMJudge(url, model, name=f"{name}.judge", api_key=api_key, **judge_kwargs), RuntimeRule(time_limit_s=time_limit_s, max_steps=max_steps), name=name, prefer_reported=prefer_reported)

    async def verify(self, outcome: ProgramOutcome) -> float:
        if self.prefer_reported and outcome.success is not None:
            self.stats["reported"] += 1
            return float(outcome.success)
        reason = self.rule.check(outcome)
        if reason is not None:
            self.stats["rule_rejected"][reason] = self.stats["rule_rejected"].get(reason, 0) + 1
            p = outcome.payload
            if reason == "no_output" and not self._warned and not p.get("trajectory"):
                self._warned = True
                logger.warning("two-level verifier %r: program %s carries no evidence (no final output, no trajectory) and is scored 0. Report `final` / `trajectory` in the outcome's payload, or send the program's requests through the ORACLE proxy.", self.name, outcome.program_id)
            return 0.0
        score = float(await self.judge.verify(outcome))
        self.stats["judged"] += 1
        self.stats["judge_score_sum"] += score if math.isfinite(score) else 0.0
        return score

    def describe(self) -> Dict[str, Any]:
        s = self.stats
        return {"name": self.name, "type": type(self).__name__, "reported": s["reported"], "rule_rejected": dict(s["rule_rejected"]), "judged": s["judged"], "mean_judge_score": round(s["judge_score_sum"] / s["judged"], 3) if s["judged"] else None, "rule": self.rule.describe(), "judge": self.judge.describe()}
