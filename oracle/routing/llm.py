"""An LLM as the model selector: one call per program, no feedback in its prompt.

:class:`LLMSelector` asks an OpenAI-compatible chat model which model should
run a task.  It is a frozen selector (``learns = False``): its prompt holds the
candidate models, an optional objective and the task, and nothing about past
outcomes.  Use it on its own as a baseline, or as the advisor of a
:class:`~oracle.routing.SelectorGate`, which does the learning around it.

When the endpoint returns token log-probabilities the selector also reports a
score per model (the probability of each model's letter at the answer slot) in
``ctx.metadata["advisor_scores"]``.
"""
from __future__ import annotations

import logging
import math
import re
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from ..types import RoutingContext
from .base import ModelSelector
from .gate import SCORES
from .registry import register_selector

logger = logging.getLogger(__name__)
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@register_selector("llm")
class LLMSelector(ModelSelector):
    """Ask an LLM to pick the model for a task.

    Args:
        models: candidate models, strongest (most expensive) first.
        url: OpenAI-compatible base URL of the selector LLM (ends with ``/v1``).
        model: the selector LLM's served name.
        descriptions: ``{model: one line shown to the LLM}`` (size, price, strengths).
        objective: optional objective line, e.g. ``"maximise score minus 0.1 x cost_usd."``.
        max_chars: only the first ``max_chars`` characters of the task are shown.

    The first request pins the answer slot with an assistant prefix and asks for
    log-probabilities; an endpoint that rejects an option is retried without it
    (first the thinking switch, then prefix and log-probabilities together).  If
    the call fails or the reply names no model, the cheapest model is returned
    and ``fallbacks`` is counted.
    """

    learns = False
    MODES: Tuple[str, ...] = ("prefix+logprobs+thinking-off", "prefix+logprobs", "text")
    PREFIX = '{"model": "'

    def __init__(self, models: Sequence[str], url: str = "", model: str = "", descriptions: Optional[Mapping[str, str]] = None, objective: Optional[str] = None,
                 api_key: str = "EMPTY", timeout_s: float = 60.0, max_chars: int = 1200) -> None:
        super().__init__(models)
        if len(self.models) > len(_LETTERS):
            raise ValueError("too many models for single-letter answers")
        if not url or not model:
            raise ValueError("LLMSelector needs the selector LLM's `url` and `model`")
        self.url, self.model, self.api_key, self.timeout_s = url.rstrip("/"), model, api_key, float(timeout_s)
        self.descriptions, self.objective, self.max_chars = dict(descriptions or {}), objective, int(max_chars)
        self.letter = {m: _LETTERS[i] for i, m in enumerate(self.models)}
        self.by_letter = {v: k for k, v in self.letter.items()}
        self.mode = 0
        self.calls = 0
        self.fallbacks = 0

    # --- prompt and answer --------------------------------------------------
    def prompt(self, ctx: RoutingContext) -> str:
        """The whole prompt.  It depends on the task only: no outcome of an earlier program is in it."""
        lines = [f"  {self.letter[m]}: {m}" + (f" - {self.descriptions[m]}" if self.descriptions.get(m) else "") for m in self.models]
        return ("You are a model router. Choose exactly one model to run the task below.\n\nAvailable models (cheapest last):\n" + "\n".join(lines)
                + (f"\n\nObjective: {self.objective}" if self.objective else "") + f"\n\nTask:\n{(ctx.prompt or '')[: self.max_chars]}\n\n"
                + 'Answer with JSON only: {"model": "<one of ' + "/".join(self.letter[m] for m in self.models) + '>"}')

    def request(self, ctx: RoutingContext) -> Dict[str, Any]:
        body: Dict[str, Any] = {"model": self.model, "temperature": 0.0, "max_tokens": 12, "messages": [{"role": "user", "content": self.prompt(ctx)}]}
        if self.mode <= 1:
            body["messages"].append({"role": "assistant", "content": self.PREFIX})
            body.update(max_tokens=3, logprobs=True, top_logprobs=20, add_generation_prompt=False, continue_final_message=True)
        if self.mode == 0:
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def parse(self, response: Mapping[str, Any]) -> Tuple[Optional[str], Optional[Dict[str, float]]]:
        """``(model, scores)`` from a chat-completions response; ``(None, None)`` if it names no model."""
        try:
            choice = response["choices"][0]
        except (KeyError, IndexError, TypeError):
            return None, None
        for t in ((choice.get("logprobs") or {}).get("content") or []) if isinstance(choice, dict) else []:
            tok = str(t.get("token", "")).strip().strip('"')
            if tok in self.by_letter:  # the answer slot: read the probability of every model's letter
                w: Dict[str, float] = {}
                for alt in t.get("top_logprobs") or []:
                    a = str(alt.get("token", "")).strip().strip('"')
                    if a in self.by_letter:
                        w[self.by_letter[a]] = w.get(self.by_letter[a], 0.0) + math.exp(float(alt.get("logprob", -math.inf)))
                z = sum(w.values())
                return self.by_letter[tok], ({m: w.get(m, 0.0) / z for m in self.models} if z > 0 else None)
        text = str(((choice.get("message") or {}).get("content") if isinstance(choice, dict) else "") or "").strip()
        m = re.search(r'"model"\s*:\s*"?\s*([A-Za-z0-9_.:/\-]+)', text) or re.match(r'"?\s*([A-Za-z0-9_.:/\-]+)', text)
        name = m.group(1) if m else ""
        if name in self.index:
            return name, None
        return self.by_letter.get(name.upper()[:1]) if len(name) == 1 else None, None

    def _done(self, ctx: RoutingContext, pick: Optional[str], scores: Optional[Dict[str, float]], err: str) -> str:
        self.n_select += 1
        if scores:
            ctx.metadata[SCORES] = scores
        if pick is None:
            self.fallbacks += 1
            if self.fallbacks == 1:
                logger.warning("LLM selector %r gave no pick (%s); using the cheapest model %r. Further failures are only counted.", self.model, err, self.models[-1])
            return self.models[-1]
        return pick

    def _step(self, status: int, text: str) -> bool:
        """After a failed attempt: ``True`` if another request mode is worth trying."""
        if status == 400 and self.mode < len(self.MODES) - 1:
            self.mode += 1
            return True
        return False

    # --- contract -----------------------------------------------------------
    def select(self, ctx: RoutingContext) -> str:
        import httpx

        err = "no attempt"
        for _ in range(len(self.MODES)):
            self.calls += 1
            try:
                r = httpx.post(f"{self.url}/chat/completions", json=self.request(ctx), headers={"Authorization": f"Bearer {self.api_key}"}, timeout=self.timeout_s)
            except httpx.HTTPError as e:
                err = f"{type(e).__name__}: {e}"
                break
            if r.status_code == 200:
                pick, scores = self.parse(r.json())
                return self._done(ctx, pick, scores, "the reply names no model")
            err = f"HTTP {r.status_code} {r.text[:200]}"
            if not self._step(r.status_code, r.text):
                break
        return self._done(ctx, None, None, err)

    async def aselect(self, ctx: RoutingContext) -> str:
        import httpx

        err = "no attempt"
        async with httpx.AsyncClient(timeout=self.timeout_s) as c:
            for _ in range(len(self.MODES)):
                self.calls += 1
                try:
                    r = await c.post(f"{self.url}/chat/completions", json=self.request(ctx), headers={"Authorization": f"Bearer {self.api_key}"})
                except httpx.HTTPError as e:
                    err = f"{type(e).__name__}: {e}"
                    break
                if r.status_code == 200:
                    pick, scores = self.parse(r.json())
                    return self._done(ctx, pick, scores, "the reply names no model")
                err = f"HTTP {r.status_code} {r.text[:200]}"
                if not self._step(r.status_code, r.text):
                    break
        return self._done(ctx, None, None, err)

    def update(self, ctx: RoutingContext, model: str, reward: float) -> None:
        self.n_update += 1  # frozen: feedback never reaches the LLM

    def state(self) -> Dict[str, Any]:
        out = super().state()
        out.update({"llm": self.model, "calls": self.calls, "fallbacks": self.fallbacks, "mode": self.MODES[self.mode]})
        return out
