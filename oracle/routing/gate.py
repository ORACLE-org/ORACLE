"""Task-adaptive learning over a frozen selector: follow it, or force a model.

Some selectors cannot hold feedback.  An LLM that picks the model has no state
but its prompt, and what a prompt says about past outcomes is advice it may
ignore; a pre-trained classifier has no feedback input at all.  The
:class:`SelectorGate` leaves such a selector (the *advisor*) frozen and learns
around it.  For every program it asks the advisor once and then makes the final
choice itself from the delayed rewards, so the choice is made under the cost
weight of the reward.  The gate is a selector that learns, so the router keeps
one gate per task type through the usual task-adaptive path
(:mod:`oracle.routing.adaptive`): on a type where the advisor's picks pay, the
gate follows them; on a type where one model does better, the gate forces it.

Two ways to use the advisor's output:

``mode="context"``
    The pick (or, when the advisor reports scores, its score) is the context of
    a LinUCB reward model per candidate model: "what does model m earn on tasks
    for which the advisor said a".  Every outcome updates the estimate for the
    advice it was observed under, so nothing is mixed across advice values.
    The resulting policy follows the advisor where its advice separates the
    rewards, forces a model where it does not, and can also do neither.
``mode="choices"``
    A bandit over the choices ``follow`` and ``force <model>``.  Each outcome is
    credited only to the choice that was played.  (Crediting ``force m`` with
    outcomes observed while following a pick of ``m`` would be biased: those
    tasks were chosen by the advisor.)
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from ..types import RoutingContext
from .bandit import LinUCB
from .base import ModelSelector, finite_reward
from .registry import make_selector, register_selector

FOLLOW = "follow"
ADVICE = "advisor_pick"
"""``ctx.metadata`` key under which the gate stores the advisor's pick for the program."""
SCORES = "advisor_scores"
"""``ctx.metadata`` key under which an advisor may report ``{model: score}`` for the program."""
_X, _CHOICE = "_gate_x", "_gate_choice"


@register_selector("gate")
class SelectorGate(ModelSelector):
    """Learn, from delayed rewards, when to follow a frozen advisor selector and when to force a model.

    Args:
        models: candidate models, strongest (most expensive) first.
        advisor: the frozen selector, as an instance or a registered name
            (``"llm"``, ``"routellm"``, ``"callable"``, ...).  It is asked once per
            program and never receives feedback.
        mode: ``"context"`` or ``"choices"`` (see the module text).
        use_scores: in context mode, use the advisor's scores as the context when it reports them (else its pick).
        alpha_ucb: exploration weight.
        cold_start: tries before the learned rule decides: per model in context
            mode, per choice in choices mode (least tried first, ties to the
            cheapest).  Tries are counted when a program is dispatched.
        **advisor_kwargs: constructor arguments when ``advisor`` is a name.

    Give the gate to a :class:`~oracle.routing.Router` and it learns one gate per
    task type; with ``task_adaptive=False`` it is a single gate for all tasks.
    """

    own_cold_start = True
    """The gate asks the advisor on every program and explores by itself, so the task-adaptive layer adds no cold start of its own."""

    def __init__(self, models: Sequence[str], advisor: Union[str, ModelSelector] = "fixed", mode: str = "context", use_scores: bool = True,
                 alpha_ucb: float = 0.6, cold_start: int = 3, **advisor_kwargs: Any) -> None:
        super().__init__(models)
        if isinstance(advisor, str):
            advisor = make_selector(advisor, self.models, **advisor_kwargs)
        elif advisor_kwargs:
            raise ValueError("advisor_kwargs only apply when the advisor is given by name")
        if isinstance(advisor, SelectorGate):
            raise ValueError("the advisor is already a gate")
        unknown = [m for m in advisor.models if m not in self.index]
        if unknown:
            raise ValueError(f"the advisor picks among {advisor.models}; {unknown} are not in the gate's models {self.models}")
        if mode not in ("context", "choices"):
            raise ValueError(f"unknown gate mode {mode!r}; expected 'context' or 'choices'")
        if int(cold_start) < 0 or float(alpha_ucb) < 0:
            raise ValueError("cold_start and alpha_ucb must be >= 0")
        self.advisor, self.mode, self.use_scores = advisor, mode, bool(use_scores)
        self.alpha_ucb, self.cold_start = float(alpha_ucb), int(cold_start)
        k = len(self.models)
        self.lin = LinUCB(self.models, dim=k, alpha_ucb=self.alpha_ucb)
        """Context mode: one reward model per candidate model on [1, advice]."""
        self.choices: List[str] = [self.models[-1], FOLLOW] + self.models[-2::-1]
        """Choices mode, in tie-break order: force the cheapest model, follow, then the stronger models."""
        self.n = {c: 0 for c in self.choices}
        self.sum = {c: 0.0 for c in self.choices}
        self.tries = {c: 0 for c in (self.choices if mode == "choices" else self.models)}
        self.decisions = 0
        self.followed = 0

    # --- the advisor's output -------------------------------------------------
    def encode(self, pick: str, scores: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Context of the reward models: ``[1, a_1, ..., a_{K-1}]`` with ``a`` the advisor's scores, or the one-hot of its pick."""
        k = len(self.models)
        x = np.zeros(k)
        x[0] = 1.0
        if scores is not None and self.use_scores:
            for j, m in enumerate(self.models[:-1]):
                v = float(scores.get(m, 0.0))
                x[1 + j] = v if math.isfinite(v) else 0.0
        elif self.index[pick] < k - 1:
            x[1 + self.index[pick]] = 1.0
        return x

    def _advice(self, ctx: RoutingContext, pick: Any) -> str:
        pick = pick if pick in self.index else self.models[-1]  # an advisor that names no known model counts as picking the cheapest
        ctx.metadata[ADVICE] = pick
        scores = ctx.metadata.get(SCORES)
        ctx.metadata[_X] = self.encode(pick, scores if isinstance(scores, dict) else None)
        return pick

    def _inner(self, ctx: RoutingContext) -> RoutingContext:
        return RoutingContext(program_id=ctx.program_id, prompt=ctx.prompt, features=ctx.metadata.get(_X), task_type=ctx.task_type)

    # --- the decision -------------------------------------------------------
    def value(self, choice: str) -> float:
        """Choices mode: mean reward of a choice (ridge estimate with a unit prior)."""
        return self.sum[choice] / (1.0 + self.n[choice])

    def _least_tried(self) -> Optional[str]:
        if self.cold_start <= 0 or min(self.tries.values()) >= self.cold_start:
            return None
        order = self.choices if self.mode == "choices" else self.models[::-1]  # ties go to the cheapest
        return min(order, key=lambda c: self.tries[c])

    def _choose(self, ctx: RoutingContext, advice: str) -> str:
        cold = self._least_tried()
        if self.mode == "choices":
            choice = cold
            if choice is None:
                best = -math.inf
                for c in self.choices:
                    v = self.value(c) + self.alpha_ucb / math.sqrt(1.0 + self.n[c])
                    if v > best:
                        best, choice = v, c
            self.tries[choice] += 1
            ctx.metadata[_CHOICE] = choice
            model = advice if choice == FOLLOW else choice
        else:
            model = cold if cold is not None else self.lin.select(self._inner(ctx))
            self.tries[model] += 1
        self.decisions += 1
        self.followed += int(model == advice)
        return model

    # --- contract -----------------------------------------------------------
    def select(self, ctx: RoutingContext) -> str:
        self.n_select += 1
        return self._choose(ctx, self._advice(ctx, self.advisor.select(ctx)))

    async def aselect(self, ctx: RoutingContext) -> str:
        self.n_select += 1
        return self._choose(ctx, self._advice(ctx, await self.advisor.aselect(ctx)))

    def update(self, ctx: RoutingContext, model: str, reward: float) -> None:
        self._check(model)
        r = finite_reward(reward)
        if self.mode == "choices":
            c = ctx.metadata.get(_CHOICE)
            if c is None:  # not dispatched by this gate (e.g. a forced model): it is evidence for forcing that model
                c = model
            if (ctx.metadata.get(ADVICE) if c == FOLLOW else c) == model:
                self.n[c] += 1
                self.sum[c] += r
        elif ctx.metadata.get(_X) is not None:
            self.lin.update(self._inner(ctx), model, r)
        self.n_update += 1

    def estimate(self, ctx: RoutingContext, model: str) -> Optional[float]:
        if self.mode == "choices":
            return self.value(model) if self.n.get(model) else None
        return self.lin.estimate(self._inner(ctx), model) if ctx.metadata.get(_X) is not None else None

    def fresh(self) -> "SelectorGate":
        """A gate with empty statistics that shares this gate's advisor (one advisor, one gate per task type)."""
        return type(self)(self.models, self.advisor, mode=self.mode, use_scores=self.use_scores, alpha_ucb=self.alpha_ucb, cold_start=self.cold_start)

    @property
    def follow_rate(self) -> Optional[float]:
        """Share of decisions that ran the model the advisor picked, whether by following it or by choosing that model anyway."""
        return self.followed / self.decisions if self.decisions else None

    def learned(self) -> Dict[str, str]:
        """What the gate currently does for each possible pick of the advisor: ``{advisor's pick: model the gate runs}`` (greedy, no exploration bonus)."""
        out = {}
        for a in self.models:
            if self.mode == "choices":
                c = max(self.choices, key=self.value)
                out[a] = a if c == FOLLOW else c
            else:
                x = self.encode(a)
                out[a] = self.models[int(np.argmax([float(self.lin._theta(j) @ x) for j in range(len(self.models))]))]
        return out

    def state(self) -> Dict[str, Any]:
        out = super().state()
        learned = self.learned()
        runs = set(learned.values())
        summary = "follows the advisor" if all(a == m for a, m in learned.items()) else (f"forces {next(iter(runs))}" if len(runs) == 1 else "mixed")
        out.update({"advisor": self.advisor.name, "mode": self.mode, "follow_rate": None if self.follow_rate is None else round(self.follow_rate, 3), "learned": learned, "behaviour": summary if self.n_update else "no feedback yet"})
        if self.mode == "choices":
            out["choices"] = {("force " + c if c != FOLLOW else c): {"n": self.n[c], "mean_reward": round(self.value(c), 4)} for c in self.choices}
        return out
