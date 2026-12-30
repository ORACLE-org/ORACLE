"""Task-adaptive policy learning: one policy state per task type, on top of any selector.

Different kinds of task reward model spending differently: one kind may gain a
lot from the strong model, another almost nothing.  A selector that learns a
single policy over a mixed stream averages these cases away.
:class:`TaskAdaptive` keeps an independent copy of the selector for every task
type.  A new program reads the policy state of its own type, and its delayed
reward updates only that state.

The layer does not replace the model-selection algorithm: it wraps whichever
:class:`~oracle.routing.ModelSelector` is plugged in (the LinUCB bandit,
ACRouter, your own).  :class:`~oracle.routing.Router` applies it by default to
every selector that learns.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Union

from ..types import RoutingContext
from .base import ModelSelector, finite_reward
from .registry import make_selector


class TaskAdaptive(ModelSelector):
    """Wrap ``selector`` so that it learns one policy state per task type.

    Args:
        selector: the base selector, as a registered name or as an unused instance.
            Each task type gets its own copy (``selector.fresh()``).
        models: candidate models; required when ``selector`` is a name.
        cold_start: a new policy state first tries every model this many times
            (least-tried first, ties to the cheapest) before the base selector
            decides.  A greedy or optimistic base policy would otherwise never try
            the expensive model on a type where the cheap one looks good enough.
            Tries are counted when a program is dispatched, so concurrent programs
            spread over the models instead of all waiting for the first verdict.
        **selector_kwargs: constructor arguments when ``selector`` is a name.
    """

    def __init__(self, selector: Union[str, ModelSelector], models: Optional[Sequence[str]] = None, cold_start: int = 3, **selector_kwargs: Any) -> None:
        if isinstance(selector, str):
            if models is None:
                raise ValueError("TaskAdaptive needs the model list when the selector is given by name")
            selector = make_selector(selector, models, **selector_kwargs)
        elif selector_kwargs:
            raise ValueError("selector_kwargs only apply when the selector is given by name")
        if isinstance(selector, TaskAdaptive):
            raise ValueError("the selector is already task-adaptive")
        if selector.n_select or selector.n_update:
            raise ValueError("TaskAdaptive needs an unused selector: it is copied once per task type")
        super().__init__(selector.models if models is None else models)
        if list(selector.models) != self.models:
            raise ValueError(f"the selector's models {selector.models} differ from {self.models}")
        if int(cold_start) < 0:
            raise ValueError("cold_start must be >= 0")
        if getattr(selector, "own_cold_start", False):
            selector.cold_start = int(cold_start)  # the selector explores its own choices (e.g. a SelectorGate): hand it the setting
        self.base = selector
        """The unused template every policy state is copied from."""
        self.name = selector.name
        self.cold_start = int(cold_start)
        self.states: Dict[str, ModelSelector] = {}
        self.tries: Dict[str, List[int]] = {}
        self.cold_picks = 0

    # --- per-type state -----------------------------------------------------
    @staticmethod
    def key(ctx: RoutingContext) -> str:
        return ctx.task_type if ctx.task_type is not None else "_"

    def policy(self, ctx: RoutingContext) -> ModelSelector:
        """The policy state of this program's task type (created on first use)."""
        k = self.key(ctx)
        s = self.states.get(k)
        if s is None:
            s = self.states[k] = self.base.fresh()
            self.tries[k] = [0] * len(self.models)
        return s

    def _cold(self, k: str) -> Optional[str]:
        n = self.tries[k]
        if self.cold_start <= 0 or min(n) >= self.cold_start or getattr(self.base, "own_cold_start", False):
            return None
        low = min(n)
        j = max(i for i, v in enumerate(n) if v == low)  # ties go to the cheapest (last) model
        self.cold_picks += 1
        return self.models[j]

    def _count(self, k: str, model: str) -> str:
        j = self.index.get(model)
        if j is not None:  # an unknown name is left for the router to reject
            self.tries[k][j] += 1
        return model

    # --- contract -----------------------------------------------------------
    def select(self, ctx: RoutingContext) -> str:
        self.n_select += 1
        s, k = self.policy(ctx), self.key(ctx)
        m = self._cold(k)
        return self._count(k, m if m is not None else s.select(ctx))

    async def aselect(self, ctx: RoutingContext) -> str:
        self.n_select += 1
        s, k = self.policy(ctx), self.key(ctx)
        m = self._cold(k)
        return self._count(k, m if m is not None else await s.aselect(ctx))

    def update(self, ctx: RoutingContext, model: str, reward: float) -> None:
        self._check(model)
        r = finite_reward(reward)
        self.policy(ctx).update(ctx, model, r)
        self.n_update += 1

    def estimate(self, ctx: RoutingContext, model: str) -> Optional[float]:
        s = self.states.get(self.key(ctx))
        return None if s is None else s.estimate(ctx, model)

    def state(self) -> Dict[str, Any]:
        out = super().state()
        pulls = [sum(n[j] for n in self.tries.values()) for j in range(len(self.models))]
        types = {}
        for k, s in self.states.items():
            sub = {kk: v for kk, v in s.state().items() if kk not in ("name", "models")}
            types[k] = {"tries": dict(zip(self.models, self.tries[k])), "policy": sub}
        out.update({"task_adaptive": True, "cold_start": self.cold_start, "cold_picks": self.cold_picks, "pulls": dict(zip(self.models, pulls)), "task_types": types})
        return out
