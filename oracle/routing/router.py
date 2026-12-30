"""The router: lookup table + task-adaptive policy learning + delayed feedback.

This is the "routing mechanism alone" entry point.  It knows nothing about
GPUs or KV caches; pair it with :class:`oracle.scheduling.DISC` through
:class:`oracle.Oracle` when you also want admission control.

For every new program the router

1. assigns a task type from the initial request (:mod:`oracle.routing.task_types`),
2. lets the model selector's policy state *for that type* pick the model
   (:mod:`oracle.routing.adaptive`; any selector can be plugged in),
3. records the binding ``ID -> (task type, model)`` in the lookup table
   (the routing abstraction ``R = <ID, P, T, M>``), and
4. on completion releases the program at once, scores the run off the
   critical path and feeds the delayed reward back to that type's policy state.

Typical use, with the task-agnostic two-level verifier as the feedback source::

    router = Router(models=["qwen3.6-27b", "qwen3.5-9b"], selector="linucb",
                    verifier=TwoLevelVerifier.with_llm_judge("http://localhost:8003/v1", "devstral-small-2"))
    b = router.bind("task-17", prompt=first_user_message)   # -> b.task_type, b.model
    ... run the agent on b.model ...
    router.complete("task-17", ProgramOutcome(program_id="task-17", cost=0.12, payload={"final": answer, ...}))

``verifier`` / ``verifiers`` take :class:`~oracle.verification.Verifier`
instances or plain ``fn(outcome) -> score`` callables (wrapped in a
``CallableVerifier``).  With several task-specific verifiers, pass a
``verifier_selector`` that picks one per program.
"""
from __future__ import annotations

import asyncio
import time
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

from ..types import Binding, ProgramOutcome, RoutingContext
from ..verification.base import CallableVerifier, Verifier
from ..verification.feedback import FeedbackLoop
from ..verification.selector import FixedVerifierSelector, VerifierSelector
from .adaptive import TaskAdaptive
from .base import ModelSelector
from .features import BiasFeatures, FeatureExtractor, HashingFeatures
from .registry import available_selectors, make_selector
from .reward import Reward
from .task_types import MetadataTaskTyper, PrototypeTaskTyper, SingleTaskType, TaskTyper, load_exemplars, make_task_typer


def _as_verifiers(verifiers: Optional[Mapping[str, Union[Verifier, Callable[[ProgramOutcome], Any]]]]) -> Dict[str, Verifier]:
    out: Dict[str, Verifier] = {}
    for name, v in (verifiers or {}).items():
        if isinstance(v, Verifier):
            out[name] = v
        elif callable(v):
            out[name] = CallableVerifier(name, v)
        else:
            raise TypeError(f"verifier {name!r} must be a Verifier or a callable, got {type(v).__name__}")
    return out


class Router:
    """Args:
        models: candidate models, strongest (most expensive) first.
        selector: the model selector, by registered name or as an instance.
        selector_kwargs: constructor arguments when ``selector`` is a name.
        verifier: the feedback source for every program (e.g. a :class:`~oracle.verification.TwoLevelVerifier`).
        verifiers: ``{name: verifier}`` when different programs need different verifiers.
        verifier_selector: picks the verifier per program; defaults to the first (or only) verifier.
        features: feature extractor for contextual selectors.  Default: a constant
            feature under task-adaptive learning (the task type is the context),
            hashed bag-of-words otherwise.
        reward: the reward of Eq. 3 (accuracy against cost).
        task_adaptive: keep one policy state per task type.  ``None`` (default)
            turns it on for every selector that learns; ``False`` gives the
            task-blind selector; ``True`` forces it.
        task_typer: how task types are assigned.  ``{task type: [exemplar request, ...]}``
            gives the paper's nearest-prototype rule (:class:`~oracle.routing.PrototypeTaskTyper`);
            also a :class:`~oracle.routing.TaskTyper`, ``"online"``, ``"single"``, or ``None``
            for the default: the classes of ``verifier_selector`` when one is given, else
            types formed online from the request embedding (no exemplars needed).
        cold_start: tries per model before a new policy state decides for itself.
    """

    def __init__(
        self,
        models: Sequence[str],
        selector: Union[str, ModelSelector] = "linucb",
        selector_kwargs: Optional[Dict[str, Any]] = None,
        verifiers: Optional[Mapping[str, Union[Verifier, Callable[[ProgramOutcome], Any]]]] = None,
        verifier_selector: Optional[VerifierSelector] = None,
        features: Optional[FeatureExtractor] = None,
        reward: Optional[Reward] = None,
        max_verify_concurrency: int = 8,
        verifier: Optional[Union[Verifier, Callable[[ProgramOutcome], Any]]] = None,
        task_adaptive: Optional[bool] = None,
        task_typer: Optional[Union[str, TaskTyper, Mapping[str, Sequence[str]]]] = None,
        cold_start: int = 3,
    ) -> None:
        self.models = list(models)
        if not self.models:
            raise ValueError("Router needs at least one model")
        if len(set(self.models)) != len(self.models):
            raise ValueError(f"duplicate model names: {self.models}")
        by_name = isinstance(selector, str)
        if by_name:
            reg = available_selectors()
            if selector not in reg:
                raise KeyError(f"unknown selector {selector!r}; available: {sorted(reg)}")
            learns = bool(getattr(reg[selector], "learns", True))
        else:
            learns = bool(getattr(selector, "learns", True)) and not isinstance(selector, TaskAdaptive)
        self.task_adaptive = learns if task_adaptive is None else bool(task_adaptive)
        if isinstance(selector, TaskAdaptive):
            self.task_adaptive = True
        if features is None:  # a selector instance was built for its own feature size: keep the previous default for it
            features = BiasFeatures() if (self.task_adaptive and by_name) else HashingFeatures(dim=64)
        self.features = features
        if by_name:
            kw = dict(selector_kwargs or {})
            if selector in ("linucb", "lints"):
                kw.setdefault("dim", self.features.dim)
            selector = make_selector(selector, self.models, **kw)
        if self.task_adaptive and not isinstance(selector, TaskAdaptive):
            selector = TaskAdaptive(selector, cold_start=cold_start)
        self.selector: ModelSelector = selector
        if verifier is not None:
            name = getattr(verifier, "name", None) or "verifier"
            verifiers = {name: verifier, **dict(verifiers or {})}
        self.verifiers = _as_verifiers(verifiers)
        if verifier_selector is None:
            verifier_selector = FixedVerifierSelector(next(iter(self.verifiers)) if self.verifiers else "reported")
        self.verifier_selector = verifier_selector
        if isinstance(task_typer, TaskTyper):
            typer = task_typer
        elif isinstance(task_typer, Mapping):
            typer = PrototypeTaskTyper(load_exemplars(task_typer))
        elif isinstance(task_typer, str):
            typer = make_task_typer(task_typer)
        else:
            typer = self._default_typer(online=self.task_adaptive)
        self.task_typer: TaskTyper = typer
        self.reward = reward or Reward()
        self.feedback = FeedbackLoop(self.selector, self.verifiers, self.reward, max_concurrency=max_verify_concurrency)
        self.table: Dict[str, Binding] = {}
        self.finished: Dict[str, Binding] = {}
        self.max_finished = 1000

    def _default_typer(self, online: bool) -> TaskTyper:
        """Known classes when a verifier selector provides them; otherwise online types (or one type for a task-blind router)."""
        if not isinstance(self.verifier_selector, FixedVerifierSelector):
            return MetadataTaskTyper("verifier_class")
        if online:
            return make_task_typer("online")
        return SingleTaskType(self.verifier_selector.task_type)

    # --- lookup table -------------------------------------------------------
    def context(self, program_id: str, prompt: str = "", metadata: Optional[Dict[str, Any]] = None) -> RoutingContext:
        """Build the routing context: verifier, task type, then features (which may use the task type)."""
        ctx = RoutingContext(program_id=program_id, prompt=prompt, metadata=dict(metadata or {}))
        verifier_class, verifier = self.verifier_selector.select(ctx)
        ctx.metadata["verifier_class"] = verifier_class
        ctx.metadata["verifier"] = verifier
        ctx.task_type = self.task_typer.assign(ctx)
        ctx.metadata["task_type"] = ctx.task_type
        ctx.features = self.features(prompt, ctx.metadata)
        return ctx

    def _known(self, model: Any, who: str) -> str:
        if model not in self.models:
            raise ValueError(f"{who} chose {model!r}, which is not one of the router's models {self.models}")
        return model

    def propose(self, ctx: RoutingContext) -> str:
        """Ask the model selector for a model without recording a binding."""
        return self._known(self.selector.select(ctx), f"selector {self.selector.name!r}")

    async def apropose(self, ctx: RoutingContext) -> str:
        """Async :meth:`propose`: lets selectors that do I/O (``aselect``) run without blocking the event loop."""
        return self._known(await self.selector.aselect(ctx), f"selector {self.selector.name!r}")

    def bind(self, program_id: str, prompt: str = "", metadata: Optional[Dict[str, Any]] = None, model: Optional[str] = None) -> Binding:
        """Create the program's row (idempotent: a second call returns the existing row).

        ``model`` overrides the selector's choice (DISC uses this after a diversion).
        """
        if program_id in self.table:
            return self.table[program_id]
        if model is not None:
            self._known(model, "bind(model=...)")
        ctx = self.context(program_id, prompt, metadata)
        proposed = self.propose(ctx)
        b = Binding(program_id=program_id, model=model or proposed, verifier=ctx.metadata["verifier"], proposed_model=proposed, diverted=bool(model and model != proposed), context=ctx)
        self.table[program_id] = b
        return b

    def lookup(self, program_id: str) -> Optional[Binding]:
        return self.table.get(program_id)

    def estimates(self, ctx: RoutingContext) -> Dict[str, Optional[float]]:
        """Selector's current accuracy/reward estimate per model (for DISC)."""
        return {m: self.selector.estimate(ctx, m) for m in self.models}

    # --- completion -> delayed feedback -------------------------------------
    def complete(self, program_id: str, outcome: Optional[ProgramOutcome] = None, **fields) -> Optional["asyncio.Task[float]"]:
        """Mark a program finished, release its row and verify asynchronously.

        Must be called from a running event loop (verification is scheduled as
        a task); from synchronous code use :meth:`complete_sync`.  Returns the
        verification task, or ``None`` for an unknown program.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            raise RuntimeError("Router.complete() needs a running event loop: call it from async code, or use Router.complete_sync() from a plain script") from None
        b = self.table.pop(program_id, None)
        if b is None:
            return None
        if outcome is None:
            outcome = ProgramOutcome(program_id=program_id, **fields)
        if outcome.cost == 0.0 and b.cost:
            outcome.cost = b.cost
        b.completed_at = time.time()
        if outcome.wall_time_s is None:
            outcome.wall_time_s = b.completed_at - (b.admitted_at or b.created_at)
        if b.context is not None and b.context.prompt:
            outcome.payload.setdefault("request", b.context.prompt)
        for k, v in b.evidence.items():  # what the proxy saw of the run; the harness's own payload wins
            outcome.payload.setdefault(k, v)
        b.evidence = {}  # the finished row stays for the dashboard; the transcript does not
        self.finished[program_id] = b
        if len(self.finished) > self.max_finished:
            self.finished.pop(next(iter(self.finished)))
        return self.feedback.submit(b, outcome)

    def complete_sync(self, program_id: str, outcome: Optional[ProgramOutcome] = None, **fields) -> Optional[float]:
        """Blocking variant for scripts without an event loop: verifies before returning."""

        async def _go():
            t = self.complete(program_id, outcome, **fields)
            return await t if t is not None else None

        return asyncio.run(_go())

    def release(self, program_id: str) -> bool:
        """Drop a program without feedback (client went away)."""
        return self.table.pop(program_id, None) is not None

    # --- introspection ------------------------------------------------------
    def state(self) -> Dict[str, Any]:
        per_model = {m: 0 for m in self.models}
        for b in self.table.values():
            per_model[b.model] = per_model.get(b.model, 0) + 1
        return {
            "models": self.models,
            "selector": self.selector.state(),
            "task_adaptive": self.task_adaptive,
            "task_typer": self.task_typer.state(),
            "verifier_selector": self.verifier_selector.state(),
            "feedback": self.feedback.state(),
            "active": len(self.table),
            "active_per_model": per_model,
            "programs": [b.to_dict() for b in self.table.values()],
            "finished": [b.to_dict() for b in list(self.finished.values())[-50:]],
        }
