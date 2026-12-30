"""Task types: the context of task-adaptive policy learning.

At a program's first request the router assigns it a task type ``t``.  The
type is stored in the program's lookup-table row and names the policy state
that the model selector reads and updates for this program (see
:mod:`oracle.routing.adaptive`).

:class:`PrototypeTaskTyper` is the paper's rule (Eq. 2): each task type has a
prototype, the mean embedding of a few exemplar requests of that type, and a
program gets the type whose prototype is most similar to the embedding of its
initial request.  It needs labelled exemplars and no training; a type is added
by giving its exemplars.

:class:`OnlineTaskTyper` needs no exemplars: it forms the types online from the
requests it sees, and is what the router uses when no exemplars are given.  Use
:class:`MetadataTaskTyper` when the harness already knows the task family, or
:class:`SingleTaskType` for a task-blind router (one policy state for everything).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

from ..types import RoutingContext
from ..verification.embeddings import Embedder, HashingEmbedder


class TaskTyper(ABC):
    @abstractmethod
    def assign(self, ctx: RoutingContext) -> str:
        """Return the task type of the program whose initial request is ``ctx.prompt``."""

    def state(self) -> Dict[str, Any]:
        return {"type": type(self).__name__}


class SingleTaskType(TaskTyper):
    """Every program has the same type: the task-blind baseline."""

    def __init__(self, task_type: str = "all") -> None:
        self.task_type = task_type

    def assign(self, ctx: RoutingContext) -> str:
        return self.task_type

    def state(self) -> Dict[str, Any]:
        return {"type": "single", "task_types": {self.task_type: None}}


class MetadataTaskTyper(TaskTyper):
    """Read the type from ``ctx.metadata[key]`` (the harness passes it in ``program_metadata``)."""

    def __init__(self, key: str = "task_type", default: str = "unknown") -> None:
        self.key, self.default = key, default
        self.counts: Dict[str, int] = {}

    def assign(self, ctx: RoutingContext) -> str:
        v = ctx.metadata.get(self.key)
        t = self.default if v is None or str(v) == "" else str(v)
        self.counts[t] = self.counts.get(t, 0) + 1
        return t

    def state(self) -> Dict[str, Any]:
        return {"type": "metadata", "key": self.key, "task_types": dict(self.counts)}


class CallableTaskTyper(TaskTyper):
    """Wrap ``fn(ctx) -> task type`` (a rule, a classifier, a prototype match)."""

    def __init__(self, fn: Callable[[RoutingContext], str]) -> None:
        self.fn = fn
        self.counts: Dict[str, int] = {}

    def assign(self, ctx: RoutingContext) -> str:
        t = str(self.fn(ctx))
        self.counts[t] = self.counts.get(t, 0) + 1
        return t

    def state(self) -> Dict[str, Any]:
        return {"type": "callable", "task_types": dict(self.counts)}


class PrototypeTaskTyper(TaskTyper):
    """Nearest-prototype task types from labelled exemplar requests (Eq. 2 of the paper).

    The prototype ``mu_t`` of task type ``t`` is the mean embedding of its exemplar
    requests.  A program whose initial request embeds to ``e`` gets

        t = argmax_t  sim(e, mu_t)        (cosine similarity)

    No model is trained.  :meth:`add_task_type` adds a type, or more exemplars to
    an existing one, at any time.

    Args:
        exemplars: ``{task type: [example request, ...]}``.
        embedder: any :class:`~oracle.verification.Embedder`.  The dependency-free
            hashing embedder by default; the paper uses ``BAAI/bge-m3``.
        min_sim: if set and the best similarity is below it, the program gets ``default``.
        default: the type of a program that matches no prototype (or has an empty request).
        max_chars: only the first ``max_chars`` characters of a request are embedded.
    """

    def __init__(self, exemplars: Mapping[str, Sequence[str]], embedder: Optional[Embedder] = None, min_sim: Optional[float] = None, default: str = "unknown", max_chars: int = 8000) -> None:
        if not exemplars:
            raise ValueError("need at least one task type with exemplar requests")
        self.embedder = embedder or HashingEmbedder()
        self.min_sim = None if min_sim is None else float(min_sim)
        self.default, self.max_chars = default, int(max_chars)
        self.task_types: List[str] = []
        self.exemplars: Dict[str, List[str]] = {}
        self._mu: List[np.ndarray] = []
        self.counts: Dict[str, int] = {}
        for t, exs in exemplars.items():
            self.add_task_type(str(t), exs)

    def _unit(self, texts: Sequence[str]) -> np.ndarray:
        e = np.atleast_2d(np.asarray(self.embedder.embed([x[: self.max_chars] for x in texts]), dtype=float))
        n = np.linalg.norm(e, axis=1, keepdims=True)
        return e / np.where(n > 0, n, 1.0)

    def add_task_type(self, task_type: str, exemplars: Sequence[str]) -> None:
        """Register a task type from its exemplar requests, or add exemplars to an existing type."""
        exs = [str(x) for x in ([exemplars] if isinstance(exemplars, str) else exemplars) if str(x).strip()]
        if not exs:
            raise ValueError(f"task type {task_type!r} needs at least one exemplar request")
        new = task_type not in self.exemplars
        self.exemplars.setdefault(task_type, []).extend(exs)
        mu = self._unit(self.exemplars[task_type]).mean(axis=0)
        n = float(np.linalg.norm(mu))
        mu = mu / n if n > 0 else mu
        if new:
            self.task_types.append(task_type)
            self._mu.append(mu)
            self.counts.setdefault(task_type, 0)
        else:
            self._mu[self.task_types.index(task_type)] = mu

    def similarities(self, prompt: str) -> Dict[str, float]:
        """``{task type: sim(e, mu_t)}`` for one request."""
        e = self._unit([prompt or ""])[0]
        return {t: float(mu @ e) for t, mu in zip(self.task_types, self._mu)}

    def assign(self, ctx: RoutingContext) -> str:
        t = self.default
        if (ctx.prompt or "").strip():
            sims = self.similarities(ctx.prompt)
            best = max(sims, key=sims.get)
            if self.min_sim is None or sims[best] >= self.min_sim:
                t = best
            ctx.metadata.setdefault("task_type_similarities", sims)
        self.counts[t] = self.counts.get(t, 0) + 1
        return t

    def state(self) -> Dict[str, Any]:
        return {"type": "prototypes", "exemplars": {t: len(x) for t, x in self.exemplars.items()}, "min_sim": self.min_sim, "task_types": dict(self.counts)}


def load_exemplars(source: Union[str, Mapping[str, Sequence[str]]]) -> Dict[str, List[str]]:
    """``{task type: [request, ...]}`` from a mapping, or from a JSON / YAML file that holds one."""
    if isinstance(source, str):
        with open(source) as f:
            text = f.read()
        if source.endswith((".yaml", ".yml")):
            import yaml

            source = yaml.safe_load(text)
        else:
            import json

            source = json.loads(text)
    if not isinstance(source, Mapping) or not source:
        raise ValueError("task-type exemplars must be a non-empty mapping {task type: [request, ...]}")
    return {str(t): ([x] if isinstance(x, str) else [str(v) for v in x]) for t, x in source.items()}


class OnlineTaskTyper(TaskTyper):
    """Task types from the embedding of the initial request, formed online and without labels.

    Leader clustering on mean-centred embeddings: a request joins the type whose
    centroid is most similar to it once the running mean of all requests has been
    subtracted from both, provided that similarity reaches ``tau``; otherwise it
    founds a new type.  Centring removes what all requests have in common, so the
    types follow the differences between requests.

    Args:
        embedder: any :class:`~oracle.verification.Embedder` (unit-norm rows).  The
            dependency-free hashing embedder by default; the paper uses ``BAAI/bge-m3``.
        tau: similarity a request needs to join an existing type.  A higher value gives more, narrower types.
        max_chars: only the first ``max_chars`` characters of the request are embedded.
    """

    def __init__(self, embedder: Optional[Embedder] = None, tau: float = 0.0, max_chars: int = 8000) -> None:
        self.embedder = embedder or HashingEmbedder()
        self.tau, self.max_chars = float(tau), int(max_chars)
        self._sums: Optional[np.ndarray] = None  # (types, dim): sum of the embeddings of each type
        self._cnt: List[int] = []
        self._tot: Optional[np.ndarray] = None  # sum of all embeddings
        self.n = 0
        self.unknown = 0

    @staticmethod
    def label(j: int) -> str:
        return f"type-{j}"

    def embed(self, text: str) -> np.ndarray:
        e = np.asarray(self.embedder.embed([text[: self.max_chars]])[0], dtype=float)
        n = float(np.linalg.norm(e))
        return e / n if n > 0 else e

    def assign_embedding(self, e: np.ndarray) -> int:
        """Assign one unit-norm embedding; returns the index of its type."""
        if self._tot is None:
            self._tot = np.zeros_like(e)
            self._sums = np.zeros((0, e.shape[0]))
        self._tot += e
        self.n += 1
        if self._cnt:
            cnt = np.asarray(self._cnt, dtype=float)
            mu = self._tot / self.n
            ec = e - mu
            ne = float(np.linalg.norm(ec))
            if ne <= 1e-9:  # the request equals the running mean (e.g. every request so far is identical)
                j = int(np.argmax((self._sums / cnt[:, None]) @ e))
                self._sums[j] += e
                self._cnt[j] += 1
                return j
            cc = self._sums / cnt[:, None] - mu
            den = np.linalg.norm(cc, axis=1) * ne
            sims = np.where(den > 1e-12, (cc @ ec) / np.maximum(den, 1e-12), -1.0)
            j = int(np.argmax(sims))
            if sims[j] >= self.tau:
                self._sums[j] += e
                self._cnt[j] += 1
                return j
        self._sums = np.vstack([self._sums, e[None, :]])
        self._cnt.append(1)
        return len(self._cnt) - 1

    def assign(self, ctx: RoutingContext) -> str:
        e = self.embed(ctx.prompt or "")
        if not np.isfinite(e).all() or not np.any(e):  # an empty request carries no signal
            self.unknown += 1
            return "unknown"
        return self.label(self.assign_embedding(e))

    def state(self) -> Dict[str, Any]:
        types = {self.label(j): int(c) for j, c in enumerate(self._cnt)}
        if self.unknown:
            types["unknown"] = self.unknown
        return {"type": "online", "tau": self.tau, "programs": self.n + self.unknown, "task_types": types}


def make_task_typer(
    spec: Optional[str] = "online",
    embedder: Optional[Embedder] = None,
    tau: float = 0.0,
    key: Optional[str] = None,
    exemplars: Optional[Union[str, Mapping[str, Sequence[str]]]] = None,
    min_sim: Optional[float] = None,
) -> TaskTyper:
    """``"prototypes"`` -> :class:`PrototypeTaskTyper` on ``exemplars``; ``"online"`` -> :class:`OnlineTaskTyper`;
    ``"single"`` -> :class:`SingleTaskType`; ``"metadata"`` -> :class:`MetadataTaskTyper` on ``key``."""
    if spec == "prototypes":
        if not exemplars:
            raise ValueError("task typer 'prototypes' needs exemplars: {task type: [request, ...]} or a JSON / YAML file")
        return PrototypeTaskTyper(load_exemplars(exemplars), embedder, min_sim=min_sim)
    if spec in (None, "", "online"):
        return OnlineTaskTyper(embedder, tau=tau)
    if spec == "single":
        return SingleTaskType()
    if spec == "metadata":
        return MetadataTaskTyper(key or "task_type")
    raise ValueError(f"unknown task typer {spec!r}; expected prototypes, online, single or metadata")
