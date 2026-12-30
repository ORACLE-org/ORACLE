"""Configuration: a dataclass tree that maps 1:1 onto ``oracle.yaml``.

Everything optional has a working default; the smallest useful file is::

    models:
      - name: strong
        url: http://localhost:8001/v1
      - name: weak
        url: http://localhost:8002/v1

See ``examples/configs/`` for the full set of knobs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ModelConfig:
    name: str
    """Name used by the router (and by clients in the ``model`` field, optional)."""
    url: str = ""
    """OpenAI-compatible base URL of the backend serving this model (ends with /v1)."""
    served_name: Optional[str] = None
    """The ``model`` string the backend expects; defaults to ``name``."""
    backend: Optional[str] = None
    """Scheduler backend name; defaults to ``name`` (one model per backend)."""
    price_in: float = 0.0
    """Dollars per 1M prompt tokens (for the cost term and the dashboard)."""
    price_out: float = 0.0
    """Dollars per 1M completion tokens."""
    capacity: str = "auto"
    """``auto`` (``capacity_tokens`` if set, else detect vLLM/SGLang from the backend), ``vllm``, ``sglang`` or ``static``."""
    capacity_tokens: Optional[int] = None
    """KV-cache capacity in tokens for ``static``."""
    api_key: str = "EMPTY"


@dataclass
class RouterConfig:
    enabled: bool = True
    """``false`` = scheduling only: the ``fixed`` selector (first model, or the client's ``force_model``), no learning."""
    selector: str = "linucb"
    selector_kwargs: Dict[str, Any] = field(default_factory=dict)
    task_adaptive: bool = True
    """Task-adaptive policy learning: one policy state of the selector per task type (applies to selectors that learn)."""
    task_types: str = "auto"
    """How task types are assigned: ``prototypes`` (nearest prototype of ``task_type_exemplars``, the
    paper's rule) | ``online`` (formed online from the request embedding, no exemplars) | ``metadata``
    (``program_metadata[task_type_key]``) | ``single`` | ``auto`` (``prototypes`` when exemplars are
    given, else the task types of the configured verifiers when a verifier is chosen per program,
    else ``online``)."""
    task_type_exemplars: Optional[Any] = None
    """``{task type: [exemplar request, ...]}``, or the path of a JSON / YAML file that holds that mapping."""
    task_type_min_sim: Optional[float] = None
    """With ``prototypes``: a request whose best similarity is below this gets the type ``unknown``."""
    task_type_key: Optional[str] = None
    task_type_tau: float = 0.0
    """Similarity an online request needs to join an existing type; higher = more, narrower types."""
    cold_start: int = 3
    """Tries per model before a new policy state decides for itself."""
    embedder: Optional[str] = None
    """Embedder for online task types and ``embedding`` features: ``hashing`` | ``st:<sentence-transformers model>`` |
    ``openai:<model>`` (+ ``embedder_url``).  Defaults to ``verification.embedder``."""
    embedder_url: Optional[str] = None
    features: str = "auto"
    """``auto`` (``bias`` under task-adaptive learning, else ``hashing``) | ``bias`` | ``hashing`` | ``embedding`` | ``task_type`` | ``hashing+task_type``."""
    feature_dim: int = 64
    reward_alpha: float = 0.0
    reward_cost_ref: float = 1.0
    max_verify_concurrency: int = 8


@dataclass
class VerifierConfig:
    name: str
    type: str = "reported"
    """``two_level`` (runtime rule + graded LLM judge; ``options``: ``url``, ``model``, ...) | ``reported`` |
    ``command`` | ``http`` | ``graded_judge`` | ``llm_judge`` | ``python`` (``target``: ``module:function``)."""
    exemplars: List[str] = field(default_factory=list)
    """Example initial requests of the tasks this verifier should score (to choose among several task-specific verifiers)."""
    task_type: Optional[str] = None
    options: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerificationConfig:
    verifiers: List[VerifierConfig] = field(default_factory=list)
    embedder: str = "hashing"
    """``hashing`` | ``st:<sentence-transformers model>`` | ``openai:<model>`` (+ ``embedder_url``)."""
    embedder_url: Optional[str] = None
    min_sim: float = -1.0
    default: Optional[str] = None
    metadata_key: Optional[str] = None
    """If set, the task type is read from ``metadata[<key>]`` instead of embeddings."""


@dataclass
class SchedulerConfig:
    enabled: bool = True
    beta: float = 0.5
    w0: float = 60.0
    rho: float = 0.85
    peak_prior: int = 20000
    prior_weight: int = 5
    floor: float = 1.0
    per_program_overhead: int = 0
    duration_prior_s: float = 30.0
    max_programs: int = 0
    poll_s: float = 2.0
    max_wait_s: float = 0.0


@dataclass
class ServerConfig:
    host: str = "0.0.0.0"
    port: int = 8300
    program_id_header: str = "X-Program-ID"
    done_key: str = "program_done"
    """Request field (top level or in ``extra_body``) that marks the program's last request."""
    request_timeout_s: float = 900.0
    capture_evidence: bool = True
    """Keep each program's latest transcript and response as evidence for verifiers that judge the run (the two-level verifier)."""
    ui: bool = True
    log_level: str = "info"


@dataclass
class OracleConfig:
    models: List[ModelConfig] = field(default_factory=list)
    router: RouterConfig = field(default_factory=RouterConfig)
    verification: VerificationConfig = field(default_factory=VerificationConfig)
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    server: ServerConfig = field(default_factory=ServerConfig)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "OracleConfig":
        """Build from a plain dict (the parsed YAML).  Unknown keys, wrong types and duplicate model names raise ``ValueError``."""
        if d is None:
            d = {}
        if not isinstance(d, dict):
            raise ValueError(f"config must be a mapping, got {type(d).__name__}")
        models = [_section(ModelConfig, "models", m) if isinstance(m, dict) else ModelConfig(name=str(m)) for m in (d.get("models") or [])]
        names = [m.name for m in models]
        if len(set(names)) != len(names):
            raise ValueError(f"duplicate model names in config: {names}")
        ver = dict(d.get("verification") or {})
        ver["verifiers"] = [_section(VerifierConfig, "verification.verifiers", v) for v in (ver.get("verifiers") or [])]
        return OracleConfig(
            models=models,
            router=_section(RouterConfig, "router", d.get("router")),
            verification=_section(VerificationConfig, "verification", ver),
            scheduler=_section(SchedulerConfig, "scheduler", d.get("scheduler")),
            server=_section(ServerConfig, "server", d.get("server")),
        )

    @staticmethod
    def load(path: str) -> "OracleConfig":
        import os

        import yaml

        with open(path) as f:
            text = os.path.expandvars(f.read())  # ${API_KEY} etc.
        cfg = OracleConfig.from_dict(yaml.safe_load(text) or {})
        ex = cfg.router.task_type_exemplars
        if isinstance(ex, str) and not os.path.isabs(ex) and not os.path.exists(ex):  # a file named relative to the config
            beside = os.path.join(os.path.dirname(os.path.abspath(path)), ex)
            if os.path.exists(beside):
                cfg.router.task_type_exemplars = beside
        return cfg

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _section(cls, name: str, data: Any):
    """Instantiate a config dataclass, turning the TypeError of a bad key/missing field into a readable ValueError."""
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"config section {name!r} must be a mapping, got {type(data).__name__}")
    try:
        return cls(**data)
    except TypeError as e:
        raise ValueError(f"config section {name!r}: {e}") from None


# ---------------------------------------------------------------------------
# Building objects from the config
# ---------------------------------------------------------------------------
def _import_target(target: str):
    mod, _, attr = target.partition(":")
    import importlib

    return getattr(importlib.import_module(mod), attr)


def build_verifiers(cfg: VerificationConfig):
    from .verification import base as vb
    from .verification import twolevel as tl

    out = {}
    for v in cfg.verifiers:
        o = dict(v.options)
        if v.type == "two_level":
            try:
                out[v.name] = tl.TwoLevelVerifier.with_llm_judge(name=v.name, **o)
            except TypeError as e:
                raise ValueError(f"verifier {v.name!r} (two_level): {e}; options need the judge's `url` and `model`") from None
        elif v.type == "graded_judge":
            out[v.name] = tl.GradedLLMJudge(name=v.name, **o)
        elif v.type == "reported":
            out[v.name] = vb.ReportedVerifier(v.name, **o)
        elif v.type == "command":
            out[v.name] = vb.CommandVerifier(v.name, **o)
        elif v.type == "http":
            out[v.name] = vb.HTTPVerifier(v.name, **o)
        elif v.type == "llm_judge":
            out[v.name] = vb.LLMJudgeVerifier(v.name, **o)
        elif v.type == "python":
            fn = _import_target(o.pop("target"))
            out[v.name] = fn(v.name, **o) if isinstance(fn, type) else vb.CallableVerifier(v.name, fn)
        else:
            raise ValueError(f"unknown verifier type {v.type!r}")
    return out


def build_embedder(cfg: VerificationConfig, spec: Optional[str] = None, url: Optional[str] = None):
    """The embedder named by ``spec`` (default: ``verification.embedder``)."""
    from .verification.embeddings import make_embedder

    spec = spec or cfg.embedder
    kw = {"url": url or cfg.embedder_url} if spec.startswith("openai:") else {}
    return make_embedder(spec, **kw)


def build_verifier_selector(cfg: VerificationConfig, embedder=None):
    from .verification.selector import FixedVerifierSelector, PrototypeVerifierSelector, RuleVerifierSelector

    names = [v.name for v in cfg.verifiers]
    if not names:
        return FixedVerifierSelector("reported")
    if cfg.metadata_key:
        key = cfg.metadata_key
        mapping = {(v.task_type or v.name): v.name for v in cfg.verifiers}
        return RuleVerifierSelector(lambda ctx: str(ctx.metadata.get(key, names[0])), mapping)
    with_ex = [v for v in cfg.verifiers if v.exemplars]
    if len(with_ex) < 2:
        return FixedVerifierSelector(names[0], (cfg.verifiers[0].task_type or names[0]))
    exemplars = {(v.task_type or v.name): v.exemplars for v in with_ex}
    verifier_of = {(v.task_type or v.name): v.name for v in with_ex}
    return PrototypeVerifierSelector(exemplars, verifier_of, embedder=embedder or build_embedder(cfg), min_sim=cfg.min_sim, default=cfg.default)


def build_router(cfg: OracleConfig):
    from .routing.features import BiasFeatures, ConcatFeatures, EmbeddingFeatures, HashingFeatures, TaskTypeFeatures
    from .routing.registry import available_selectors
    from .routing.reward import Reward
    from .routing.router import Router
    from .routing.task_types import MetadataTaskTyper, OnlineTaskTyper, PrototypeTaskTyper, SingleTaskType, load_exemplars
    from .verification.selector import FixedVerifierSelector

    r = cfg.router
    names = [m.name for m in cfg.models]
    v_embedder = build_embedder(cfg.verification)
    embedder = build_embedder(cfg.verification, r.embedder, r.embedder_url) if r.embedder else v_embedder
    vsel = build_verifier_selector(cfg.verification, v_embedder)
    selector, skw = r.selector, dict(r.selector_kwargs)
    if not r.enabled:  # scheduling only: every program goes to the first (or the forced) model, nothing learns
        selector, skw = "fixed", {}
    if selector == "acrouter":
        skw.setdefault("embedder", embedder)
    adaptive = bool(r.task_adaptive) and bool(getattr(available_selectors().get(selector), "learns", True))
    if r.task_types == "prototypes" and not r.task_type_exemplars:
        raise ValueError("router.task_types: prototypes needs router.task_type_exemplars ({task type: [request, ...]} or a file)")
    if not adaptive:
        typer = None  # task-blind: a single type
    elif r.task_types == "prototypes" or (r.task_types == "auto" and r.task_type_exemplars):
        typer = PrototypeTaskTyper(load_exemplars(r.task_type_exemplars), embedder, min_sim=r.task_type_min_sim)
    elif r.task_types == "auto" and not isinstance(vsel, FixedVerifierSelector):
        typer = None  # the router's default: the verifier selector's task types
    elif r.task_types in ("auto", "online"):
        typer = OnlineTaskTyper(embedder, tau=r.task_type_tau)
    elif r.task_types == "metadata":
        typer = MetadataTaskTyper(r.task_type_key or "task_type")
    elif r.task_types == "single":
        typer = SingleTaskType()
    else:
        raise ValueError(f"unknown task_types {r.task_types!r}; expected auto, prototypes, online, metadata or single")
    task_types = [(v.task_type or v.name) for v in cfg.verification.verifiers]
    if r.features == "auto":
        feats = BiasFeatures() if adaptive else HashingFeatures(r.feature_dim)
    elif r.features == "bias":
        feats = BiasFeatures()
    elif r.features == "hashing":
        feats = HashingFeatures(r.feature_dim)
    elif r.features == "embedding":
        feats = EmbeddingFeatures(embedder, dim=r.feature_dim)
    elif r.features == "task_type":
        feats = TaskTypeFeatures(task_types)
    elif r.features == "hashing+task_type":
        feats = ConcatFeatures(HashingFeatures(r.feature_dim), TaskTypeFeatures(task_types))
    else:
        raise ValueError(f"unknown features {r.features!r}")
    return Router(
        names,
        selector=selector,
        selector_kwargs=skw,
        verifiers=build_verifiers(cfg.verification),
        verifier_selector=vsel,
        features=feats,
        reward=Reward(r.reward_alpha, r.reward_cost_ref),
        max_verify_concurrency=r.max_verify_concurrency,
        task_adaptive=adaptive,
        task_typer=typer,
        cold_start=r.cold_start,
    )


def build_scheduler(cfg: OracleConfig):
    from .scheduling.capacity import make_capacity_source
    from .scheduling.disc import DISC
    from .scheduling.dispatch import DispatchPolicy

    s = cfg.scheduler
    backends: Dict[str, Any] = {}
    for m in cfg.models:
        b = m.backend or m.name
        if b in backends:
            continue  # co-located models share one ledger; the first model's capacity settings apply
        try:
            backends[b] = make_capacity_source(m.capacity, m.url, m.capacity_tokens)
        except ValueError as e:
            raise ValueError(f"model {m.name!r}: {e}") from None
    policy = DispatchPolicy(beta=s.beta, w0=s.w0) if s.beta > 0 else None
    return DISC(
        backends,
        policy=policy,
        ledger_kwargs=dict(rho=s.rho, peak_prior=s.peak_prior, prior_weight=s.prior_weight, floor=s.floor, per_program_overhead=s.per_program_overhead, duration_prior_s=s.duration_prior_s, max_programs=s.max_programs),
        poll_s=s.poll_s,
        max_wait_s=s.max_wait_s,
    )


def build(cfg: OracleConfig):
    from .core import Oracle

    if not cfg.models:
        raise ValueError("config needs at least one model")
    router = build_router(cfg)
    sched = build_scheduler(cfg) if cfg.scheduler.enabled else None
    return Oracle(router, sched, backend_of={m.name: (m.backend or m.name) for m in cfg.models})
