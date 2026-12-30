"""Routing: pluggable model selectors, task-adaptive policy learning, and the lookup table that binds programs to them."""
from .base import ModelSelector
from .registry import available_selectors, make_selector, register_selector
from .bandit import LinUCB, LinTS, TypeUCB, EpsilonGreedy
from .static import Fixed, RoundRobin, Random, CallableSelector
from .acrouter import ACRouterSelector
from .routellm import RouteLLMSelector
from .adaptive import TaskAdaptive
from .gate import SelectorGate
from .llm import LLMSelector
from .task_types import TaskTyper, PrototypeTaskTyper, OnlineTaskTyper, SingleTaskType, MetadataTaskTyper, CallableTaskTyper, make_task_typer, load_exemplars
from .features import FeatureExtractor, BiasFeatures, HashingFeatures, EmbeddingFeatures, TaskTypeFeatures, ConcatFeatures
from .reward import Reward
from .router import Router

__all__ = [
    "ModelSelector", "available_selectors", "make_selector", "register_selector",
    "LinUCB", "LinTS", "TypeUCB", "EpsilonGreedy", "Fixed", "RoundRobin", "Random", "CallableSelector",
    "ACRouterSelector", "RouteLLMSelector", "SelectorGate", "LLMSelector",
    "TaskAdaptive", "TaskTyper", "PrototypeTaskTyper", "OnlineTaskTyper", "SingleTaskType", "MetadataTaskTyper", "CallableTaskTyper", "make_task_typer", "load_exemplars",
    "FeatureExtractor", "BiasFeatures", "HashingFeatures", "EmbeddingFeatures", "TaskTypeFeatures", "ConcatFeatures",
    "Reward", "Router",
]
