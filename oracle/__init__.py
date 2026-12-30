"""ORACLE: task-adaptive routing and scheduling for agentic programs.

Two independent pieces:

* the router (:mod:`oracle.routing` with :mod:`oracle.verification`) - bind
  each program to a model with a pluggable selector (LinUCB by default,
  ACRouter, RouteLLM, your own).  ORACLE is selector-agnostic: it adds
  *task-adaptive policy learning* on top of the selector (a task type per
  program, one policy state per type) and feeds it a delayed reward from a
  task-agnostic *two-level verifier* (a free runtime rule, then a graded LLM
  judge) that runs off the critical path;
* the scheduler (:mod:`oracle.scheduling`) - DISC: a reservation ledger +
  admission gate per backend and a dispatch rule that trades a little
  accuracy for a shorter wait.

:class:`Oracle` composes them; ``oracle serve`` exposes the result as an
OpenAI-compatible proxy with a dashboard.
"""
from .types import Binding, ProgramOutcome, RoutingContext
from .routing import Router, ModelSelector, register_selector, make_selector, available_selectors, Reward, TaskAdaptive, SelectorGate, LLMSelector, TaskTyper, PrototypeTaskTyper, OnlineTaskTyper, MetadataTaskTyper, SingleTaskType
from .verification import Verifier, CallableVerifier, ReportedVerifier, CommandVerifier, HTTPVerifier, LLMJudgeVerifier, TwoLevelVerifier, RuntimeRule, GradedLLMJudge, PrototypeVerifierSelector, FeedbackLoop
from .scheduling import DISC, ReservationLedger, AdmissionGate, DispatchPolicy, StaticCapacity, VLLMCapacity, SGLangCapacity, AutoCapacity
from .core import Oracle
from .config import OracleConfig

__version__ = "0.2.0"
__all__ = [
    "Binding", "ProgramOutcome", "RoutingContext",
    "Router", "ModelSelector", "register_selector", "make_selector", "available_selectors", "Reward",
    "TaskAdaptive", "SelectorGate", "LLMSelector", "TaskTyper", "PrototypeTaskTyper", "OnlineTaskTyper", "MetadataTaskTyper", "SingleTaskType",
    "Verifier", "CallableVerifier", "ReportedVerifier", "CommandVerifier", "HTTPVerifier", "LLMJudgeVerifier",
    "TwoLevelVerifier", "RuntimeRule", "GradedLLMJudge", "PrototypeVerifierSelector", "FeedbackLoop",
    "DISC", "ReservationLedger", "AdmissionGate", "DispatchPolicy", "StaticCapacity", "VLLMCapacity", "SGLangCapacity", "AutoCapacity",
    "Oracle", "OracleConfig", "__version__",
]
