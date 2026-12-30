"""Verification: score finished programs off the critical path and feed the delayed reward to the selector.

The default feedback source is the task-agnostic :class:`TwoLevelVerifier` (a free runtime rule,
then a graded LLM judge).  Task-specific verifiers (a test command, a state checker) plug in the
same way, with a :class:`VerifierSelector` choosing one per program.
"""
from .base import Verifier, CallableVerifier, ReportedVerifier, CommandVerifier, HTTPVerifier, LLMJudgeVerifier
from .twolevel import TwoLevelVerifier, RuntimeRule, GradedLLMJudge
from .embeddings import Embedder, HashingEmbedder, SentenceTransformerEmbedder, OpenAIEmbedder, make_embedder
from .selector import VerifierSelector, FixedVerifierSelector, RuleVerifierSelector, PrototypeVerifierSelector
from .feedback import FeedbackLoop

__all__ = [
    "Verifier", "CallableVerifier", "ReportedVerifier", "CommandVerifier", "HTTPVerifier", "LLMJudgeVerifier",
    "TwoLevelVerifier", "RuntimeRule", "GradedLLMJudge",
    "Embedder", "HashingEmbedder", "SentenceTransformerEmbedder", "OpenAIEmbedder", "make_embedder",
    "VerifierSelector", "FixedVerifierSelector", "RuleVerifierSelector", "PrototypeVerifierSelector",
    "FeedbackLoop",
]
