"""Speculative Decoding Acceptance Rate, Lookahead Gamma, and Speedup/Cost Analyzer."""
from .core import (
    GammaEvaluation,
    SpeculativeProfile,
    SpeculativeReport,
    SpeculativeSimError,
    analyze_speculative_decoding,
    estimate_acceptance_from_traces,
    expected_tokens_per_step,
)

__version__ = "0.1.0"
__all__ = [
    "GammaEvaluation",
    "SpeculativeProfile",
    "SpeculativeReport",
    "SpeculativeSimError",
    "analyze_speculative_decoding",
    "estimate_acceptance_from_traces",
    "expected_tokens_per_step",
]
