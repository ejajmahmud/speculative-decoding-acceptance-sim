"""Core analytical and trace-driven speculative decoding simulator."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence


class SpeculativeSimError(ValueError):
    """Raised when speculative decoding parameters or token traces are invalid."""


@dataclass(frozen=True)
class SpeculativeProfile:
    """Latency, cost, and acceptance configuration for draft + target speculative decoding."""

    acceptance_rate: float
    draft_to_target_latency_ratio: float = 0.08
    target_verify_overhead_per_token: float = 0.015
    draft_cost_per_1m_tokens: float = 0.05
    target_cost_per_1m_tokens: float = 1.25
    max_gamma: int = 12

    def __post_init__(self) -> None:
        if not (0.0 <= self.acceptance_rate <= 1.0):
            raise SpeculativeSimError("acceptance_rate must be within [0.0, 1.0]")
        if self.draft_to_target_latency_ratio < 0:
            raise SpeculativeSimError("draft_to_target_latency_ratio must be non-negative")
        if self.target_verify_overhead_per_token < 0:
            raise SpeculativeSimError("target_verify_overhead_per_token must be non-negative")
        if self.draft_cost_per_1m_tokens < 0 or self.target_cost_per_1m_tokens <= 0:
            raise SpeculativeSimError("Token costs must be non-negative (and target cost positive)")
        if self.max_gamma < 1:
            raise SpeculativeSimError("max_gamma must be >= 1")


@dataclass(frozen=True)
class GammaEvaluation:
    """Analytical performance metrics for a single lookahead depth gamma."""

    gamma: int
    expected_tokens_per_step: float
    step_latency_relative: float
    speedup: float
    draft_waste_rate: float
    effective_cost_per_1m_tokens: float
    cost_delta_pct: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gamma": self.gamma,
            "expected_tokens_per_step": round(self.expected_tokens_per_step, 4),
            "step_latency_relative": round(self.step_latency_relative, 4),
            "speedup": round(self.speedup, 4),
            "draft_waste_rate": round(self.draft_waste_rate, 4),
            "effective_cost_per_1m_tokens": round(self.effective_cost_per_1m_tokens, 4),
            "cost_delta_pct": round(self.cost_delta_pct, 2),
        }


@dataclass(frozen=True)
class SpeculativeReport:
    """Full gamma-sweep evaluation and optimal policy recommendation."""

    acceptance_rate: float
    optimal_gamma: int
    best_speedup: float
    baseline_cost_per_1m_tokens: float
    optimal_cost_per_1m_tokens: float
    cost_savings_pct: float
    speculative_beneficial: bool
    evaluations: List[GammaEvaluation]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "acceptance_rate": round(self.acceptance_rate, 4),
            "optimal_gamma": self.optimal_gamma,
            "best_speedup": round(self.best_speedup, 4),
            "baseline_cost_per_1m_tokens": round(self.baseline_cost_per_1m_tokens, 4),
            "optimal_cost_per_1m_tokens": round(self.optimal_cost_per_1m_tokens, 4),
            "cost_savings_pct": round(self.cost_savings_pct, 2),
            "speculative_beneficial": self.speculative_beneficial,
            "evaluations": [e.to_dict() for e in self.evaluations],
        }


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    """Expected tokens generated per speculative step (Leviathan et al.): sum_{i=0..gamma} alpha^i."""
    if not (0.0 <= alpha <= 1.0):
        raise SpeculativeSimError("alpha must be in [0.0, 1.0]")
    if gamma < 0:
        raise SpeculativeSimError("gamma must be >= 0")
    if gamma == 0:
        return 1.0
    if abs(1.0 - alpha) < 1e-12:
        return float(gamma + 1)
    return (1.0 - (alpha ** (gamma + 1))) / (1.0 - alpha)


def estimate_acceptance_from_traces(traces: Sequence[Dict[str, Sequence[Any]]]) -> float:
    """Estimate empirical token acceptance rate alpha from draft_tokens vs target_tokens pairs."""
    if not isinstance(traces, (list, tuple)) or not traces:
        raise SpeculativeSimError("traces must be a non-empty sequence of {draft_tokens, target_tokens}")
    total_drafts = 0
    total_accepted = 0
    for idx, step in enumerate(traces):
        if not isinstance(step, dict):
            raise SpeculativeSimError(f"Trace step {idx} must be a dict")
        drafts = step.get("draft_tokens")
        targets = step.get("target_tokens")
        if not isinstance(drafts, (list, tuple)) or not isinstance(targets, (list, tuple)):
            raise SpeculativeSimError(f"Trace step {idx} requires list draft_tokens and target_tokens")
        if not drafts:
            continue
        accepted = 0
        for d, t in zip(drafts, targets):
            if d == t:
                accepted += 1
            else:
                break
        # Only draft positions actually evaluated before the first mismatch count toward empirical acceptance
        evaluated = min(len(drafts), accepted + 1)
        total_drafts += evaluated
        total_accepted += accepted
    if total_drafts == 0:
        raise SpeculativeSimError("Traces contain no draft tokens to evaluate")
    return total_accepted / total_drafts


def evaluate_gamma(profile: SpeculativeProfile, gamma: int) -> GammaEvaluation:
    """Evaluate expected speedup, draft waste, and effective $/1M tokens for lookahead gamma."""
    exp_tokens = expected_tokens_per_step(profile.acceptance_rate, gamma)
    if gamma == 0:
        return GammaEvaluation(
            gamma=0,
            expected_tokens_per_step=1.0,
            step_latency_relative=1.0,
            speedup=1.0,
            draft_waste_rate=0.0,
            effective_cost_per_1m_tokens=profile.target_cost_per_1m_tokens,
            cost_delta_pct=0.0,
        )

    step_latency = (
        gamma * profile.draft_to_target_latency_ratio
        + 1.0
        + gamma * profile.target_verify_overhead_per_token
    )
    speedup = exp_tokens / step_latency
    accepted_drafts = exp_tokens - 1.0
    waste_rate = max(0.0, (gamma - accepted_drafts) / gamma)

    # One target forward pass verifies gamma+1 candidate slots; draft runs gamma steps
    step_cost = (
        gamma * profile.draft_cost_per_1m_tokens
        + (1.0 + gamma * profile.target_verify_overhead_per_token) * profile.target_cost_per_1m_tokens
    )
    effective_cost = step_cost / exp_tokens
    cost_delta_pct = ((effective_cost - profile.target_cost_per_1m_tokens) / profile.target_cost_per_1m_tokens) * 100.0
    return GammaEvaluation(
        gamma=gamma,
        expected_tokens_per_step=exp_tokens,
        step_latency_relative=step_latency,
        speedup=speedup,
        draft_waste_rate=waste_rate,
        effective_cost_per_1m_tokens=effective_cost,
        cost_delta_pct=cost_delta_pct,
    )


def analyze_speculative_decoding(
    profile: SpeculativeProfile,
    optimize_for: str = "speedup",
) -> SpeculativeReport:
    """Sweep gamma from 0..max_gamma and select optimal lookahead for speedup or cost."""
    if optimize_for not in {"speedup", "cost"}:
        raise SpeculativeSimError("optimize_for must be 'speedup' or 'cost'")

    evals = [evaluate_gamma(profile, g) for g in range(0, profile.max_gamma + 1)]
    if optimize_for == "speedup":
        best = max(evals, key=lambda e: (e.speedup, -e.effective_cost_per_1m_tokens))
    else:
        best = min(evals, key=lambda e: (e.effective_cost_per_1m_tokens, -e.speedup))

    baseline_cost = profile.target_cost_per_1m_tokens
    savings_pct = ((baseline_cost - best.effective_cost_per_1m_tokens) / baseline_cost) * 100.0
    return SpeculativeReport(
        acceptance_rate=profile.acceptance_rate,
        optimal_gamma=best.gamma,
        best_speedup=best.speedup,
        baseline_cost_per_1m_tokens=baseline_cost,
        optimal_cost_per_1m_tokens=best.effective_cost_per_1m_tokens,
        cost_savings_pct=savings_pct,
        speculative_beneficial=(best.gamma > 0 and best.speedup > 1.0),
        evaluations=evals,
    )
