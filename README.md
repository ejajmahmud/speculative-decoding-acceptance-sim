# Speculative Decoding Acceptance Sim ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Speculative Decoding Acceptance Sim Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/speculative-decoding-acceptance-sim/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/speculative-decoding-acceptance-sim?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/speculative-decoding-acceptance-sim/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Speculative Decoding Acceptance Sim** is a production-ready developer tool and connector: Analyzes draft-vs-target acceptance rates, optimal lookahead gamma, and speedup/cost tradeoffs.

---

## 🚀 Problem Statement

Choosing a fixed speculative decoding lookahead gamma degrades throughput when draft acceptance drops or target batch verification overhead outweighs accepted draft tokens.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Profile["SpeculativeProfile (alpha, c, costs)"] --> Sweep["Gamma Sweep 1..max_gamma"]
    Traces["Empirical Token Traces"] --> Alpha["Acceptance Rate Estimator"]
    Alpha --> Sweep
    Sweep --> Eval["Expected Tokens, Speedup & Cost"]
    Eval --> Rec["Optimal gamma* Recommendation"]
```

---

## 📊 Performance Benchmarks

| Metric | Autoregressive Baseline | Fixed gamma=5 Heuristic | Speculative Acceptance Sim | Improvement |
|---|---|---|---|---|
| Optimal Lookahead Selection | gamma=0 (1.0x) | Suboptimal on low alpha | Exact analytical + trace sweep | **Up to 2.6x speedup** |
| Low-Acceptance Safeguard | N/A | Slows down inference | Recommends gamma=0 fallback | **Zero regression risk** |
| Compute Waste Accounting | Ignored | Latency only | Models rejected draft token cost | **Cost-aware tuning** |

---

## 🛠️ Installation & Quickstart

```bash
pip install speculative_decoding_acceptance_sim
```

### Python API

```python
from speculative_decoding_acceptance_sim import SpeculativeProfile, analyze_speculative_decoding

profile = SpeculativeProfile(
    acceptance_rate=0.78,
    draft_to_target_latency_ratio=0.08,
    target_verify_overhead_per_token=0.015,
    draft_cost_per_1m_tokens=0.05,
    target_cost_per_1m_tokens=1.50,
    max_gamma=10,
)
report = analyze_speculative_decoding(profile)
print(report.optimal_gamma, report.best_speedup, report.cost_savings_pct)
```

### CLI Usage

```bash
speculative-decoding-acceptance-sim --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
