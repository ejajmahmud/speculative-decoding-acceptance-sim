"""CLI entrypoint for speculative-decoding-acceptance-sim."""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from .core import (
    SpeculativeProfile,
    SpeculativeSimError,
    analyze_speculative_decoding,
    estimate_acceptance_from_traces,
)


def _demo_report() -> dict:
    high_alpha = analyze_speculative_decoding(SpeculativeProfile(acceptance_rate=0.80, max_gamma=10))
    low_alpha = analyze_speculative_decoding(SpeculativeProfile(acceptance_rate=0.05, max_gamma=8))
    return {"high_acceptance": high_alpha.to_dict(), "low_acceptance": low_alpha.to_dict()}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="speculative-decoding-acceptance-sim",
        description="Analyze speculative decoding acceptance rates, optimal gamma, speedup, and cost.",
    )
    parser.add_argument("--demo", action="store_true", help="Run high- and low-acceptance simulation demos")
    parser.add_argument("--input", type=str, help="Path to JSON file with profile and optional traces")
    parser.add_argument("--optimize-for", choices=["speedup", "cost"], default="speedup", help="Optimization target")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        out = _demo_report()
        if args.json:
            print(json.dumps({"demo": True, **out}, indent=2))
        else:
            h = out["high_acceptance"]
            l = out["low_acceptance"]
            print(f"high_alpha: gamma*={h['optimal_gamma']} speedup={h['best_speedup']}x")
            print(f"low_alpha:  gamma*={l['optimal_gamma']} speedup={l['best_speedup']}x")
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise SpeculativeSimError("Input JSON must be an object")
        prof_data = dict(raw.get("profile") or {})
        if "traces" in raw and "acceptance_rate" not in prof_data:
            prof_data["acceptance_rate"] = estimate_acceptance_from_traces(raw["traces"])
        if "acceptance_rate" not in prof_data:
            raise SpeculativeSimError("Provide profile.acceptance_rate or traces")
        profile = SpeculativeProfile(**prof_data)
        report = analyze_speculative_decoding(profile, optimize_for=args.optimize_for)
    except (OSError, json.JSONDecodeError, TypeError, SpeculativeSimError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"alpha={report.acceptance_rate:.3f} optimal_gamma={report.optimal_gamma} "
            f"speedup={report.best_speedup:.2f}x cost_savings={report.cost_savings_pct:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
