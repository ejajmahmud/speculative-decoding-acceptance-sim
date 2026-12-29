import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from speculative_decoding_acceptance_sim import (
    SpeculativeProfile,
    SpeculativeSimError,
    analyze_speculative_decoding,
    estimate_acceptance_from_traces,
    expected_tokens_per_step,
)
from speculative_decoding_acceptance_sim.cli import main


class TestSpeculativeDecodingAcceptanceSim(unittest.TestCase):
    def test_expected_tokens_boundary_cases(self):
        self.assertAlmostEqual(expected_tokens_per_step(0.0, 5), 1.0)
        self.assertAlmostEqual(expected_tokens_per_step(1.0, 5), 6.0)
        self.assertAlmostEqual(expected_tokens_per_step(0.5, 2), 1.75)

    def test_high_acceptance_selects_positive_gamma_with_speedup(self):
        report = analyze_speculative_decoding(
            SpeculativeProfile(acceptance_rate=0.82, draft_to_target_latency_ratio=0.06, max_gamma=10)
        )
        self.assertTrue(report.speculative_beneficial)
        self.assertGreater(report.optimal_gamma, 1)
        self.assertGreater(report.best_speedup, 1.5)
        self.assertGreater(report.cost_savings_pct, 0.0)

    def test_very_low_acceptance_falls_back_to_autoregressive_gamma_zero(self):
        report = analyze_speculative_decoding(
            SpeculativeProfile(acceptance_rate=0.05, draft_to_target_latency_ratio=0.15, max_gamma=6)
        )
        self.assertFalse(report.speculative_beneficial)
        self.assertEqual(report.optimal_gamma, 0)
        self.assertAlmostEqual(report.best_speedup, 1.0)

    def test_empirical_trace_estimation(self):
        traces = [
            {"draft_tokens": ["a", "b", "c", "d"], "target_tokens": ["a", "b", "x", "d"]},
            {"draft_tokens": ["k", "m"], "target_tokens": ["k", "m"]},
        ]
        # Step 1: 2 accepted out of 3 evaluated; Step 2: 2 accepted out of 2 evaluated => 4/5 = 0.8
        alpha = estimate_acceptance_from_traces(traces)
        self.assertAlmostEqual(alpha, 0.8)

    def test_invalid_profile_or_traces_raise_error(self):
        with self.assertRaises(SpeculativeSimError):
            SpeculativeProfile(acceptance_rate=1.2)
        with self.assertRaises(SpeculativeSimError):
            estimate_acceptance_from_traces([])

    def test_cli_demo_and_input_with_traces(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        demo_out = json.loads(buf.getvalue())
        self.assertTrue(demo_out["high_acceptance"]["speculative_beneficial"])
        self.assertFalse(demo_out["low_acceptance"]["speculative_beneficial"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sim.json"
            p.write_text(
                json.dumps({
                    "profile": {"max_gamma": 6},
                    "traces": [{"draft_tokens": [1, 2, 3], "target_tokens": [1, 2, 3]}],
                }),
                encoding="utf-8",
            )
            out = io.StringIO()
            with redirect_stdout(out):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertGreater(json.loads(out.getvalue())["optimal_gamma"], 0)


if __name__ == "__main__":
    unittest.main()
