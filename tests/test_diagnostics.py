from __future__ import annotations

import unittest

import numpy as np

from llm_sr.diagnostics import diagnose_candidates, select_candidates


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for value in np.linspace(1.0, 2.0, 8):
            rows.append([0.1, 0.2, 0.3, 0.04, 0.1, 0.2, 0.3, 0.4, value, 0.05, 10.0, 80.0 + value])
        self.train_matrix = np.asarray(rows, dtype=float)
        self.feature_ranges = {
            "w1": {"min": 0.1, "max": 0.1},
            "w2": {"min": 0.2, "max": 0.2},
            "w3": {"min": 0.3, "max": 0.3},
            "w4": {"min": 0.04, "max": 0.04},
            "v1": {"min": 0.1, "max": 0.1},
            "v2": {"min": 0.2, "max": 0.2},
            "v3": {"min": 0.3, "max": 0.3},
            "v4": {"min": 0.4, "max": 0.4},
            "XLD": {"min": 1.0, "max": 2.0},
            "LC_antioxidant": {"min": 0.05, "max": 0.05},
            "LC_plasticizer": {"min": 10.0, "max": 10.0},
        }

    def test_diagnose_expression_candidate(self):
        candidates = [
            {
                "candidate_id": "c1",
                "source": "manual",
                "skeleton": "linear stiffening backbone",
                "mechanisms": ["network_stiffening"],
                "transforms": ["linear(XLD)", "quadratic(w4)"],
                "expression": "5*XLD + 0.1*w4**2",
            }
        ]
        report = diagnose_candidates(candidates, "Hardness", self.train_matrix, self.feature_ranges)
        self.assertEqual(report["candidate_count"], 1)
        self.assertIn("score_breakdown", report["candidates"][0])
        self.assertIn("monotonicity_checks", report["candidates"][0])

    def test_diagnose_transform_candidate_fits_expression(self):
        candidates = [
            {
                "candidate_id": "c2",
                "source": "manual",
                "skeleton": "stiffening backbone",
                "mechanisms": ["network_stiffening"],
                "transforms": ["linear(XLD)", "bias"],
                "expression": None,
            }
        ]
        report = diagnose_candidates(
            candidates,
            "Hardness",
            self.train_matrix,
            self.feature_ranges,
            validation_matrix=self.train_matrix,
        )
        item = report["candidates"][0]
        self.assertEqual(item["status"], "symbolic_expression_fitted")
        self.assertIsNotNone(item["resolved_expression"])
        self.assertIn("validation", item["predictive_metrics"])

    def test_paper_symbol_aliases_are_supported(self):
        candidates = [
            {
                "candidate_id": "c3",
                "source": "manual",
                "skeleton": "paper symbol candidate",
                "mechanisms": ["network_stiffening"],
                "transforms": ["linear(XLD)", "inv(nu3)", "quadratic(omega4)"],
                "expression": None,
            }
        ]
        report = diagnose_candidates(
            candidates,
            "Hardness",
            self.train_matrix,
            self.feature_ranges,
            validation_matrix=self.train_matrix,
        )
        item = report["candidates"][0]
        self.assertEqual(item["fit_error"], None)
        self.assertEqual(item["status"], "symbolic_expression_fitted")

    def test_select_candidates_prefers_higher_score(self):
        report = {
            "candidates": [
                {
                    "candidate_id": "low",
                    "status": "symbolic_expression_present",
                    "motif_alignment_score": 0.5,
                    "score_breakdown": {"total_score": 9.0, "complexity_penalty": 5.0},
                    "predictive_metrics": {"validation": {"rmse": 2.0}, "train": {"rmse": 1.5}},
                },
                {
                    "candidate_id": "high",
                    "status": "symbolic_expression_present",
                    "motif_alignment_score": 1.5,
                    "score_breakdown": {"total_score": 1.5, "complexity_penalty": 1.0},
                    "predictive_metrics": {"validation": {"rmse": 1.0}, "train": {"rmse": 0.8}},
                },
            ]
        }
        selection = select_candidates(report)
        self.assertEqual(selection["recommended_candidates"][0]["candidate_id"], "high")


if __name__ == "__main__":
    unittest.main()
