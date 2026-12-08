from __future__ import annotations

import unittest

import numpy as np

from llm_sr.sr_baselines import compute_expression_complexity, verify_physics_and_domain


class SRBaselinesTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        n = 20
        self.x_train = np.column_stack(
            [
                rng.uniform(0.05, 0.14, n),  # w1
                rng.uniform(0.0, 0.05, n),   # w2
                rng.uniform(0.09, 0.24, n),  # w3
                rng.uniform(0.02, 0.07, n),  # w4
                rng.uniform(0.0, 0.13, n),   # v1
                rng.uniform(0.0, 0.05, n),   # v2
                rng.uniform(0.08, 0.24, n),  # v3
                rng.uniform(0.02, 0.06, n),  # v4
                rng.uniform(2.9, 4.1, n),    # XLD
                rng.uniform(0.01, 0.13, n),  # LC_antioxidant
                rng.uniform(7.0, 13.5, n),   # LC_plasticizer
            ]
        )

    def test_hardness_law_passes_physics_and_domain(self):
        expr = "33.94 + 12.63*XLD + 0.192/v3 - 127.35*w4 + 1180.94*w4**2"
        audit = verify_physics_and_domain(expr, self.x_train, target="Hardness")
        self.assertTrue(audit["parse_ok"])
        self.assertTrue(audit["domain_safe"])
        self.assertFalse(audit["any_violation"])
        statuses = {c["feature"]: c["status"] for c in audit["checks"]}
        self.assertEqual(statuses["XLD"], "satisfied")
        self.assertEqual(statuses["v3"], "satisfied")
        self.assertEqual(statuses["LC_plasticizer"], "neutral_absent")

    def test_fe_law_passes_physics_and_domain(self):
        expr = "0.157 + (2.44 - 0.35*w4 + 16.33*w4**2)/XLD - 1.15*w2"
        audit = verify_physics_and_domain(expr, self.x_train, target="Fe")
        self.assertTrue(audit["parse_ok"])
        self.assertTrue(audit["domain_safe"])
        self.assertFalse(audit["any_violation"])
        statuses = {c["feature"]: c["status"] for c in audit["checks"]}
        self.assertEqual(statuses["XLD"], "satisfied")
        self.assertEqual(statuses["LC_plasticizer"], "neutral_absent")

    def test_violating_monotonicity_is_detected(self):
        # Hardness decreasing in XLD violates literature prior
        expr = "100.0 - 5.0*XLD"
        audit = verify_physics_and_domain(expr, self.x_train, target="Hardness")
        self.assertTrue(audit["any_violation"])
        statuses = {c["feature"]: c["status"] for c in audit["checks"]}
        self.assertEqual(statuses["XLD"], "violated")

    def test_complexity_counts(self):
        comp = compute_expression_complexity("33.94 + 12.63*XLD + 0.192/v3", n_params=3)
        self.assertEqual(comp["symbol_count"], 2)
        self.assertEqual(comp["n_params"], 3)
        self.assertGreater(comp["operation_count"], 0)


if __name__ == "__main__":
    unittest.main()
