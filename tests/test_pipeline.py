from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_sr.pipeline import run_framework
from llm_sr.schema import RunConfig


class PipelineTests(unittest.TestCase):
    def test_template_pipeline_writes_expected_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_root = root / "resource" / "datasets" / "srsd" / "1_aging_csv"
            for split in ["train", "val", "test"]:
                split_dir = dataset_root / split
                split_dir.mkdir(parents=True, exist_ok=True)
                for target in ["Fe", "Hardness"]:
                    path = split_dir / f"{target}_fold_3.txt.csv"
                    path.write_text("0.1,0.2,0.3,0.04,0.1,0.2,0.3,0.4,3.5,0.05,10.0,0.8\n", encoding="utf-8")
            raw_csv = dataset_root.parent / "polymer_aging_data.csv"
            with raw_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sample", "w1", "w2", "w3", "w4", "v1", "v2", "v3", "v4", "XLD", "LC_antioxidant", "LC_plasticizer", "Max_ts", "Me", "Fe", "Modulus", "Hardness"])
                writer.writerow(["s1", 0.1, 0.2, 0.3, 0.04, 0.1, 0.2, 0.3, 0.4, 3.5, 0.05, 10.0, 1.0, 0.9, 0.8, 1.2, 80.0])

            config = RunConfig(target="Fe", fold=3, dataset_root=dataset_root, output_root=root / "out")
            run_dir = run_framework(config)
            self.assertTrue((run_dir / "run_config.json").exists())
            self.assertTrue((run_dir / "evidence_package.json").exists())
            self.assertTrue((run_dir / "candidate_pool.json").exists())
            payload = json.loads((run_dir / "selection_report.json").read_text(encoding="utf-8"))
            self.assertIn("recommended_candidates", payload)

    def test_qwen_pipeline_writes_refinement_history(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_root = root / "resource" / "datasets" / "srsd" / "1_aging_csv"
            for split in ["train", "val", "test"]:
                split_dir = dataset_root / split
                split_dir.mkdir(parents=True, exist_ok=True)
                path = split_dir / "Hardness_fold_3.txt.csv"
                path.write_text("0.1,0.2,0.3,0.04,0.1,0.2,0.3,0.4,3.5,0.05,10.0,80.0\n", encoding="utf-8")
            raw_csv = dataset_root.parent / "polymer_aging_data.csv"
            with raw_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sample", "w1", "w2", "w3", "w4", "v1", "v2", "v3", "v4", "XLD", "LC_antioxidant", "LC_plasticizer", "Max_ts", "Me", "Fe", "Modulus", "Hardness"])
                writer.writerow(["s1", 0.1, 0.2, 0.3, 0.04, 0.1, 0.2, 0.3, 0.4, 3.5, 0.05, 10.0, 1.0, 0.9, 0.8, 1.2, 80.0])

            initial = [
                {"candidate_id": "qwen_1", "target": "Hardness", "fold": 3, "skeleton": "weak", "rationale": "weak", "mechanisms": ["surface_oxidation"], "transforms": ["linear(w4)"], "expression": None, "parameters": {}, "source": "qwen"}
            ]
            refined = [
                {"candidate_id": "qwen_1", "target": "Hardness", "fold": 3, "skeleton": "strong", "rationale": "strong", "mechanisms": ["network_stiffening"], "transforms": ["linear(XLD)", "inv(v3)", "quadratic(w4)"], "expression": None, "parameters": {}, "source": "qwen"}
            ]

            with patch("llm_sr.pipeline.generate_candidates_from_llm") as first_call, patch("llm_sr.pipeline.request_candidates_with_retry") as refine_call:
                from llm_sr.schema import CandidateRecord
                first_call.return_value = [CandidateRecord(**initial[0])]
                refine_call.return_value = [CandidateRecord(**refined[0])]
                config = RunConfig(target="Hardness", fold=3, dataset_root=dataset_root, output_root=root / "out", provider="qwen", refinement_rounds=1)
                run_dir = run_framework(config)
                self.assertTrue((run_dir / "refinement_history.json").exists())
                history = json.loads((run_dir / "refinement_history.json").read_text(encoding="utf-8"))
                self.assertEqual(len(history), 1)


if __name__ == "__main__":
    unittest.main()
