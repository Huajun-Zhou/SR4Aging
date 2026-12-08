from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from llm_sr.generator import parse_llm_candidates, request_candidates_with_retry
from llm_sr.provider import extract_json_block
from llm_sr.schema import RunConfig


class ProviderParsingTests(unittest.TestCase):
    def test_extract_json_block_from_fenced_response(self):
        text = """```json
        [{"skeleton": "demo"}]
        ```"""
        self.assertEqual(extract_json_block(text), '[{"skeleton": "demo"}]')

    def test_parse_llm_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = RunConfig(
                target="Fe",
                fold=3,
                dataset_root=Path(tmpdir),
                output_root=Path(tmpdir),
            )
            raw = json.dumps(
                [
                    {
                        "skeleton": "inverse network term",
                        "rationale": "physics-aware candidate",
                        "mechanisms": ["network_constraint"],
                        "transforms": ["inv(XLD)"],
                    }
                ]
            )
            candidates = parse_llm_candidates(raw, config)
            self.assertEqual(len(candidates), 1)
            self.assertEqual(candidates[0].candidate_id, "qwen_1")
            self.assertEqual(candidates[0].target, "Fe")

    def test_retry_and_deduplicate_candidates(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.environ["DASHSCOPE_API_KEY"] = "dummy"
            config = RunConfig(
                target="Fe",
                fold=3,
                dataset_root=Path(tmpdir),
                output_root=Path(tmpdir),
                provider="qwen",
                candidate_count=2,
                llm_retries=2,
            )
            calls = {"count": 0}

            def fake_llm(**kwargs):
                calls["count"] += 1
                if calls["count"] == 1:
                    return "not json"
                return json.dumps([
                    {
                        "skeleton": "inverse network term",
                        "rationale": "physics-aware candidate",
                        "mechanisms": ["network_constraint"],
                        "transforms": ["inv(XLD)"],
                    },
                    {
                        "skeleton": "inverse network term",
                        "rationale": "physics-aware candidate",
                        "mechanisms": ["network_constraint"],
                        "transforms": ["inv(XLD)"],
                    },
                ])

            records = request_candidates_with_retry(config, "system", "user", llm_callable=fake_llm)
            self.assertEqual(calls["count"], 2)
            self.assertEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
