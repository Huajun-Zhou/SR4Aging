from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.schema import RunConfig
from llm_sr import run_framework


def build_parser():
    parser = argparse.ArgumentParser(description="Run the paper-aligned LLM-SR framework scaffold")
    parser.add_argument("--target", choices=["Fe", "Hardness"], required=True)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--dataset-root", default=str(ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"))
    parser.add_argument("--output-root", default=str(ROOT / "paper_artifacts" / "framework"))
    parser.add_argument("--provider", default="template")
    parser.add_argument("--model", default="qwen3-max")
    parser.add_argument("--api-base", default="https://dashscope.aliyuncs.com/compatible-mode/v1")
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--candidate-count", type=int, default=8)
    parser.add_argument("--llm-retries", type=int, default=3)
    parser.add_argument("--refinement-rounds", type=int, default=1)
    parser.add_argument("--manual-candidates")
    return parser


def main():
    args = build_parser().parse_args()
    config = RunConfig(
        target=args.target,
        fold=args.fold,
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        provider=args.provider,
        model=args.model,
        api_base=args.api_base,
        api_key_env=args.api_key_env,
        seed=args.seed,
        candidate_count=args.candidate_count,
        llm_retries=args.llm_retries,
        refinement_rounds=args.refinement_rounds,
        manual_candidates=None if args.manual_candidates is None else Path(args.manual_candidates),
    )
    run_dir = run_framework(config)
    print(json.dumps({"run_dir": str(run_dir)}, indent=2))


if __name__ == "__main__":
    main()
