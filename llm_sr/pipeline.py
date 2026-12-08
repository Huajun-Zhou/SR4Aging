from __future__ import annotations

import json
from pathlib import Path

from .data import build_split_summary, load_raw_dataset, load_split_matrix, observed_feature_ranges
from .diagnostics import diagnose_candidates, select_candidates
from .evidence import build_evidence_package
from .generator import build_refinement_request, generate_candidates, generate_candidates_from_llm, request_candidates_with_retry
from .prompting import build_system_prompt
from .schema import RunConfig


def write_json(path: Path, payload: dict | list):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_framework(config: RunConfig) -> Path:
    run_dir = config.output_root / f"{config.target.lower()}_fold_{config.fold}"
    raw_df = load_raw_dataset(config.dataset_root.parent)
    split_summary = build_split_summary(config.dataset_root, config.target, config.fold)
    feature_ranges = observed_feature_ranges(raw_df)
    evidence = build_evidence_package(config.target, feature_ranges, split_summary)
    prompt = build_system_prompt(evidence)
    if config.provider == "qwen":
        candidate_records = generate_candidates_from_llm(config, prompt, evidence)
    else:
        candidate_records = generate_candidates(config)
    candidates = [record.to_dict() for record in candidate_records]
    train_matrix = load_split_matrix(config.dataset_root, config.target, config.fold, "train")
    validation_matrix = load_split_matrix(config.dataset_root, config.target, config.fold, "val")
    diagnostics = diagnose_candidates(candidates, config.target, train_matrix, feature_ranges, validation_matrix=validation_matrix)
    selection = select_candidates(diagnostics)
    refinement_history = []

    if config.provider == "qwen":
        for round_index in range(config.refinement_rounds):
            refinement_prompt = build_refinement_request(config.target, config.candidate_count, evidence, diagnostics)
            refined_records = request_candidates_with_retry(config, prompt, refinement_prompt)
            refined_candidates = [record.to_dict() for record in refined_records]
            refined_diagnostics = diagnose_candidates(refined_candidates, config.target, train_matrix, feature_ranges, validation_matrix=validation_matrix)
            refined_selection = select_candidates(refined_diagnostics)
            refinement_history.append(
                {
                    "round": round_index + 1,
                    "user_prompt": refinement_prompt,
                    "candidate_pool": refined_candidates,
                    "diagnostic_report": refined_diagnostics,
                    "selection_report": refined_selection,
                }
            )
            if refined_selection["recommended_candidates"]:
                old_score = selection["recommended_candidates"][0]["score_breakdown"]["total_score"] if selection["recommended_candidates"] else float("-inf")
                new_score = refined_selection["recommended_candidates"][0]["score_breakdown"]["total_score"]
                if new_score >= old_score:
                    candidates = refined_candidates
                    diagnostics = refined_diagnostics
                    selection = refined_selection

    write_json(run_dir / "run_config.json", config.to_dict())
    write_json(run_dir / "evidence_package.json", evidence)
    (run_dir / "system_prompt.txt").write_text(prompt, encoding="utf-8")
    write_json(run_dir / "candidate_pool.json", candidates)
    write_json(run_dir / "diagnostic_report.json", diagnostics)
    write_json(run_dir / "selection_report.json", selection)
    if refinement_history:
        write_json(run_dir / "refinement_history.json", refinement_history)
    return run_dir
