from __future__ import annotations

import json
import random
from typing import Callable

from .provider import call_openai_compatible, extract_json_block, get_api_key
from .schema import CandidateRecord, RunConfig


TARGET_TEMPLATES = {
    "Fe": [
        {
            "skeleton": "inverse network term plus oxidation correction",
            "rationale": "Fe should decrease with tighter crosslinking while retaining oxidation-sensitive modifiers.",
            "mechanisms": ["network_constraint", "oxidative_embrittlement"],
            "transforms": ["inv(XLD)", "linear(w2)", "nonlinear(w4)"],
        },
        {
            "skeleton": "affine oxidation backbone scaled by inverse crosslink density",
            "rationale": "Use inverse XLD as the dominant elasticity term with additive chemistry-aware penalties.",
            "mechanisms": ["entropic_elasticity", "oxidation_penalty"],
            "transforms": ["inv(XLD)", "linear(w4)", "bias"],
        },
        {
            "skeleton": "plasticizer-assisted extension opposed by crosslinking",
            "rationale": "Fe benefits from lubricating additives but is still dominated by network tightening.",
            "mechanisms": ["plasticizer_lubrication", "crosslink_opposition"],
            "transforms": ["linear(LC_plasticizer)", "inv(XLD)", "interaction(w4,XLD)"],
        },
    ],
    "Hardness": [
        {
            "skeleton": "linear stiffening backbone with saturation correction",
            "rationale": "Hardness should rise with XLD while oxidative spectral terms provide nonlinear modulation.",
            "mechanisms": ["network_stiffening", "oxidative_saturation"],
            "transforms": ["linear(XLD)", "inv(v3)", "quadratic(w4)"],
        },
        {
            "skeleton": "crosslink-dominant backbone with oxidation curvature",
            "rationale": "Represent hardness as a strong structural term plus one chemically responsive curvature term.",
            "mechanisms": ["crosslink_density", "surface_oxidation"],
            "transforms": ["linear(XLD)", "quadratic(w4)", "bias"],
        },
        {
            "skeleton": "stiffening trend with unsaturation decay penalty",
            "rationale": "Double-bond depletion and network tightening jointly explain hardness growth during aging.",
            "mechanisms": ["double_bond_consumption", "network_tightening"],
            "transforms": ["linear(XLD)", "log_or_inv(v3)", "linear(w4)"],
        },
    ],
}


def load_manual_candidates(config: RunConfig) -> list[CandidateRecord]:
    if config.manual_candidates is None:
        return []
    payload = json.loads(config.manual_candidates.read_text(encoding="utf-8"))
    records = []
    for index, item in enumerate(payload, start=1):
        records.append(
            CandidateRecord(
                candidate_id=f"manual_{index}",
                target=config.target,
                fold=config.fold,
                skeleton=item["skeleton"],
                rationale=item["rationale"],
                mechanisms=item.get("mechanisms", []),
                transforms=item.get("transforms", []),
                expression=item.get("expression"),
                parameters=item.get("parameters", {}),
                source="manual",
            )
        )
    return records


def generate_candidates(config: RunConfig) -> list[CandidateRecord]:
    manual = load_manual_candidates(config)
    if manual:
        return manual

    if config.provider == "qwen":
        raise RuntimeError("Qwen generation requires the system and user prompts. Use generate_candidates_from_llm.")
    if config.provider != "template":
        raise ValueError(f"Unsupported provider: {config.provider}")

    random.seed(config.seed)
    templates = TARGET_TEMPLATES[config.target][:]
    records = []
    for index in range(config.candidate_count):
        template = templates[index % len(templates)]
        candidate_id = f"template_{index + 1}"
        records.append(
            CandidateRecord(
                candidate_id=candidate_id,
                target=config.target,
                fold=config.fold,
                skeleton=template["skeleton"],
                rationale=template["rationale"],
                mechanisms=template["mechanisms"],
                transforms=template["transforms"],
                expression=None,
                source="template",
            )
        )
    return records


def build_candidate_request(target: str, fold: int, candidate_count: int, evidence_package: dict) -> str:
    return (
        f"Generate {candidate_count} symbolic regression candidates for target {target} on fold {fold}.\n"
        "Return JSON only as an array.\n"
        "Each item must contain keys: skeleton, rationale, mechanisms, transforms.\n"
        "mechanisms and transforms must be arrays of short strings.\n"
        "Optional fields: expression, parameters.\n"
        "Do not invent benchmark metadata.\n"
        f"Expected motifs: {', '.join(evidence_package['expected_motifs'])}.\n"
        "Use the provided target priors and prefer compact, materials-aware candidates."
    )


def build_refinement_request(target: str, candidate_count: int, evidence_package: dict, diagnostic_report: dict) -> str:
    failing_notes = []
    for item in diagnostic_report.get("candidates", []):
        breakdown = item.get("score_breakdown", {})
        monotonicity = item.get("monotonicity_checks")
        if monotonicity and monotonicity.get("pass_rate", 0.0) < 1.0:
            failing_notes.append(f"{item['candidate_id']} failed some monotonicity checks")
        if breakdown.get("motif_score", 0.0) < 1.0:
            failing_notes.append(f"{item['candidate_id']} weak motif alignment")
    failure_text = "; ".join(failing_notes[:6]) if failing_notes else "improve compactness and physical alignment"
    return (
        f"Refine the symbolic regression candidate pool for target {target}.\n"
        f"Return {candidate_count} JSON candidates with keys skeleton, rationale, mechanisms, transforms, optional expression, optional parameters.\n"
        f"Preserve alignment with expected motifs: {', '.join(evidence_package['expected_motifs'])}.\n"
        f"Address the following diagnostic weaknesses: {failure_text}.\n"
        "Return JSON only."
    )


def normalize_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        parts = [part.strip() for part in value.replace(";", ",").split(",")]
        return [part for part in parts if part]
    return [str(value).strip()]


def normalize_candidate_item(item: dict) -> dict:
    skeleton = str(item.get("skeleton", "")).strip()
    rationale = str(item.get("rationale", item.get("reason", ""))).strip()
    mechanisms = normalize_list(item.get("mechanisms"))
    transforms = normalize_list(item.get("transforms"))
    expression = item.get("expression")
    if expression is not None:
        expression = str(expression).strip() or None
    parameters = item.get("parameters", {})
    if not isinstance(parameters, dict):
        parameters = {}
    return {
        "skeleton": skeleton,
        "rationale": rationale,
        "mechanisms": mechanisms,
        "transforms": transforms,
        "expression": expression,
        "parameters": parameters,
    }


def deduplicate_records(records: list[CandidateRecord], candidate_count: int) -> list[CandidateRecord]:
    deduped = []
    seen = set()
    for record in records:
        key = (
            record.skeleton.strip().lower(),
            tuple(item.lower() for item in record.transforms),
            (record.expression or "").strip().lower(),
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(record)
        if len(deduped) >= candidate_count:
            break
    return deduped


def ensure_minimum_candidates(records: list[CandidateRecord], config: RunConfig) -> list[CandidateRecord]:
    if len(records) >= config.candidate_count:
        return records[: config.candidate_count]
    templates = generate_candidates(RunConfig(
        target=config.target,
        fold=config.fold,
        dataset_root=config.dataset_root,
        output_root=config.output_root,
        provider="template",
        model=config.model,
        api_base=config.api_base,
        api_key_env=config.api_key_env,
        seed=config.seed,
        candidate_count=config.candidate_count,
        llm_retries=config.llm_retries,
        refinement_rounds=config.refinement_rounds,
        manual_candidates=config.manual_candidates,
    ))
    return deduplicate_records(records + templates, config.candidate_count)


def parse_llm_candidates(raw_text: str, config: RunConfig) -> list[CandidateRecord]:
    json_text = extract_json_block(raw_text)
    payload = json.loads(json_text)
    if isinstance(payload, dict):
        payload = payload.get("candidates", [])
    records = []
    for index, item in enumerate(payload, start=1):
        normalized = normalize_candidate_item(item)
        if not normalized["skeleton"] or not normalized["rationale"]:
            continue
        records.append(
            CandidateRecord(
                candidate_id=f"qwen_{index}",
                target=config.target,
                fold=config.fold,
                skeleton=normalized["skeleton"],
                rationale=normalized["rationale"],
                mechanisms=normalized["mechanisms"],
                transforms=normalized["transforms"],
                expression=normalized["expression"],
                parameters=normalized["parameters"],
                source="qwen",
            )
        )
    return deduplicate_records(records, config.candidate_count)


def request_candidates_with_retry(config: RunConfig, system_prompt: str, user_prompt: str, llm_callable: Callable[..., str] = call_openai_compatible) -> list[CandidateRecord]:
    api_key = get_api_key(config.api_key_env)
    last_error = None
    for attempt in range(1, config.llm_retries + 1):
        try:
            raw_text = llm_callable(
                api_base=config.api_base,
                api_key=api_key,
                model=config.model,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.3 if attempt > 1 else 0.7,
            )
            records = parse_llm_candidates(raw_text, config)
            if records:
                return ensure_minimum_candidates(records, config)
            last_error = RuntimeError("No valid candidates parsed from LLM response")
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Failed to obtain valid candidates after {config.llm_retries} attempts: {last_error}")


def generate_candidates_from_llm(config: RunConfig, system_prompt: str, evidence_package: dict, llm_callable: Callable[..., str] = call_openai_compatible) -> list[CandidateRecord]:
    user_prompt = build_candidate_request(config.target, config.fold, config.candidate_count, evidence_package)
    return request_candidates_with_retry(config, system_prompt, user_prompt, llm_callable=llm_callable)
