from __future__ import annotations

import numpy as np
import sympy as sp

from .data import FEATURE_COLUMNS
from .evidence import TARGET_PRIORS
from .fitting import EXPR_LOCALS, SYMBOLS, compute_metrics, evaluate_expression, fit_linear_candidate


def expression_diagnostics(expression: str, feature_matrix: np.ndarray) -> dict:
    expr = sp.sympify(expression, locals=EXPR_LOCALS)
    fn = sp.lambdify(tuple(SYMBOLS[name] for name in FEATURE_COLUMNS), expr, modules="numpy")
    columns = [feature_matrix[:, idx] for idx in range(feature_matrix.shape[1])]
    values = np.asarray(fn(*columns), dtype=float)
    finite = np.isfinite(values)
    return {
        "expression": expression,
        "finite_fraction": float(finite.mean()),
        "prediction_min": float(np.nanmin(values)),
        "prediction_max": float(np.nanmax(values)),
        "prediction_mean": float(np.nanmean(values)),
    }


def expression_complexity(expression: str) -> dict:
    expr = sp.sympify(expression, locals=EXPR_LOCALS)
    op_count = sp.count_ops(expr, visual=False)
    symbol_count = len(expr.free_symbols)
    return {
        "operation_count": int(op_count),
        "symbol_count": int(symbol_count),
        "complexity_score": float(op_count + 0.5 * symbol_count),
    }


def sampled_monotonicity(expression: str, feature_matrix: np.ndarray, feature_ranges: dict, target: str) -> dict:
    expr = sp.sympify(expression, locals=EXPR_LOCALS)
    base_point = {name: float(np.median(feature_matrix[:, idx])) for idx, name in enumerate(FEATURE_COLUMNS)}
    checks = []
    for prior in TARGET_PRIORS[target]:
        feature = prior["feature"]
        grid = np.linspace(feature_ranges[feature]["min"], feature_ranges[feature]["max"], 25)
        values = []
        for point in grid:
            inputs = dict(base_point)
            inputs[feature] = float(point)
            try:
                value = float(expr.evalf(subs={SYMBOLS[name]: inputs[name] for name in FEATURE_COLUMNS}))
            except Exception:
                value = np.nan
            values.append(value)
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        if finite.sum() < 2:
            checks.append(
                {
                    "feature": feature,
                    "expected_direction": prior["direction"],
                    "status": "insufficient_finite_samples",
                    "pass": False,
                }
            )
            continue
        diffs = np.diff(values[finite])
        tolerance = 1e-6
        if prior["direction"] == "increasing":
            passed = bool(np.all(diffs >= -tolerance))
        else:
            passed = bool(np.all(diffs <= tolerance))
        checks.append(
            {
                "feature": feature,
                "expected_direction": prior["direction"],
                "status": "checked",
                "pass": passed,
                "finite_fraction": float(finite.mean()),
            }
        )
    pass_rate = float(np.mean([item["pass"] for item in checks])) if checks else 0.0
    return {"checks": checks, "pass_rate": pass_rate}


def domain_safety_score(expression_diag: dict | None) -> float:
    if not expression_diag:
        return 0.0
    if expression_diag.get("error"):
        return 0.0
    finite_fraction = expression_diag.get("finite_fraction", 0.0)
    prediction_span = expression_diag.get("prediction_max", 0.0) - expression_diag.get("prediction_min", 0.0)
    return float(max(0.0, finite_fraction) * (1.0 if prediction_span > 0 else 0.5))


def motif_alignment(candidate: dict, target: str) -> float:
    expected = {item["feature"] for item in TARGET_PRIORS[target]}
    text = " ".join(candidate["transforms"] + candidate["mechanisms"] + [candidate["skeleton"]]).lower()
    score = 0.0
    if "xld" in text and "XLD" in expected:
        score += 1.0
    if target == "Hardness" and "v3" in text:
        score += 1.0
    if target == "Fe" and "plasticizer" in text:
        score += 1.0
    if "w4" in text:
        score += 0.5
    return score


def skeleton_complexity(candidate: dict) -> float:
    return float(len(candidate.get("transforms", [])) + 0.5 * len(candidate.get("mechanisms", [])))


def predictive_score(metrics: dict | None) -> float:
    if not metrics:
        return 0.0
    rmse = metrics.get("rmse")
    if rmse is None:
        return 0.0
    return float(1.0 / (1.0 + max(0.0, rmse)))


def aggregate_candidate_score(candidate: dict, motif_score: float, expression_diag: dict | None, monotonicity: dict | None, complexity: dict | None, predictive_metrics: dict | None) -> dict:
    domain_score = domain_safety_score(expression_diag)
    monotonicity_score = 0.0 if monotonicity is None else monotonicity.get("pass_rate", 0.0)
    validation_metrics = None if predictive_metrics is None else predictive_metrics.get("validation")
    train_metrics = None if predictive_metrics is None else predictive_metrics.get("train")
    predictive_component = predictive_score(validation_metrics) or predictive_score(train_metrics)
    complexity_penalty = skeleton_complexity(candidate)
    if complexity is not None:
        complexity_penalty += 0.1 * complexity.get("complexity_score", 0.0)
    total = 3.0 * predictive_component + 2.0 * motif_score + 1.5 * monotonicity_score + domain_score - 0.2 * complexity_penalty
    return {
        "predictive_score": float(predictive_component),
        "motif_score": float(motif_score),
        "monotonicity_score": float(monotonicity_score),
        "domain_score": float(domain_score),
        "complexity_penalty": float(complexity_penalty),
        "total_score": float(total),
    }


def diagnose_candidates(candidates: list[dict], target: str, train_matrix: np.ndarray, feature_ranges: dict, validation_matrix: np.ndarray | None = None) -> dict:
    feature_matrix = train_matrix[:, :-1]
    diagnostics = []
    for candidate in candidates:
        fitted_payload = None
        expr_diag = None
        complexity = None
        monotonicity = None
        predictive_metrics = None
        expression = candidate.get("expression")
        parameters = candidate.get("parameters", {})
        if expression is None:
            fitted_payload = fit_linear_candidate(candidate, train_matrix)
            if fitted_payload.get("error") is None:
                expression = fitted_payload["expression"]
                parameters = fitted_payload["parameters"]
        if expression:
            try:
                expr_diag = expression_diagnostics(expression, feature_matrix)
                complexity = expression_complexity(expression)
                monotonicity = sampled_monotonicity(expression, feature_matrix, feature_ranges, target)
                predictive_metrics = {
                    "train": compute_metrics(train_matrix[:, -1], evaluate_expression(expression, feature_matrix))
                }
                if validation_matrix is not None:
                    predictive_metrics["validation"] = compute_metrics(
                        validation_matrix[:, -1],
                        evaluate_expression(expression, validation_matrix[:, :-1]),
                    )
            except Exception as exc:
                expr_diag = {"error": str(exc)}
        motif_score = motif_alignment(candidate, target)
        score_breakdown = aggregate_candidate_score(candidate, motif_score, expr_diag, monotonicity, complexity, predictive_metrics)
        if expression and candidate.get("expression"):
            status = "symbolic_expression_present"
        elif expression:
            status = "symbolic_expression_fitted"
        else:
            status = "skeleton_only"
        diagnostics.append(
            {
                "candidate_id": candidate["candidate_id"],
                "source": candidate["source"],
                "skeleton": candidate["skeleton"],
                "mechanisms": candidate["mechanisms"],
                "transforms": candidate["transforms"],
                "fit_error": None if fitted_payload is None else fitted_payload.get("error"),
                "resolved_expression": expression,
                "resolved_parameters": parameters,
                "fitted_basis_terms": None if fitted_payload is None else fitted_payload.get("basis_terms"),
                "predictive_metrics": predictive_metrics,
                "motif_alignment_score": motif_score,
                "expression_diagnostics": expr_diag,
                "expression_complexity": complexity,
                "monotonicity_checks": monotonicity,
                "score_breakdown": score_breakdown,
                "status": status,
            }
        )
    return {
        "target": target,
        "candidate_count": len(diagnostics),
        "framework_mode": "paper_aligned_scaffold_with_numeric_fitting",
        "diagnostic_policy": {
            "components": ["predictive_adequacy", "motif_alignment", "domain_safety", "monotonicity_sampling", "complexity_penalty"],
            "selection_goal": "prefer candidates with strong validation accuracy, physical alignment, numerical stability, and compact structure",
        },
        "candidates": diagnostics,
    }


def select_candidates(diagnostic_report: dict) -> dict:
    def metric_or_inf(item: dict, split: str) -> float:
        metrics = item.get("predictive_metrics") or {}
        split_metrics = metrics.get(split) or {}
        return float(split_metrics.get("rmse", float("inf")))

    ranked = sorted(
        diagnostic_report["candidates"],
        key=lambda item: (
            item["status"] == "skeleton_only",
            metric_or_inf(item, "validation"),
            metric_or_inf(item, "train"),
            -item["score_breakdown"]["total_score"],
            item["score_breakdown"]["complexity_penalty"],
        )
    )
    return {
        "selection_policy": "rank by validation RMSE first, then physical alignment, stability, and compactness",
        "recommended_candidates": ranked[:3],
    }
