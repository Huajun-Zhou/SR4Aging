from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import platform
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import sympy as sp
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import FEATURE_COLUMNS, load_split_matrix
from llm_sr.evidence import TARGET_PRIORS
from llm_sr.provider import extract_json_block
from llm_sr.sr_baselines import (
    compute_expression_complexity,
    compute_regression_metrics,
    compute_train_feature_ranges,
    eval_compiled,
    safe_compile_expression,
    verify_physics_and_domain,
)

DATASET_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"
OUT_ROOT = ROOT / "paper_artifacts" / "revision" / "llm_ablation"


# ---------------------------------------------------------------------------
# Prompt Templates (Saved Verbatim for SI Reproducibility)
# ---------------------------------------------------------------------------

def build_no_prior_system_prompt(target: str, feature_names: list[str], train_ranges: dict) -> str:
    range_lines = "\n".join(
        f"- {name}: min={train_ranges[name]['min']:.5g}, max={train_ranges[name]['max']:.5g}, mean={train_ranges[name]['mean']:.5g}"
        for name in feature_names
    )
    return (
        f"You are a symbolic regression assistant modeling tabular target '{target}' from numerical features.\n"
        "You have NO domain-specific physical priors for this task.\n\n"
        f"Available input variables (observed training ranges):\n{range_lines}\n\n"
        "Allowed mathematical operations for basis terms: +, -, *, /, **2, exp(), log(), sin(), cos().\n"
        "Propose compact symbolic regression models represented as linear combinations of 1 to 5 basis expressions "
        "(an intercept beta_0 is added automatically, and linear weights beta_j will be fitted by least squares on training data).\n\n"
        "Return ONLY a valid JSON array of candidate objects. Each object MUST contain:\n"
        '- "id": short string identifier\n'
        '- "basis_terms": array of 1 to 5 valid SymPy/Python arithmetic expressions using ONLY the listed variable names '
        '(e.g., ["w1", "w1*v3", "log(w3)"])\n'
        '- "rationale": one-sentence justification\n'
        "Do NOT include numerical regression weights inside basis_terms (fitting is done numerically on the training split).\n"
        "Avoid dividing by variables whose training minimum is 0 (such as w2, v1, v2) or taking log() of non-positive variables."
    )


def build_physics_guided_system_prompt(target: str, feature_names: list[str], train_ranges: dict, priors: list[dict]) -> str:
    range_lines = "\n".join(
        f"- {name}: min={train_ranges[name]['min']:.5g}, max={train_ranges[name]['max']:.5g}, mean={train_ranges[name]['mean']:.5g}"
        for name in feature_names
    )
    prior_lines = "\n".join(
        f"- {p['feature']}: expected trend is {p['direction']} with respect to {target} ({p['mechanism']})"
        for p in priors
    )
    return (
        f"You are an expert computational materials scientist performing Physics-Guided Symbolic Regression for polybutadiene (PB) thermo-oxidative aging (target: {target}).\n\n"
        "## 1. Domain Variable Semantics (Literature Context)\n"
        "- w1, w2: Surface IR 2914 and 2840 cm^-1 (C-H backbone stretching; note w2 can be 0 on some samples)\n"
        "- w3: Surface IR 964 cm^-1 (cis-1,4 C=C unsaturation; decreases during aging)\n"
        "- w4: Surface IR 1736 cm^-1 (carbonyl C=O oxidation products)\n"
        "- v1, v2: Cross-section IR 2914 and 2840 cm^-1 (C-H stretch; note v1, v2 can be 0 on some samples)\n"
        "- v3: Cross-section IR 964 cm^-1 (bulk cis-1,4 C=C unsaturation)\n"
        "- v4: Cross-section IR 1736 cm^-1 (bulk carbonyl C=O oxidation)\n"
        "- XLD: Crosslink density measured by low-field NMR (mol/L; increases as network tightens)\n"
        "- LC_antioxidant: Residual antioxidant content (mg/g)\n"
        "- LC_plasticizer: Residual plasticizer content (mg/g)\n\n"
        f"Observed training-split ranges (strictly training data only):\n{range_lines}\n\n"
        "## 2. Literature-Grounded Soft Monotonicity Priors\n"
        "These directional trends serve as physics-guided priors checked automatically by executable code over the training domain; "
        "models violating these directions or exhibiting numerical singularities are penalized or rejected during screening:\n"
        f"{prior_lines}\n\n"
        "## 3. Five Guiding Principles\n"
        "1. Physical Monotonicity: Prefer forms whose partial derivatives respect the literature directional priors over the training domain.\n"
        "2. Non-Periodic Smooth Operators: Restrict operations to {+, -, *, /, **2, exp(), log()}. Do NOT use periodic functions (sin, cos) for non-periodic aging.\n"
        "3. Modular Structure: Favor additive or ratio combinations separating dominant network effects from secondary oxidative/compositional modifiers.\n"
        "4. Parsimony (Occam's Razor): Keep models compact (1 to 4 basis terms, low algebraic depth) to prevent overfitting under small sample sizes.\n"
        "5. Numerical Fitting & Domain Safety: Provide symbolic basis_terms only (intercept and linear coefficients are fitted numerically on the training split); "
        "never place zero-valued variables (w2, v1, v2) inside denominators or log().\n\n"
        "Return ONLY a valid JSON array of candidate objects. Each object MUST contain:\n"
        '- "id": short string identifier\n'
        '- "basis_terms": array of 1 to 4 valid SymPy/Python expressions using ONLY the listed variable names\n'
        '- "rationale": one-sentence physicochemical justification\n'
    )


def build_initial_user_prompt(target: str, n_candidates: int, physics_guided: bool) -> str:
    if physics_guided:
        return (
            f"Propose {n_candidates} diverse, compact, physically plausible symbolic candidate models for target '{target}'. "
            "Cover a range of complexities from 1 to 4 basis terms (including simple linear/inverse/logarithmic/exponential/ratio and quadratic modifier candidates). "
            "Return ONLY the JSON array."
        )
    return (
        f"Propose {n_candidates} diverse symbolic regression candidate models for target '{target}' "
        "using 1 to 5 basis terms per candidate. Return ONLY the JSON array."
    )


def build_refinement_user_prompt(
    target: str,
    n_candidates: int,
    round_idx: int,
    diagnostics: list[dict],
    physics_guided: bool,
) -> str:
    summary_items = []
    for item in diagnostics[:8]:
        entry = {
            "id": item["id"],
            "basis_terms": item["basis_terms"],
            "fitted_expression": item.get("expression"),
            "train_rmse": round(item["train_metrics"]["rmse"], 5) if item.get("train_metrics") else None,
            "inner_cv_rmse": round(item["inner_cv_rmse"], 5) if item.get("inner_cv_rmse") is not None and math.isfinite(item["inner_cv_rmse"]) else None,
            "val_rmse": round(item["val_metrics"]["rmse"], 5) if item.get("val_metrics") else None,
            "complexity_ops": (item.get("complexity") or {}).get("operation_count"),
            "error": item.get("error"),
        }
        if physics_guided and item.get("physics_audit"):
            pa = item["physics_audit"]
            entry["domain_safe"] = pa.get("domain_safe")
            entry["monotonicity_pass_rate"] = pa.get("monotonicity_pass_rate")
            entry["violated_priors"] = [c["feature"] for c in pa.get("checks", []) if c["status"] == "violated"]
        summary_items.append(entry)

    feedback_json = json.dumps(summary_items, indent=2)
    if physics_guided:
        return (
            f"Refinement round {round_idx} for target '{target}'.\n"
            "Below is the machine-readable diagnostic feedback from fitting and evaluating the previous candidates on the training and validation splits:\n"
            f"{feedback_json}\n\n"
            f"Propose {n_candidates} NEW or IMPROVED candidate models (avoid exact duplicates). "
            "Fix any monotonicity violations or domain instabilities, prune low-contribution terms to improve inner-CV and validation RMSE, "
            "and explore promising compact variations of the best-performing motifs. Return ONLY the JSON array."
        )
    return (
        f"Refinement round {round_idx} for target '{target}'.\n"
        "Below is the diagnostic feedback from fitting and evaluating the previous candidates on the training and validation splits:\n"
        f"{feedback_json}\n\n"
        f"Propose {n_candidates} NEW or IMPROVED candidate models (avoid exact duplicates) to reduce validation and cross-validation RMSE. "
        "Return ONLY the JSON array."
    )


# ---------------------------------------------------------------------------
# Candidate Fitting, Diagnostics & OpenAI-Compatible API Call
# ---------------------------------------------------------------------------

def call_llm_api(
    *,
    api_base: str,
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    seed: int | None = None,
    timeout: int = 240,
) -> tuple[str, dict]:
    url = f"{api_base.rstrip('/')}/chat/completions"
    payload: dict = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if seed is not None:
        payload["seed"] = seed

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"URL error: {exc.reason}") from exc

    content = body["choices"][0]["message"]["content"]
    meta = {
        "response_model": body.get("model", model),
        "usage": body.get("usage", {}),
        "finish_reason": body["choices"][0].get("finish_reason"),
    }
    return content, meta


def parse_candidates_json(raw_text: str) -> list[dict]:
    block = extract_json_block(raw_text)
    data = json.loads(block)
    if isinstance(data, dict):
        data = data.get("candidates", [])
    cleaned = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        terms = item.get("basis_terms") or item.get("transforms") or []
        if isinstance(terms, str):
            terms = [t.strip() for t in terms.split(",") if t.strip()]
        terms = [str(t).strip().replace("^", "**") for t in terms if str(t).strip() and str(t).strip() != "1"]
        if not terms:
            continue
        cleaned.append(
            {
                "id": str(item.get("id", f"cand_{idx}")),
                "basis_terms": terms[:6],
                "rationale": str(item.get("rationale", "")).strip(),
            }
        )
    return cleaned


def evaluate_basis_candidate(
    cand: dict,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    target: str,
    physics_guided: bool,
    feature_names: list[str] | None = None,
    priors: list[dict] | None = None,
    seed: int = 0,
    parsimony_mode: str = "additive",
) -> dict:
    names = feature_names or FEATURE_COLUMNS
    y_std = max(float(np.std(y_train)), 1e-8)
    basis_terms = cand["basis_terms"]
    if physics_guided:
        # Enforce non-periodic operator rule in code as well
        for t in basis_terms:
            if re.search(r"\b(sin|cos|tan)\b", t):
                return {**cand, "error": "forbidden_periodic_operator", "selection_loss": float("inf")}

    # Compile and evaluate basis matrix on train and val
    sym_exprs = []
    tr_cols = [np.ones(x_train.shape[0], dtype=float)]
    va_cols = [np.ones(x_val.shape[0], dtype=float)]
    seen = set()
    for term_str in basis_terms:
        try:
            expr, fn = safe_compile_expression(term_str, names)
            if not expr.free_symbols:
                continue
            key = sp.srepr(expr)
            if key in seen:
                continue
            v_tr = eval_compiled(fn, x_train)
            v_va = eval_compiled(fn, x_val)
            if not np.isfinite(v_tr).all() or not np.isfinite(v_va).all() or np.std(v_tr) < 1e-10:
                return {**cand, "error": f"non_finite_or_constant_basis:{term_str}", "selection_loss": float("inf")}
            seen.add(key)
            sym_exprs.append(expr)
            tr_cols.append(v_tr)
            va_cols.append(v_va)
        except Exception as exc:
            return {**cand, "error": f"parse_or_eval_error:{term_str}:{exc}", "selection_loss": float("inf")}

    if not sym_exprs:
        return {**cand, "error": "no_valid_basis_terms", "selection_loss": float("inf")}

    X_tr = np.column_stack(tr_cols)
    X_va = np.column_stack(va_cols)

    # Stabilized OLS strictly on train
    gram = X_tr.T @ X_tr
    reg = np.eye(gram.shape[0]) * 1e-9
    reg[0, 0] = 0.0
    try:
        beta = np.linalg.solve(gram + reg, X_tr.T @ y_train)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(X_tr, y_train, rcond=None)
    if not np.isfinite(beta).all() or np.any(np.abs(beta) > 1e6):
        return {**cand, "error": "coefficient_overflow", "selection_loss": float("inf")}

    pred_tr = X_tr @ beta
    pred_va = X_va @ beta
    tr_metrics = compute_regression_metrics(y_train, pred_tr)
    va_metrics = compute_regression_metrics(y_val, pred_va)

    # Inner 5-fold CV strictly inside train
    kf = KFold(n_splits=min(5, len(y_train)), shuffle=False)
    cv_rmses = []
    for tr_i, va_i in kf.split(X_tr):
        g = X_tr[tr_i].T @ X_tr[tr_i]
        r = np.eye(g.shape[0]) * 1e-9
        r[0, 0] = 0.0
        try:
            b_cv = np.linalg.solve(g + r, X_tr[tr_i].T @ y_train[tr_i])
        except np.linalg.LinAlgError:
            b_cv, _, _, _ = np.linalg.lstsq(X_tr[tr_i], y_train[tr_i], rcond=None)
        p_cv = X_tr[va_i] @ b_cv
        cv_rmses.append(compute_regression_metrics(y_train[va_i], p_cv)["rmse"])
    inner_cv_rmse = float(np.mean(cv_rmses))

    # Build symbolic expression
    fitted_terms = [sp.Float(float(beta[0]), 6)]
    for c_val, expr in zip(beta[1:], sym_exprs):
        fitted_terms.append(sp.Float(float(c_val), 6) * expr)
    full_expr = sp.Add(*fitted_terms)
    expr_str = sp.sstr(full_expr)

    comp = compute_expression_complexity(expr_str, n_params=len(beta), feature_names=names)
    phys = verify_physics_and_domain(
        expr_str,
        x_train,
        target=target,
        feature_names=names,
        priors=priors,
        seed=seed,
    )

    val_norm = va_metrics["rmse"] / y_std
    cv_norm = inner_cv_rmse / y_std
    if physics_guided:
        viol_pen = 0.0 if (phys["domain_safe"] and not phys["any_violation"]) else 10.0
        base_sel = 0.55 * val_norm + 0.45 * cv_norm
        if parsimony_mode == "multiplicative":
            sel_loss = base_sel * (1.0 + 0.02 * comp["complexity_score"]) + viol_pen
        else:
            sel_loss = base_sel + 0.015 * comp["complexity_score"] + viol_pen
    else:
        sel_loss = 0.55 * val_norm + 0.45 * cv_norm

    return {
        **cand,
        "expression": expr_str,
        "coefficients": [float(b) for b in beta],
        "train_metrics": tr_metrics,
        "val_metrics": va_metrics,
        "inner_cv_rmse": inner_cv_rmse,
        "complexity": comp,
        "physics_audit": phys,
        "selection_loss": float(sel_loss),
        "error": None,
    }


def run_single_fold_llm(
    *,
    target: str,
    fold: int,
    physics_guided: bool,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    api_base: str,
    api_key: str,
    model: str,
    n_candidates: int,
    refinement_rounds: int,
    temperature: float,
    refinement_temperature: float,
    seed: int,
    feature_names: list[str] | None = None,
    priors: list[dict] | None = None,
    custom_system_prompt: str | None = None,
    parsimony_mode: str = "additive",
) -> dict:
    names = feature_names or FEATURE_COLUMNS
    prior_list = priors if priors is not None else TARGET_PRIORS.get(target, [])
    train_ranges = compute_train_feature_ranges(x_train, names)

    if custom_system_prompt is not None:
        system_prompt = custom_system_prompt
    elif physics_guided:
        system_prompt = build_physics_guided_system_prompt(target, names, train_ranges, prior_list)
    else:
        system_prompt = build_no_prior_system_prompt(target, names, train_ranges)

    all_evaluated: list[dict] = []
    seen_basis_keys: set[tuple[str, ...]] = set()
    rounds_log: list[dict] = []

    for r_idx in range(refinement_rounds + 1):
        if r_idx == 0:
            user_prompt = build_initial_user_prompt(target, n_candidates, physics_guided)
            temp = temperature
        else:
            ranked_so_far = sorted(all_evaluated, key=lambda x: x["selection_loss"])
            user_prompt = build_refinement_user_prompt(target, n_candidates, r_idx, ranked_so_far, physics_guided)
            temp = refinement_temperature

        raw_text = ""
        api_meta: dict = {}
        parsed: list[dict] = []
        last_err = None
        for attempt in range(3):
            try:
                raw_text, api_meta = call_llm_api(
                    api_base=api_base,
                    api_key=api_key,
                    model=model,
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    temperature=temp if attempt == 0 else max(0.1, temp - 0.15),
                    seed=seed + 10 * r_idx + attempt,
                )
                parsed = parse_candidates_json(raw_text)
                if parsed:
                    break
                last_err = "empty_parsed_candidates"
            except Exception as exc:
                last_err = str(exc)

        round_evals = []
        for cand in parsed:
            bkey = tuple(sorted(cand["basis_terms"]))
            if bkey in seen_basis_keys:
                continue
            seen_basis_keys.add(bkey)
            cand["round"] = r_idx
            ev = evaluate_basis_candidate(
                cand,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                target=target,
                physics_guided=physics_guided,
                feature_names=names,
                priors=prior_list,
                seed=seed + r_idx,
                parsimony_mode=parsimony_mode,
            )
            all_evaluated.append(ev)
            round_evals.append(ev)

        rounds_log.append(
            {
                "round": r_idx,
                "temperature": temp,
                "user_prompt": user_prompt,
                "raw_response": raw_text,
                "api_meta": api_meta,
                "parse_error": None if parsed else last_err,
                "n_new_candidates": len(round_evals),
            }
        )

    valid = [e for e in all_evaluated if e.get("error") is None and math.isfinite(e["selection_loss"])]
    valid.sort(key=lambda e: e["selection_loss"])
    if not valid:
        raise RuntimeError(f"No valid candidates obtained for {target} fold {fold} (physics_guided={physics_guided})")

    best = valid[0]
    _, fn = safe_compile_expression(best["expression"], names)
    pred_test = eval_compiled(fn, x_test)
    test_metrics = compute_regression_metrics(y_test, pred_test)

    return {
        "target": target,
        "fold": fold,
        "mode": "G4_Physics_Guided_LLM_SR" if physics_guided else "G3_LLM_SR_NoPrior",
        "system_prompt": system_prompt,
        "rounds": rounds_log,
        "total_candidates_evaluated": len(all_evaluated),
        "valid_candidates_count": len(valid),
        "selected": {
            **best,
            "test_metrics": test_metrics,
        },
        "shortlist_top10": valid[:10],
        "rejected_examples": [e for e in all_evaluated if e.get("error") is not None or (physics_guided and (e.get("physics_audit") or {}).get("any_violation"))][:10],
    }


def main():
    parser = argparse.ArgumentParser(description="Run leak-free G3 (No-Prior LLM-SR) and G4 (Physics-Guided LLM-SR) ablation")
    parser.add_argument("--api-base", required=True)
    parser.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--targets", default="Fe,Hardness")
    parser.add_argument("--folds", default="1,2,3,4,5")
    parser.add_argument("--modes", default="no_prior,physics_guided")
    parser.add_argument("--candidates-per-round", type=int, default=8)
    parser.add_argument("--refinement-rounds", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.4)
    parser.add_argument("--refinement-temperature", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(OUT_ROOT))
    args = parser.parse_args()

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        env_path = ROOT / ".env"
        if env_path.exists():
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == args.api_key_env:
                    api_key = v.strip().strip('"').strip("'")
                    break
    if not api_key:
        raise RuntimeError(f"Missing API key in environment variable {args.api_key_env}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    folds = [int(f.strip()) for f in args.folds.split(",") if f.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    run_meta = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_requested": args.model,
        "api_base": args.api_base,
        "candidates_per_round": args.candidates_per_round,
        "refinement_rounds": args.refinement_rounds,
        "temperature": args.temperature,
        "refinement_temperature": args.refinement_temperature,
        "seed": args.seed,
        "python": platform.python_version(),
    }

    summary_rows = []
    flat_rows = []
    for target in targets:
        for mode in modes:
            physics_guided = mode == "physics_guided"
            mode_label = "G4_Physics_Guided_LLM_SR" if physics_guided else "G3_LLM_SR_NoPrior"
            fold_results = []
            for fold in folds:
                fold_file = out_dir / f"{target.lower()}_{mode}_fold{fold}.json"
                if fold_file.exists():
                    res = json.loads(fold_file.read_text(encoding="utf-8"))
                    print(f"[RESUME] Loaded existing {fold_file.name}", flush=True)
                else:
                    tr = load_split_matrix(DATASET_ROOT, target, fold, "train")
                    va = load_split_matrix(DATASET_ROOT, target, fold, "val")
                    te = load_split_matrix(DATASET_ROOT, target, fold, "test")
                    res = run_single_fold_llm(
                        target=target,
                        fold=fold,
                        physics_guided=physics_guided,
                        x_train=tr[:, :-1],
                        y_train=tr[:, -1],
                        x_val=va[:, :-1],
                        y_val=va[:, -1],
                        x_test=te[:, :-1],
                        y_test=te[:, -1],
                        api_base=args.api_base,
                        api_key=api_key,
                        model=args.model,
                        n_candidates=args.candidates_per_round,
                        refinement_rounds=args.refinement_rounds,
                        temperature=args.temperature,
                        refinement_temperature=args.refinement_temperature,
                        seed=args.seed + 100 * fold,
                    )
                    fold_file.write_text(json.dumps({"meta": run_meta, **res}, indent=2), encoding="utf-8")
                fold_results.append(res)
                sel = res["selected"]
                flat_rows.append(
                    {
                        "target": target,
                        "method": mode_label,
                        "fold": fold,
                        "train_rmse": sel["train_metrics"]["rmse"],
                        "val_rmse": sel["val_metrics"]["rmse"],
                        "test_rmse": sel["test_metrics"]["rmse"],
                        "test_mae": sel["test_metrics"]["mae"],
                        "test_r2": sel["test_metrics"]["r2"],
                        "expression": sel["expression"],
                        "complexity_score": sel["complexity"]["complexity_score"],
                        "n_params": sel["complexity"]["n_params"],
                        "physics_violation": sel["physics_audit"]["any_violation"],
                        "domain_safe": sel["physics_audit"]["domain_safe"],
                    }
                )
                print(
                    f"[{target:8s}] {mode_label:26s} Fold {fold} | "
                    f"Val RMSE={sel['val_metrics']['rmse']:.4f} | Test RMSE={sel['test_metrics']['rmse']:.4f} | "
                    f"Viol={sel['physics_audit']['any_violation']} | Expr={sel['expression']}",
                    flush=True,
                )

            te_rmses = np.array([r["selected"]["test_metrics"]["rmse"] for r in fold_results], dtype=float)
            te_maes = np.array([r["selected"]["test_metrics"]["mae"] for r in fold_results], dtype=float)
            te_r2s = np.array([r["selected"]["test_metrics"]["r2"] for r in fold_results], dtype=float)
            summary_rows.append(
                {
                    "target": target,
                    "method": mode_label,
                    "test_rmse_mean": float(te_rmses.mean()),
                    "test_rmse_std_pop": float(te_rmses.std(ddof=0)),
                    "test_rmse_std_sample": float(te_rmses.std(ddof=1)) if len(te_rmses) > 1 else 0.0,
                    "test_mae_mean": float(te_maes.mean()),
                    "test_mae_std_pop": float(te_maes.std(ddof=0)),
                    "test_r2_mean": float(te_r2s.mean()),
                }
            )
            print(
                f"==> [{target:8s}] {mode_label:26s} SUMMARY | "
                f"Test RMSE = {te_rmses.mean():.4f} +/- {te_rmses.std(ddof=0):.4f} | "
                f"Test MAE = {te_maes.mean():.4f} +/- {te_maes.std(ddof=0):.4f}"
            )

    (out_dir / "phase2_run_meta.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    with (out_dir / "phase2_per_fold_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0].keys()))
        writer.writeheader()
        writer.writerows(flat_rows)
    with (out_dir / "phase2_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"Saved Phase 2 artifacts to {out_dir}")


if __name__ == "__main__":
    main()
