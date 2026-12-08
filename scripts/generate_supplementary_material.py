from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REV_DIR = ROOT / "paper_artifacts" / "revision"
OUT_MD = REV_DIR / "Supplementary_Material.md"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in r) + " |")
    return "\n".join(lines)


def main():
    p1_meta = json.loads((REV_DIR / "baselines" / "phase1_baselines_full.json").read_text())["environment"]
    p2_meta = json.loads((REV_DIR / "llm_ablation" / "phase2_run_meta.json").read_text())
    ds_stats = pd.read_csv(ROOT / "paper_artifacts" / "data" / "dataset_statistics.csv")
    ds_audit = json.loads((ROOT / "paper_artifacts" / "data" / "dataset_audit.json").read_text())
    p1_df = pd.read_csv(REV_DIR / "baselines" / "phase1_per_fold_metrics.csv")
    p2_df = pd.read_csv(REV_DIR / "llm_ablation" / "phase2_per_fold_metrics.csv")
    all_df = pd.concat([p1_df, p2_df], ignore_index=True)
    paired = json.loads((REV_DIR / "stats_and_logo" / "paired_statistics.json").read_text())
    logo_df = pd.read_csv(REV_DIR / "stats_and_logo" / "logo_per_group.csv")
    extrap = json.loads((REV_DIR / "stats_and_logo" / "extrapolation_and_sensitivity_audit.json").read_text())

    fe_f3 = json.loads((REV_DIR / "llm_ablation" / "fe_physics_guided_fold3.json").read_text())
    h_f3 = json.loads((REV_DIR / "llm_ablation" / "hardness_physics_guided_fold3.json").read_text())
    fe_np_f3 = json.loads((REV_DIR / "llm_ablation" / "fe_no_prior_fold3.json").read_text())

    sections: list[str] = []
    sections.append(
        "# Supplementary Material\n\n"
        "**Manuscript Title:** Physics-Guided Symbolic Regression with LLM Assistance for Interpretable Modeling of Polybutadiene Rubber Aging\n\n"
        "This Supplementary Material provides complete verbatim prompts, dataset descriptive statistics and normalization definitions, "
        "full reproducibility metadata, shortlisted and rejected candidate equations, fold-by-fold paired statistical comparisons, "
        "group out-of-distribution (LOTO/LOSO) validation, applicability-domain stress tests, and external silicone rubber validation.\n"
    )

    # Note S1: Full Verbatim Prompts
    sections.append("## Note S1. Complete Editable Prompt Templates\n")
    sections.append("### S1.1 Physics-Guided LLM-SR System Prompt (Example: Shore A Hardness, Fold 3 — Strictly Training Ranges Only)\n")
    sections.append("```text\n" + h_f3["system_prompt"].strip() + "\n```\n")
    sections.append("### S1.2 No-Prior LLM-SR System Prompt (Ablation Control G3: Example Fe, Fold 3)\n")
    sections.append("```text\n" + fe_np_f3["system_prompt"].strip() + "\n```\n")
    sections.append("### S1.3 Initial and Diagnostic Refinement User Prompts (Example: Shore A Hardness, Fold 3)\n")
    sections.append("**Round 0 (Initial Proposal):**\n```text\n" + h_f3["rounds"][0]["user_prompt"].strip() + "\n```\n")
    sections.append("**Round 1 (Structured Diagnostic Feedback & Refinement):**\n```text\n" + h_f3["rounds"][1]["user_prompt"].strip() + "\n```\n")

    # Note S2: Dataset statistics & preprocessing
    sections.append("## Note S2. Polybutadiene Aging Dataset Statistics, Normalization, and Zero-Value Audit\n")
    sections.append(
        f"- **Source dataset:** Experimental polybutadiene (PB) thermo-oxidative aging dataset originally published by Li et al. (*J. Mater. Inform.* 2025, Ref. [30]), comprising $N = {ds_audit['n_samples']}$ independent dumbbell specimens across 6 aging series (`50 °C`, `60 °C`, `70 °C` unstrained; `60 °C` at `5%`, `10%`, `15%` strain; 6 durations `7, 21, 37, 51, 72, 91 d`) plus 1 unaged control specimen (`sample = 0`).\n"
        f"- **Fe normalization:** $F_e = \\varepsilon_b / \\varepsilon_{{b,0}}$, where $\\varepsilon_{{b,0}}$ is the fracture elongation of the unaged control specimen (`sample = 0`, $F_e = 1.000$, Shore A hardness = `{ds_audit['control_sample']['Hardness']} HA`, `XLD = {ds_audit['control_sample']['XLD']} mol/L`). Observed range: `[{ds_audit['fe_normalization']['min']:.3f}, {ds_audit['fe_normalization']['max']:.3f}]`.\n"
        "- **Input preprocessing & units:** All 11 physicochemical descriptors enter symbolic regression on their **raw, unstandardized experimental scales** (IR relative peak intensities, `XLD` in mol/L, `LCa` and `LCp` in mg/g). Consequently, fitted numerical coefficients absorb unit conversion factors, and discovered formulas should be interpreted as semi-empirical constitutive relations valid within the observed feature domain.\n"
        f"- **Zero-valued IR entries:** Exactly 12 aged specimens (all `21d` and `51d` specimens across all 6 series) contain exact `0.0` values for `w2`, `v1`, and `v2`. Both the prompt specification and executable domain verifier forbid placing zero-capable variables in denominators or logarithms.\n"
    )
    ds_rows = [
        [r["column"], r["paper_symbol"], r["role"], r["unit"], r["preprocessing"], r["min"], r["median"], r["max"], r["mean"], r["std_sample"], str(r["zero_count"])]
        for _, r in ds_stats.iterrows()
    ]
    sections.append(
        md_table(
            ["Column", "Symbol", "Role", "Unit", "Preprocessing", "Min", "Median", "Max", "Mean", "SD", "Zeros"],
            ds_rows,
        )
        + "\n"
    )

    # Note S3: Reproducibility & Software Provenance
    sections.append("## Note S3. Full Reproducibility Configuration & Executable Diagnostic Protocol\n")
    repro_rows = [
        ["LLM Model & Endpoint", f"`{p2_meta['model_requested']}` (`DeepSeek-V4.1-Flash`), `{p2_meta['api_base']}`"],
        ["API Access Timestamp (UTC)", f"`{p2_meta['timestamp_utc']}`"],
        ["Generation & Refinement Schedule", f"`{p2_meta['candidates_per_round']}` candidates/round × `{p2_meta['refinement_rounds'] + 1}` rounds (initial + `{p2_meta['refinement_rounds']}` diagnostic refinement rounds); temperature `{p2_meta['temperature']}` → `{p2_meta['refinement_temperature']}`; base seed `{p2_meta['seed']}`"],
        ["Allowed Operators", "G4 / G2 (Physics-Guided): `{+, -, *, /, **2, exp, log}` (no periodic functions); G3 / G1 (Unconstrained): `{+, -, *, /, **2, exp, log, sin, cos}`"],
        ["Coefficient Fitting", "Stabilized OLS (`ridge_eps = 1e-9` on non-intercept diagonal; coefficient magnitude bound `|beta| <= 1e6`) fitted strictly on each fold's `train` split (25–26 samples)"],
        ["Complexity Metric", "`complexity_score = ast_ops + 0.5 * symbol_count` (SymPy `count_ops`), plus explicit parameter count `n_params`"],
        ["Executable Monotonicity Check", "Evaluated strictly over each fold's `train` empirical domain `[train_min, train_max]` along 25-point linear grids anchored at 5 quantile profiles (10th, 25th, 50th, 75th, 90th), tolerance `1e-6`. Status classified as `satisfied`, `neutral_absent` (feature omitted), or `violated`."],
        ["Domain Safety Check", "100% finite and strictly positive predictions over all `train` samples and 200 random points inside the `train` hyper-box."],
        ["Candidate Selection Rule", "Scale-invariant multi-objective score strictly on `train` + `val` (test set never accessed): `0.55*(val_RMSE/std_y) + 0.45*(inner_5fold_CV_RMSE/std_y) + 0.015*complexity_score + 10.0*violation_flag` (G4/G2); no physics penalty or complexity penalty in G3."],
        ["Software Versions", f"Python `{p1_meta['python']}`, NumPy `{p1_meta['numpy']}`, SciPy `{p1_meta['scipy']}`, SymPy `{p1_meta['sympy']}`, scikit-learn `{p1_meta['scikit_learn']}`, XGBoost `{p1_meta['xgboost']}`"],
    ]
    sections.append(md_table(["Parameter", "Specification"], repro_rows) + "\n")

    # Note S4: Reconciliation of Historical vs Leak-Free Hardness RMSE Numbers
    sections.append("## Note S4. Reconciliation of Hardness RMSE Values Across Evaluation Stages\n")
    rec_rows = [
        ["Original Manuscript Table 4", "2.100 ± 0.680", "Exploratory fixed candidate evaluation reported in initial submission."],
        ["Original Fig. 4 (`diagnostic_report_hardness.json`)", "2.244 ± 0.854", "Post-hoc fixed-coefficient diagnostic audit of Eq. (6) over 5 independent random 7:1:2 splits (26/4/7, seeds 1–5, `refit=false`)."],
        ["Fixed Eq. (6) on Canonical 5 Folds (`hardness_formula_report.json`)", "2.182 ± 0.690", "Fixed-coefficient Eq. (6) evaluated on the canonical disjoint 5-fold partition (`1_aging_csv`, `refit=false`)."],
        ["Strict Per-Fold Refit of Eq. (6) Skeleton (Train Only)", "2.574 ± 0.976", "Eq. (6) symbolic skeleton refitted strictly on each canonical fold's `train` split (removes coefficient leakage)."],
        ["**Revised Leak-Free G4 Physics-Guided LLM-SR (Primary Table 4)**", "**2.328 ± 0.819**", "**End-to-end strictly leak-free per-fold discovery, fitting, and validation selection (`test` held out until final evaluation).**"],
    ]
    sections.append(md_table(["Evaluation Stage / Artifact", "Test RMSE (Mean ± SD)", "Explanation"], rec_rows) + "\n")

    # Table S1: Shortlisted Candidates (Fold 3)
    sections.append("## Table S1. Shortlisted Candidate Equations and Rejection Audit (Representative Fold 3, G4 Physics-Guided LLM-SR)\n")
    for label, d in [("Fe (Fold 3)", fe_f3), ("Shore A Hardness (Fold 3)", h_f3)]:
        sections.append(f"### S1.{label}\n")
        sel_expr = d["selected"]["expression"]
        c_rows = []
        for idx, c in enumerate(d["shortlist_top10"], start=1):
            decision = "**Selected (Rank #1)**" if c["expression"] == sel_expr else "Not selected (higher composite val/CV/complexity loss)"
            c_rows.append([
                f"C{idx}",
                f"`{c['expression']}`",
                f"{c['train_metrics']['rmse']:.4f}",
                f"{c['inner_cv_rmse']:.4f}",
                f"{c['val_metrics']['rmse']:.4f}",
                f"{c['complexity']['complexity_score']:.1f} ({c['complexity']['n_params']}p)",
                "Pass" if not c["physics_audit"]["any_violation"] and c["physics_audit"]["domain_safe"] else "Fail",
                decision,
            ])
        for r_idx, rc in enumerate(d.get("rejected_examples", [])[:3], start=1):
            reason = rc.get("error") or "Monotonicity/domain violation"
            c_rows.append([
                f"Rej-{r_idx}",
                f"`{rc.get('expression') or ', '.join(rc.get('basis_terms', []))}`",
                f"{rc['train_metrics']['rmse']:.4f}" if rc.get("train_metrics") else "—",
                f"{rc['inner_cv_rmse']:.4f}" if rc.get("inner_cv_rmse") else "—",
                f"{rc['val_metrics']['rmse']:.4f}" if rc.get("val_metrics") else "—",
                f"{rc['complexity']['complexity_score']:.1f}" if rc.get("complexity") else "—",
                "Fail",
                f"Rejected ({reason})",
            ])
        sections.append(md_table(["ID", "Fitted Expression", "Train RMSE", "Inner-CV RMSE", "Val RMSE", "Comp (Params)", "Physics", "Decision"], c_rows) + "\n")

    # Table S2: Fold-by-fold Test RMSE + Paired Stats
    sections.append("## Table S2. Fold-by-Fold Test RMSE and Paired Statistical Comparisons (Canonical 5-Fold Partition)\n")
    for target in ["Fe", "Hardness"]:
        sections.append(f"### S2.{target} Per-Fold Test RMSE\n")
        sub = all_df[all_df["target"] == target]
        piv = sub.pivot(index="method", columns="fold", values="test_rmse")
        order = [
            "MLR_all", "MLR_forward", "Ridge", "XGBoost_default", "XGBoost_tuned",
            "G1_Unconstrained_SR", "G2_Physics_Guided_SR_NoLLM", "G3_LLM_SR_NoPrior", "G4_Physics_Guided_LLM_SR",
        ]
        f_rows = []
        for m in order:
            if m not in piv.index:
                continue
            vals = [float(piv.loc[m, k]) for k in range(1, 6)]
            mean_v = sum(vals) / 5.0
            sd_v = (sum((v - mean_v) ** 2 for v in vals) / 5.0) ** 0.5
            f_rows.append([m] + [f"{v:.4f}" for v in vals] + [f"{mean_v:.4f} ± {sd_v:.4f}"])
        sections.append(md_table(["Method", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Fold 5", "Mean ± SD"], f_rows) + "\n")

        sections.append(f"### S2.{target} Paired Differences (`G4_Physics_Guided_LLM_SR` minus Baseline)\n")
        p_rows = []
        for comp_name, comp_data in paired[target]["comparisons"].items():
            r = comp_data["rmse"]
            p_rows.append([
                comp_name,
                f"{r['mean_diff_A_minus_B']:+.4f}",
                f"[{r['ci95_t'][0]:+.4f}, {r['ci95_t'][1]:+.4f}]",
                f"[{r['ci95_bootstrap'][0]:+.4f}, {r['ci95_bootstrap'][1]:+.4f}]",
                f"{r['paired_t_pvalue']:.4f}",
                f"{r['wilcoxon_pvalue']:.4f}",
                f"{r['a_better_folds']}/5",
            ])
        sections.append(md_table(["Comparison (A vs B)", "Mean ΔRMSE", "95% t-CI", "95% Bootstrap CI", "Paired t p", "Wilcoxon p", "A Wins"], p_rows) + "\n")

    # Table S3: PB LOGO & Extrapolation Stress Test
    sections.append("## Table S3. Group Out-of-Distribution Validation (LOTO / LOSO) and Domain Extrapolation Stress Test\n")
    l_rows = [
        [r["target"], r["group_type"], r["held_out_group"], str(r["n_test"]), r["method"], f"{r['test_rmse']:.4f}", f"{r['test_mae']:.4f}"]
        for _, r in logo_df.iterrows()
    ]
    sections.append(md_table(["Target", "Protocol", "Held-Out Group", "n", "Method", "Test RMSE", "Test MAE"], l_rows) + "\n")

    e_rows = []
    for a in extrap:
        m0 = a["extrapolation_stress_test"]["margin_0pct"]
        m20 = a["extrapolation_stress_test"]["margin_20pct"]
        m35 = a["extrapolation_stress_test"]["margin_35pct"]
        e_rows.append([
            a["name"],
            f"`{a['expression']}`",
            f"[{m0['pred_min']:.3f}, {m0['pred_max']:.3f}]",
            f"[{m20['pred_min']:.3f}, {m20['pred_max']:.3f}]",
            f"[{m35['pred_min']:.3f}, {m35['pred_max']:.3f}]",
            "Pass" if not a["physics_audit"]["any_violation"] else "Fail",
        ])
    sections.append("### S3.2 Applicability-Domain Extrapolation Stress Test (0%, +20%, +35% Margin Outside Observed Box)\n")
    sections.append(md_table(["Model", "Expression", "0% Margin Range", "+20% Margin Range", "+35% Margin Range", "Physics Audit"], e_rows) + "\n")

    # Table S4: External Silicone Rubber Validation (if complete)
    ext_fold_path = REV_DIR / "external_validation" / "external_loto_per_fold.csv"
    ext_sum_path = REV_DIR / "external_validation" / "external_loto_summary.csv"
    if ext_fold_path.exists() and ext_sum_path.exists():
        ext_sum = pd.read_csv(ext_sum_path)
        ext_fold = pd.read_csv(ext_fold_path)
        sections.append("## Table S4. External Independent Validation on Silicone Rubber Multi-Field Aging (4-Fold LOTO: 70/90/110/130 °C)\n")
        sections.append(
            "Dataset: Baseline B0 cohort of silver-coated aluminum filled silicone rubber gaskets (`PhyAge-EMR`, 48 independent specimens × 5 checkpoints = 240 records; "
            "source: `https://github.com/a18907052542-lang/PhyAge-EMR`). Target: normalized contact-force retention $F/F_0$.\n"
        )
        s4_rows = [
            [
                r["method"],
                f"{r['test_rmse_mean']:.4f} ± {r['test_rmse_std_pop']:.4f}",
                f"{r['test_mae_mean']:.4f}",
                f"{r['test_r2_mean']:.4f}",
                f"{r['mean_complexity']:.1f}" if pd.notna(r["mean_complexity"]) and str(r["mean_complexity"]) != "" else "—",
                f"{int(r['physics_violations'])}/4" if pd.notna(r["physics_violations"]) and str(r["physics_violations"]) != "" else "—",
            ]
            for _, r in ext_sum.iterrows()
        ]
        sections.append(md_table(["Method", "LOTO Test RMSE", "LOTO Test MAE", "Mean R²", "Avg Complexity", "Physics Violations"], s4_rows) + "\n")

        g4_ext = ext_fold[ext_fold["method"] == "G4_Physics_Guided_LLM_SR"]
        if len(g4_ext):
            sections.append("### S4.2 External Silicone Rubber Expressions Discovered by G4 Physics-Guided LLM-SR\n")
            g4_rows = [
                [f"{int(r['held_out_T_degC'])} °C", f"`{r['expression']}`", f"{r['test_rmse']:.4f}", f"{r['test_mae']:.4f}", "Pass" if not bool(r["physics_violation"]) else "Fail"]
                for _, r in g4_ext.iterrows()
            ]
            sections.append(md_table(["Held-Out T", "Discovered Expression", "Test RMSE", "Test MAE", "Physics Audit"], g4_rows) + "\n")

    OUT_MD.write_text("\n".join(sections), encoding="utf-8")
    print(f"Wrote {OUT_MD} ({len(sections)} blocks)")


if __name__ == "__main__":
    main()
