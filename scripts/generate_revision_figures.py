from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_sr4aging")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_sr.data import load_split_matrix
from llm_sr.sr_baselines import compute_regression_metrics, eval_compiled, safe_compile_expression

DATASET_ROOT = ROOT / "resource" / "datasets" / "srsd" / "1_aging_csv"
REV_DIR = ROOT / "paper_artifacts" / "revision"
FIG_DIR = REV_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)


def _parity_panel(ax_main, ax_res, y_tr, yp_tr, y_te, yp_te, title: str, xlabel: str, res_lim: float, res_ticks: list[float]):
    tr_m = compute_regression_metrics(y_tr, yp_tr)
    te_m = compute_regression_metrics(y_te, yp_te)

    all_true = np.concatenate([y_tr, y_te])
    all_pred = np.concatenate([yp_tr, yp_te])
    lo = min(all_true.min(), all_pred.min())
    hi = max(all_true.max(), all_pred.max())
    pad = 0.05 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    ax_main.plot([lo, hi], [lo, hi], "--", color="#666666", lw=1.1, zorder=1)
    ax_main.scatter(y_tr, yp_tr, c="#2E6B9E", s=26, alpha=0.72, edgecolors="white", linewidths=0.4, label="Train + Val", zorder=2)
    ax_main.scatter(y_te, yp_te, c="#D95F02", s=34, alpha=0.92, edgecolors="white", linewidths=0.5, label="Test (Fold 3)", zorder=3)
    ax_main.set_xlim(lo, hi)
    ax_main.set_ylim(lo, hi)
    ax_main.set_ylabel("Predicted Values")
    ax_main.set_title(title, fontweight="bold", pad=6)
    ax_main.legend(loc="upper left", frameon=True, framealpha=0.9, edgecolor="#CCCCCC")
    ax_main.text(
        0.97,
        0.04,
        (
            f"Train+Val RMSE: {tr_m['rmse']:.3f}\n"
            f"Train+Val MAE:  {tr_m['mae']:.3f}\n"
            f"Test RMSE:      {te_m['rmse']:.3f}\n"
            f"Test MAE:       {te_m['mae']:.3f}"
        ),
        transform=ax_main.transAxes,
        ha="right",
        va="bottom",
        fontsize=8.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92},
    )
    plt.setp(ax_main.get_xticklabels(), visible=False)

    res_tr = yp_tr - y_tr
    res_te = yp_te - y_te
    ax_res.axhline(0.0, color="#666666", ls="--", lw=0.9)
    for tk in res_ticks:
        if tk != 0:
            ax_res.axhline(tk, color="#CCCCCC", ls=":", lw=0.8)
    ax_res.scatter(y_tr, res_tr, c="#2E6B9E", s=20, alpha=0.65, edgecolors="none")
    ax_res.scatter(y_te, res_te, c="#D95F02", s=26, alpha=0.9, edgecolors="none")
    ax_res.set_xlim(lo, hi)
    ax_res.set_ylim(-res_lim, res_lim)
    ax_res.set_yticks(res_ticks)
    ax_res.set_xlabel(xlabel)
    ax_res.set_ylabel(r"Residual ($\hat{y}-y$)")


def build_fig6_parity():
    """Rebuild Fig. 6 with corrected Measured vs Predicted axes and consistent residual scales."""
    fig = plt.figure(figsize=(10.2, 9.2))
    outer = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.28)

    configs = [
        ("Fe", "XGBoost", "(A) Fe — XGBoost (Fold 3)", "Measured Fe (normalized)", 0.20, [-0.15, 0.0, 0.15]),
        ("Fe", "G4_LLM_SR", "(B) Fe — Physics-Guided LLM-SR (Fold 3)", "Measured Fe (normalized)", 0.20, [-0.15, 0.0, 0.15]),
        ("Hardness", "XGBoost", "(C) Shore A hardness — XGBoost (Fold 3)", "Measured Shore A hardness (HA)", 6.5, [-5.0, 0.0, 5.0]),
        ("Hardness", "G4_LLM_SR", "(D) Shore A hardness — Physics-Guided LLM-SR (Fold 3)", "Measured Shore A hardness (HA)", 6.5, [-5.0, 0.0, 5.0]),
    ]

    p2_df = pd.read_csv(REV_DIR / "llm_ablation" / "phase2_per_fold_metrics.csv")

    for idx, (target, model_kind, title, xlabel, res_lim, res_ticks) in enumerate(configs):
        r, c = divmod(idx, 2)
        sub = outer[r, c].subgridspec(2, 1, height_ratios=[3.3, 1.0], hspace=0.08)
        ax_m = fig.add_subplot(sub[0])
        ax_r = fig.add_subplot(sub[1], sharex=ax_m)

        tr = load_split_matrix(DATASET_ROOT, target, 3, "train")
        va = load_split_matrix(DATASET_ROOT, target, 3, "val")
        te = load_split_matrix(DATASET_ROOT, target, 3, "test")
        trva = np.vstack([tr, va])

        if model_kind == "XGBoost":
            m = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=0, objective="reg:squarederror")
            m.fit(tr[:, :-1], tr[:, -1])
            yp_tr = m.predict(trva[:, :-1])
            yp_te = m.predict(te[:, :-1])
        else:
            expr = p2_df[(p2_df["target"] == target) & (p2_df["method"] == "G4_Physics_Guided_LLM_SR") & (p2_df["fold"] == 3)]["expression"].iloc[0]
            _, fn = safe_compile_expression(expr)
            yp_tr = eval_compiled(fn, trva[:, :-1])
            yp_te = eval_compiled(fn, te[:, :-1])

        _parity_panel(ax_m, ax_r, trva[:, -1], yp_tr, te[:, -1], yp_te, title, xlabel, res_lim, res_ticks)

    fig.savefig(FIG_DIR / "fig6_parity_fold3_revised.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig6_parity_fold3_revised.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig5_pareto():
    """Rebuild Fig. 5 from audited Fold 3 LLM-SR candidate pools (Val/CV RMSE vs Complexity)."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, target, label in [(axes[0], "Fe", "(A) Fe candidate shortlist (Fold 3)"), (axes[1], "Hardness", "(B) Shore A hardness candidate shortlist (Fold 3)")]:
        data = json.loads((REV_DIR / "llm_ablation" / f"{target.lower()}_physics_guided_fold3.json").read_text())
        cands = data["shortlist_top10"]
        comps = [c["complexity"]["complexity_score"] for c in cands]
        val_rmses = [c["val_metrics"]["rmse"] for c in cands]
        cv_rmses = [c["inner_cv_rmse"] for c in cands]
        sel_expr = data["selected"]["expression"]

        ax.scatter(comps, val_rmses, c="#2E6B9E", s=55, alpha=0.85, label="Validation RMSE", zorder=3)
        ax.scatter(comps, cv_rmses, c="#E69F00", marker="^", s=55, alpha=0.85, label="Inner 5-fold CV RMSE", zorder=3)
        for i, c in enumerate(cands, start=1):
            is_sel = c["expression"] == sel_expr
            if is_sel:
                ax.scatter([comps[i - 1]], [val_rmses[i - 1]], facecolors="none", edgecolors="#D62728", s=160, linewidths=1.8, zorder=4, label="Selected model")
            dx, dy = (4, 4)
            if target == "Fe" and i == 4:
                dx, dy = (-16, -2)
            elif target == "Fe" and i == 5:
                dx, dy = (6, -6)
            ax.annotate(f"C{i}", (comps[i - 1], val_rmses[i - 1]), xytext=(dx, dy), textcoords="offset points", fontsize=8)
        ax.set_xlabel("Expression Complexity Score (AST ops + 0.5 × symbols)")
        ax.set_ylabel(f"{'Fe' if target == 'Fe' else 'Shore A hardness (HA)'} RMSE")
        ax.set_title(label, fontweight="bold")
        ax.grid(alpha=0.25, ls="--")
        ax.legend(loc="best", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_candidate_pareto_revised.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig5_candidate_pareto_revised.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig7_ablation():
    """New Fig. 7: Complete 2x2 Ablation + Baselines on Canonical 5 Folds (RMSE + per-fold points + violation tags)."""
    df1 = pd.read_csv(REV_DIR / "baselines" / "phase1_per_fold_metrics.csv")
    df2 = pd.read_csv(REV_DIR / "llm_ablation" / "phase2_per_fold_metrics.csv")
    df = pd.concat([df1, df2], ignore_index=True)

    order = [
        ("MLR_all", "MLR\n(all 11)"),
        ("Ridge", "Ridge\n(CV)"),
        ("XGBoost_tuned", "XGBoost\n(tuned)"),
        ("G1_Unconstrained_SR", "G1:\nUnconst.\nSR"),
        ("G2_Physics_Guided_SR_NoLLM", "G2:\nPhys-SR\n(No LLM)"),
        ("G3_LLM_SR_NoPrior", "G3:\nLLM-SR\n(No Prior)"),
        ("G4_Physics_Guided_LLM_SR", "G4:\nPhys-\nLLM-SR"),
    ]
    colors = ["#8C8C8C", "#6BAED6", "#74C476", "#E6550D", "#3182BD", "#FD8D3C", "#08519C"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    for ax, target, panel_title, ylabel in [
        (axes[0], "Fe", "(A) Fracture elongation (Fe) — 5-fold test RMSE", "Test RMSE (normalized Fe)"),
        (axes[1], "Hardness", "(B) Shore A hardness — 5-fold test RMSE", "Test RMSE (Shore A, HA)"),
    ]:
        sub = df[df["target"] == target]
        means, stds, labels = [], [], []
        xs = np.arange(len(order))
        for i, (mkey, mlab) in enumerate(order):
            vals = sub[sub["method"] == mkey]["test_rmse"].to_numpy(float)
            means.append(vals.mean())
            stds.append(vals.std(ddof=0))
            labels.append(mlab)

        # Clip G1 display bar on Fe if extreme blowup, annotate true value
        plot_means = list(means)
        plot_stds = list(stds)
        ymax = 0.145 if target == "Fe" else 6.6
        if target == "Fe" and plot_means[3] > ymax:
            plot_means[3] = ymax * 0.88
            plot_stds[3] = 0.0

        bars = ax.bar(xs, plot_means, yerr=plot_stds, capsize=3.5, color=colors, alpha=0.86, edgecolor="#222222", linewidth=0.7, width=0.62, zorder=2)

        for i, (mkey, _) in enumerate(order):
            vals = sub[sub["method"] == mkey]["test_rmse"].to_numpy(float)
            jitter = np.linspace(-0.14, 0.14, len(vals))
            if target == "Fe" and mkey == "G1_Unconstrained_SR":
                ax.text(i, plot_means[i] + 0.004, f"0.228±0.288\n(Fold 4: 0.804)\nViol: 5/5", ha="center", va="bottom", fontsize=7.3, color="#A63603", fontweight="bold")
                continue
            ax.scatter(np.full_like(vals, i, dtype=float) + jitter, vals, color="#111111", s=16, alpha=0.75, zorder=4)
            # Annotate violation rates on SR groups
            if mkey.startswith("G"):
                viol_n = int(sub[sub["method"] == mkey]["physics_violation"].astype(str).str.lower().eq("true").sum())
                top_y = max(vals.max(), means[i] + stds[i])
                ax.text(i, top_y + (0.005 if target == "Fe" else 0.18), f"Viol: {viol_n}/5", ha="center", va="bottom", fontsize=7.6, color="#A63603" if viol_n > 0 else "#08519C", fontweight="bold")

        ax.set_xticks(xs)
        ax.set_xticklabels(labels, fontsize=8.3)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, ymax)
        ax.set_title(panel_title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, ls="--", zorder=1)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_ablation_comparison.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig7_ablation_comparison.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig8_logo_and_external():
    """New Fig. 8: PB LOTO/LOSO group extrapolation + External Silicone Rubber LOTO validation."""
    logo_df = pd.read_csv(REV_DIR / "stats_and_logo" / "logo_summary.csv")
    ext_path = REV_DIR / "external_validation" / "external_loto_summary.csv"
    has_ext = ext_path.exists()

    ncols = 3 if has_ext else 2
    fig, axes = plt.subplots(1, ncols, figsize=(13.2 if has_ext else 9.5, 4.4))

    # Panel A & B: PB LOTO & LOSO for Fe and Hardness (using end-to-end leak-free G4 when available)
    has_g4_logo = "G4_Physics_Guided_LLM_SR" in set(logo_df["method"].unique())
    last_bar = ("G4_Physics_Guided_LLM_SR", "G4: Phys-LLM-SR", "#08519C") if has_g4_logo else ("Manuscript_Skeleton_Refit", "Phys-LLM Skeleton", "#08519C")
    pb_methods = [
        ("MLR_all", "MLR", "#8C8C8C"),
        ("Ridge", "Ridge", "#6BAED6"),
        ("XGBoost_tuned", "XGBoost", "#74C476"),
        ("G1_Unconstrained_SR", "G1: Unconst. SR", "#E6550D"),
        ("G2_Physics_Guided_SR_NoLLM", "G2: Phys-SR", "#3182BD"),
        last_bar,
    ]
    for ax, target, title, ylabel in [
        (axes[0], "Fe", "(A) PB Fe — Group Extrapolation", "Held-out Group RMSE (Fe)"),
        (axes[1], "Hardness", "(B) PB Shore A — Group Extrapolation", "Held-out Group RMSE (HA)"),
    ]:
        x = np.arange(2)
        w = 0.125
        for idx, (mkey, mlab, col) in enumerate(pb_methods):
            vals = []
            for gt in ["LOTO", "LOSO"]:
                row = logo_df[(logo_df["target"] == target) & (logo_df["group_type"] == gt) & (logo_df["method"] == mkey)]
                vals.append(float(row["mean_rmse"].iloc[0]) if len(row) else np.nan)
            ax.bar(x + (idx - 2.5) * w, vals, width=w, color=col, edgecolor="#222222", linewidth=0.5, label=mlab)
        ax.set_xticks(x)
        ax.set_xticklabels(["LOTO\n(Unseen Temp.)", "LOSO\n(Unseen Strain)"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", alpha=0.25, ls="--")
        if target == "Fe":
            ax.legend(fontsize=7.3, ncol=2, loc="upper left", frameon=True, framealpha=0.9)

    if has_ext:
        ext_df = pd.read_csv(ext_path)
        ax = axes[2]
        ext_order = [
            ("MLR_all", "MLR", "#8C8C8C"),
            ("Ridge", "Ridge", "#6BAED6"),
            ("XGBoost_tuned", "XGBoost", "#74C476"),
            ("G1_Unconstrained_SR", "G1:\nUnconst.", "#E6550D"),
            ("G2_Physics_Guided_SR_NoLLM", "G2:\nPhys-SR", "#3182BD"),
            ("G3_LLM_SR_NoPrior", "G3:\nLLM-NP", "#FD8D3C"),
            ("G4_Physics_Guided_LLM_SR", "G4:\nPhys-LLM", "#08519C"),
        ]
        xs = np.arange(len(ext_order))
        means, stds, labs, cols = [], [], [], []
        for mkey, mlab, col in ext_order:
            row = ext_df[ext_df["method"] == mkey]
            if len(row):
                means.append(float(row["test_rmse_mean"].iloc[0]))
                stds.append(float(row["test_rmse_std_pop"].iloc[0]))
                labs.append(mlab)
                cols.append(col)
        ax.bar(np.arange(len(means)), means, yerr=stds, capsize=3, color=cols, alpha=0.88, edgecolor="#222222", linewidth=0.6, width=0.62)
        for idx_e, (mkey, _, _) in enumerate(ext_order):
            row = ext_df[ext_df["method"] == mkey]
            if len(row) and mkey.startswith("G") and pd.notna(row["physics_violations"].iloc[0]):
                vn = int(row["physics_violations"].iloc[0])
                top_y = float(row["test_rmse_mean"].iloc[0]) + float(row["test_rmse_std_pop"].iloc[0])
                ax.text(
                    idx_e,
                    top_y + 0.0022,
                    f"Viol:\n{vn}/4",
                    ha="center",
                    va="bottom",
                    fontsize=7.1,
                    color="#A63603" if vn > 0 else "#08519C",
                    fontweight="bold",
                )
        ax.set_xticks(np.arange(len(labs)))
        ax.set_xticklabels(labs, fontsize=7.6)
        ax.set_ylim(0, 0.068)
        ax.set_ylabel("LOTO Test RMSE (F/F0)")
        ax.set_title("(C) External Silicone Rubber — 4-Fold LOTO", fontweight="bold")
        ax.grid(axis="y", alpha=0.25, ls="--")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig8_logo_and_external_validation.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig8_logo_and_external_validation.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig5_pareto()
    build_fig6_parity()
    build_fig7_ablation()
    build_fig8_logo_and_external()
    print(f"Generated all revision figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
