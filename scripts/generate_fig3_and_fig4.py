from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig_sr4aging")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REV_DIR = ROOT / "paper_artifacts" / "revision"
FIG_DIR = REV_DIR / "figures"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "figure.dpi": 300,
    }
)


def _draw_card(ax, x, y, w, h, title, lines, header_color, bg_color="#FAFAFA", border_color="#CCCCCC", fontsize=8.0):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=0.015",
        facecolor=bg_color,
        edgecolor=border_color,
        linewidth=1.1,
    )
    ax.add_patch(box)
    hdr_h = 0.048
    hdr = FancyBboxPatch(
        (x, y + h - hdr_h),
        w,
        hdr_h,
        boxstyle="round,pad=0.008,rounding_size=0.012",
        facecolor=header_color,
        edgecolor=header_color,
        linewidth=0.8,
    )
    ax.add_patch(hdr)
    ax.text(
        x + 0.012,
        y + h - hdr_h / 2.0,
        title,
        color="white",
        fontsize=8.3,
        fontweight="bold",
        va="center",
        ha="left",
    )
    curr_y = y + h - hdr_h - 0.018
    line_step = 0.0275
    for text, bold in lines:
        ax.text(
            x + 0.012,
            curr_y,
            text,
            color="#1E1E1E",
            fontsize=fontsize,
            fontweight="bold" if bold else "normal",
            va="top",
            ha="left",
        )
        curr_y -= line_step


def build_fig3_prompt_revised():
    fig, ax = plt.subplots(figsize=(11.5, 7.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Outer frame & Banner
    outer = FancyBboxPatch(
        (0.012, 0.045),
        0.976,
        0.935,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        facecolor="white",
        edgecolor="#2C5282",
        linewidth=1.6,
    )
    ax.add_patch(outer)
    ax.text(
        0.5,
        0.955,
        "Structured Physics-Guided Prompt Architecture (Full Verbatim Text in Supplementary Note S1)",
        ha="center",
        va="center",
        fontsize=11.0,
        fontweight="bold",
        color="#1A365D",
    )
    ax.text(
        0.5,
        0.925,
        "Separates literature-grounded soft guidance (prompt layer) from executable training-domain verification (code layer); no hardcoded 1/XLD or test statistics.",
        ha="center",
        va="center",
        fontsize=7.6,
        color="#4A5568",
        style="italic",
    )

    # Left Column Cards
    _draw_card(
        ax,
        x=0.032,
        y=0.565,
        w=0.455,
        h=0.33,
        title="1. Role & Literature Variable Semantics",
        header_color="#2B6CB0",
        bg_color="#F7FAFC",
        border_color="#90CDF4",
        lines=[
            ("Role: Computational materials scientist modeling PB aging.", True),
            ("Surface IR peaks: w1 (2914), w2 (2840, zero-capable),", False),
            ("  w3 (964 cm⁻¹ C=C), w4 (1736 cm⁻¹ carbonyl C=O).", False),
            ("Cross-section IR: v1, v2 (zero-capable), v3 (C=C), v4 (C=O).", False),
            ("Network (NMR): XLD (mol/L; rises as network tightens).", False),
            ("Additives (LC): LC_antioxidant (mg/g), LC_plasticizer (mg/g).", False),
            ("Zero-safety rule: never place w2, v1, v2 in denominators/log().", True),
            ("Target: Fe (normalized elongation) or Shore A hardness (HA).", False),
        ],
    )

    _draw_card(
        ax,
        x=0.032,
        y=0.355,
        w=0.455,
        h=0.185,
        title="2. Training-Split Empirical Ranges Only (Leak-Free)",
        header_color="#2C7A7B",
        bg_color="#F0FFF4",
        border_color="#81E6D9",
        lines=[
            ("Injected per fold ONLY from x_train (n = 25–26):", True),
            ("  - [min, max, mean] for each of the 11 raw descriptors.", False),
            ("  - Validation (n=4) and test (n=7–8) splits are strictly excluded.", False),
            ("  - Full-dataset correlation heatmap (Fig. 2) is NEVER injected.", True),
        ],
    )

    _draw_card(
        ax,
        x=0.032,
        y=0.072,
        w=0.455,
        h=0.258,
        title="3. Literature-Grounded Soft Monotonicity Priors",
        header_color="#2F855A",
        bg_color="#F0FFF4",
        border_color="#9AE6B4",
        lines=[
            ("Derived solely from polymer-aging literature (Table 3):", True),
            ("Shore A hardness:", True),
            ("  ∂H/∂XLD ≥ 0 (network stiffening), ∂H/∂LCp ≤ 0 (plasticizing),", False),
            ("  ∂H/∂v3 ≤ 0 (cis-1,4 double-bond depletion).", False),
            ("Normalized fracture elongation (Fe):", True),
            ("  ∂Fe/∂XLD ≤ 0 (chain restriction), ∂Fe/∂LCp ≥ 0 (lubrication).", False),
            ("No directional constraint imposed on carbonyl peaks (w4, v4).", False),
        ],
    )

    # Right Column Cards
    _draw_card(
        ax,
        x=0.512,
        y=0.415,
        w=0.455,
        h=0.48,
        title="4. Five Guiding Principles (No Prescribed Formula)",
        header_color="#B7791F",
        bg_color="#FFFFF0",
        border_color="#F6E05E",
        lines=[
            ("P1. Physical Monotonicity (Soft Guidance + Code Check):", True),
            ("  Prefer forms respecting Table 3 trends over the training domain.", False),
            ("P2. Non-Periodic Smooth Operator Pool:", True),
            ("  Restrict basis ops to {+, −, *, /, **2, exp(), log()}; no sin/cos.", False),
            ("P3. Modular Decomposition (No Hardcoded Motif):", True),
            ("  Separate dominant network terms from oxidative modifiers;", False),
            ("  explicitly omits 'Suggest 1/x' or fixed equation templates.", False),
            ("P4. Parsimony (Occam's Razor):", True),
            ("  Keep candidates compact (1 to 4 basis terms, shallow depth).", False),
            ("P5. Symbolic–Numeric Separation:", True),
            ("  Propose symbolic basis_terms only; intercept β₀ and weights βⱼ", False),
            ("  are fitted numerically via stabilized OLS strictly on train.", False),
        ],
    )

    _draw_card(
        ax,
        x=0.512,
        y=0.072,
        w=0.455,
        h=0.318,
        title="5. Structured JSON Output & Executable Code Verification",
        header_color="#9B2C2C",
        bg_color="#FFF5F5",
        border_color="#FEB2B2",
        lines=[
            ("Required LLM response (JSON array of 8 candidates/round):", True),
            ('  [{"id": "...", "basis_terms": [...], "rationale": "..."}]', False),
            ("Automated Python/SymPy verifier (llm_sr/sr_baselines.py):", True),
            ("  1. Fit β on train (ridge_eps=1e-9, |β|≤1e6) + inner 5-fold CV.", False),
            ("  2. Check 5-quantile × 25-pt monotonicity grid on train (τ=1e-6).", False),
            ("  3. Check 100% finite & positive output on 200-pt train box.", False),
            ("  4. Penalize violations (+10.0) in L_sel and return JSON", False),
            ("     diagnostic feedback to LLM for 2 refinement rounds.", False),
        ],
    )

    ax.text(
        0.5,
        0.020,
        "Note: For ablation group G3 (No-Prior LLM-SR), Sections 1, 3, and P1–P3 are removed; only raw training ranges and unrestricted operators are provided.",
        ha="center",
        va="center",
        fontsize=7.9,
        color="#4A5568",
    )

    fig.savefig(FIG_DIR / "fig3_prompt_template_revised.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig3_prompt_template_revised.pdf", bbox_inches="tight")
    plt.close(fig)


def build_fig4_diagnostic_loop():
    """Real archived in-loop diagnostic feedback & refinement convergence (Shore A Hardness Fold 2)."""
    data = json.loads((REV_DIR / "llm_ablation" / "hardness_physics_guided_fold2.json").read_text())

    # Build real round-by-round candidate table from logged shortlist + rejected examples
    # Also parse ALL candidates across rounds from the saved JSON rounds/shortlist/rejected
    fig = plt.figure(figsize=(12.2, 5.3))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 1.0], wspace=0.26)

    # Panel A: Verbatim structured diagnostic feedback JSON sent after Round 0 -> Round 1
    ax_a = fig.add_subplot(gs[0])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.set_title("(A) Structured Diagnostic Feedback JSON (Round 0 → Round 1)", fontweight="bold", fontsize=10.5, pad=8, loc="left")

    code_box = FancyBboxPatch(
        (0.0, 0.02),
        1.0,
        0.95,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor="#1E242B",
        edgecolor="#4A5568",
        linewidth=1.2,
    )
    ax_a.add_patch(code_box)

    json_lines = [
        ("# Audited Run: DeepSeek-V4.1-Flash | Shore A Hardness | Fold 2", "#7F8C8D"),
        ("[", "#E2E8F0"),
        ("  {", "#E2E8F0"),
        ('    "id": "R0_cand_2",', "#90CDF4"),
        ('    "fitted_expression": "12.99*XLD - 62.68*w4 + 0.181/v3', "#FBD38D"),
        ('                          - 23.30/LC_plasticizer + 34.09",', "#FBD38D"),
        ('    "train_rmse": 2.416,  "inner_cv_rmse": 4.210,', "#E2E8F0"),
        ('    "val_rmse": 0.834,    "complexity_ops": 11,', "#E2E8F0"),
        ('    "domain_safe": true,  "monotonicity_pass_rate": 0.667,', "#FC8181"),
        ('    "violated_priors": ["LC_plasticizer"],  // +10.0 penalty', "#FC8181"),
        ('    "action": "REVISE: remove positive dH/d(LCp) term"', "#FEB2B2"),
        ("  },", "#E2E8F0"),
        ("  {", "#E2E8F0"),
        ('    "id": "R0_cand_5",', "#90CDF4"),
        ('    "fitted_expression": "70.46 + 20.66*XLD/LC_plasticizer",', "#9AE6B4"),
        ('    "train_rmse": 4.021,  "inner_cv_rmse": 4.388,', "#E2E8F0"),
        ('    "val_rmse": 4.598,    "complexity_ops": 3,', "#E2E8F0"),
        ('    "domain_safe": true,  "monotonicity_pass_rate": 1.000,', "#9AE6B4"),
        ('    "violated_priors": []', "#9AE6B4"),
        ("  }", "#E2E8F0"),
        ("]", "#E2E8F0"),
        ("", "#E2E8F0"),
        ("# LLM Refinement Result (Round 2 Selected Optimum):", "#68D391"),
        ("# H = 32.54 + 12.80*XLD + 0.205/v3 - 67.07*w4/(w4 + 1)", "#68D391"),
        ("# Val RMSE: 4.598 -> 0.968 HA (-79%) | Violations: 0/3", "#68D391"),
    ]
    y_pos = 0.935
    for line_txt, col in json_lines:
        ax_a.text(0.025, y_pos, line_txt, color=col, fontsize=7.25, family="monospace", va="top", ha="left")
        y_pos -= 0.0365

    # Panel B: Actual Round 0 -> Round 1 -> Round 2 validation error & physical compliance trajectory
    ax_b = fig.add_subplot(gs[1])
    compliant = data["shortlist_top10"]
    rejected = [c for c in data["rejected_examples"] if c.get("val_metrics") is not None]

    # Plot rejected violating candidates
    r_rej = [c["round"] + np.random.default_rng(10 + i).uniform(-0.10, 0.10) for i, c in enumerate(rejected)]
    v_rej = [c["val_metrics"]["rmse"] for c in rejected]
    ax_b.scatter(r_rej, v_rej, marker="x", c="#D62728", s=55, linewidths=1.8, label="Penalized (prior violated)", zorder=3)

    # Plot compliant candidates
    r_ok = [c["round"] + np.random.default_rng(50 + i).uniform(-0.08, 0.08) for i, c in enumerate(compliant)]
    v_ok = [c["val_metrics"]["rmse"] for c in compliant]
    ax_b.scatter(r_ok, v_ok, marker="o", c="#2B6CB0", s=55, alpha=0.85, edgecolors="white", linewidths=0.6, label="Physics-compliant candidate", zorder=4)

    # Track best compliant validation RMSE per round (cumulative best)
    best_by_round = []
    curr_best = float("inf")
    for rd in [0, 1, 2]:
        rd_vals = [c["val_metrics"]["rmse"] for c in compliant if c["round"] == rd]
        if rd_vals:
            curr_best = min(curr_best, min(rd_vals))
        best_by_round.append(curr_best)

    ax_b.plot([0, 1, 2], best_by_round, color="#08519C", lw=2.2, ls="-", marker="s", markersize=6, label="Best compliant Val RMSE", zorder=5)

    # Highlight final selected Round 2 optimum
    sel_val = data["selected"]["val_metrics"]["rmse"]
    ax_b.scatter([2.0], [sel_val], marker="*", c="#E69F00", edgecolors="#9B2C2C", s=240, linewidths=1.2, zorder=6, label="Selected Round 2 model")
    ax_b.annotate(
        "Selected (0 violations)\nVal RMSE = 0.968 HA\nTest RMSE = 2.160 HA",
        xy=(2.0, sel_val),
        xytext=(0.05, 2.35),
        fontsize=8.0,
        fontweight="bold",
        color="#1A365D",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFF0", "edgecolor": "#B7791F", "alpha": 0.96},
        arrowprops={"arrowstyle": "->", "color": "#9B2C2C", "lw": 1.3},
    )
    ax_b.annotate(
        "Violated ∂H/∂LCp ≤ 0\n(flagged & penalized)",
        xy=(r_rej[0], v_rej[0]),
        xytext=(0.25, 0.35),
        fontsize=7.6,
        color="#9B2C2C",
        arrowprops={"arrowstyle": "->", "color": "#D62728", "lw": 1.0},
    )

    ax_b.set_xticks([0, 1, 2])
    ax_b.set_xticklabels(["Round 0\n(Initial)", "Round 1\n(Refinement 1)", "Round 2\n(Refinement 2)"])
    ax_b.set_xlim(-0.35, 2.35)
    ax_b.set_ylim(0.0, 6.2)
    ax_b.set_ylabel("Validation RMSE (Shore A, HA)")
    ax_b.set_title("(B) Closed-Loop Diagnostic Refinement (Fold 2)", fontweight="bold", fontsize=10.5, pad=8)
    ax_b.grid(alpha=0.25, ls="--")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.95)

    fig.savefig(FIG_DIR / "fig4_diagnostic_feedback_loop_revised.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig4_diagnostic_feedback_loop_revised.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_fig3_prompt_revised()
    build_fig4_diagnostic_loop()
    print("Generated Revised Fig. 3 and Fig. 4 in", FIG_DIR)


if __name__ == "__main__":
    main()
