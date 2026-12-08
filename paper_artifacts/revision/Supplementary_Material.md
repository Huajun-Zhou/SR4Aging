# Supplementary Material

**Manuscript Title:** Physics-Guided Symbolic Regression with LLM Assistance for Interpretable Modeling of Polybutadiene Rubber Aging

This Supplementary Material provides complete verbatim prompts, dataset descriptive statistics and normalization definitions, full reproducibility metadata, shortlisted and rejected candidate equations, fold-by-fold paired statistical comparisons, group out-of-distribution (LOTO/LOSO) validation, applicability-domain stress tests, and external silicone rubber validation.

## Note S1. Complete Editable Prompt Templates

### S1.1 Physics-Guided LLM-SR System Prompt (Example: Shore A Hardness, Fold 3 — Strictly Training Ranges Only)

```text
You are an expert computational materials scientist performing Physics-Guided Symbolic Regression for polybutadiene (PB) thermo-oxidative aging (target: Hardness).

## 1. Domain Variable Semantics (Literature Context)
- w1, w2: Surface IR 2914 and 2840 cm^-1 (C-H backbone stretching; note w2 can be 0 on some samples)
- w3: Surface IR 964 cm^-1 (cis-1,4 C=C unsaturation; decreases during aging)
- w4: Surface IR 1736 cm^-1 (carbonyl C=O oxidation products)
- v1, v2: Cross-section IR 2914 and 2840 cm^-1 (C-H stretch; note v1, v2 can be 0 on some samples)
- v3: Cross-section IR 964 cm^-1 (bulk cis-1,4 C=C unsaturation)
- v4: Cross-section IR 1736 cm^-1 (bulk carbonyl C=O oxidation)
- XLD: Crosslink density measured by low-field NMR (mol/L; increases as network tightens)
- LC_antioxidant: Residual antioxidant content (mg/g)
- LC_plasticizer: Residual plasticizer content (mg/g)

Observed training-split ranges (strictly training data only):
- w1: min=0.04523, max=0.12869, mean=0.087275
- w2: min=0, max=0.03977, mean=0.022533
- w3: min=0.08824, max=0.23097, mean=0.16095
- w4: min=0.02405, max=0.05437, mean=0.040936
- v1: min=0, max=0.13903, mean=0.070187
- v2: min=0, max=0.05076, mean=0.025722
- v3: min=0.07768, max=0.24739, mean=0.17168
- v4: min=0.01689, max=0.06411, mean=0.043709
- XLD: min=2.8661, max=4.1238, mean=3.6446
- LC_antioxidant: min=0.013, max=0.1385, mean=0.041946
- LC_plasticizer: min=7.44, max=13.63, mean=11.345

## 2. Literature-Grounded Soft Monotonicity Priors
These directional trends serve as physics-guided priors checked automatically by executable code over the training domain; models violating these directions or exhibiting numerical singularities are penalized or rejected during screening:
- XLD: expected trend is increasing with respect to Hardness (network stiffening increases resistance to indentation)
- LC_plasticizer: expected trend is decreasing with respect to Hardness (plasticizer increases free volume and softens the matrix)
- v3: expected trend is decreasing with respect to Hardness (double-bond depletion tracks progress toward a harder aged state)

## 3. Five Guiding Principles
1. Physical Monotonicity: Prefer forms whose partial derivatives respect the literature directional priors over the training domain.
2. Non-Periodic Smooth Operators: Restrict operations to {+, -, *, /, **2, exp(), log()}. Do NOT use periodic functions (sin, cos) for non-periodic aging.
3. Modular Structure: Favor additive or ratio combinations separating dominant network effects from secondary oxidative/compositional modifiers.
4. Parsimony (Occam's Razor): Keep models compact (1 to 4 basis terms, low algebraic depth) to prevent overfitting under small sample sizes.
5. Numerical Fitting & Domain Safety: Provide symbolic basis_terms only (intercept and linear coefficients are fitted numerically on the training split); never place zero-valued variables (w2, v1, v2) inside denominators or log().

Return ONLY a valid JSON array of candidate objects. Each object MUST contain:
- "id": short string identifier
- "basis_terms": array of 1 to 4 valid SymPy/Python expressions using ONLY the listed variable names
- "rationale": one-sentence physicochemical justification
```

### S1.2 No-Prior LLM-SR System Prompt (Ablation Control G3: Example Fe, Fold 3)

```text
You are a symbolic regression assistant modeling tabular target 'Fe' from numerical features.
You have NO domain-specific physical priors for this task.

Available input variables (observed training ranges):
- w1: min=0.04523, max=0.12869, mean=0.087275
- w2: min=0, max=0.03977, mean=0.022533
- w3: min=0.08824, max=0.23097, mean=0.16095
- w4: min=0.02405, max=0.05437, mean=0.040936
- v1: min=0, max=0.13903, mean=0.070187
- v2: min=0, max=0.05076, mean=0.025722
- v3: min=0.07768, max=0.24739, mean=0.17168
- v4: min=0.01689, max=0.06411, mean=0.043709
- XLD: min=2.8661, max=4.1238, mean=3.6446
- LC_antioxidant: min=0.013, max=0.1385, mean=0.041946
- LC_plasticizer: min=7.44, max=13.63, mean=11.345

Allowed mathematical operations for basis terms: +, -, *, /, **2, exp(), log(), sin(), cos().
Propose compact symbolic regression models represented as linear combinations of 1 to 5 basis expressions (an intercept beta_0 is added automatically, and linear weights beta_j will be fitted by least squares on training data).

Return ONLY a valid JSON array of candidate objects. Each object MUST contain:
- "id": short string identifier
- "basis_terms": array of 1 to 5 valid SymPy/Python arithmetic expressions using ONLY the listed variable names (e.g., ["w1", "w1*v3", "log(w3)"])
- "rationale": one-sentence justification
Do NOT include numerical regression weights inside basis_terms (fitting is done numerically on the training split).
Avoid dividing by variables whose training minimum is 0 (such as w2, v1, v2) or taking log() of non-positive variables.
```

### S1.3 Initial and Diagnostic Refinement User Prompts (Example: Shore A Hardness, Fold 3)

**Round 0 (Initial Proposal):**
```text
Propose 8 diverse, compact, physically plausible symbolic candidate models for target 'Hardness'. Cover a range of complexities from 1 to 4 basis terms (including simple linear/inverse/logarithmic/exponential/ratio and quadratic modifier candidates). Return ONLY the JSON array.
```

**Round 1 (Structured Diagnostic Feedback & Refinement):**
```text
Refinement round 1 for target 'Hardness'.
Below is the machine-readable diagnostic feedback from fitting and evaluating the previous candidates on the training and validation splits:
[
  {
    "id": "linear_XLD",
    "basis_terms": [
      "XLD"
    ],
    "fitted_expression": "12.9758*XLD + 30.6664",
    "train_rmse": 2.4329,
    "inner_cv_rmse": 2.38738,
    "val_rmse": 1.92565,
    "complexity_ops": 2,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 1.0,
    "violated_priors": []
  },
  {
    "id": "network_plasticizer_ratio",
    "basis_terms": [
      "XLD / LC_plasticizer"
    ],
    "fitted_expression": "73.877 + 12.4591*XLD/LC_plasticizer",
    "train_rmse": 3.87317,
    "inner_cv_rmse": 3.7974,
    "val_rmse": 2.93635,
    "complexity_ops": 3,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 1.0,
    "violated_priors": []
  },
  {
    "id": "bulk_surface_oxidation",
    "basis_terms": [
      "XLD / LC_plasticizer",
      "-v3",
      "w4",
      "v4"
    ],
    "fitted_expression": "-79.5353*v3 + 226.231*v4 + 91.2033*w4 + 74.3748 + 11.0398*XLD/LC_plasticizer",
    "train_rmse": 3.67818,
    "inner_cv_rmse": 4.47964,
    "val_rmse": 3.0872,
    "complexity_ops": 9,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 1.0,
    "violated_priors": []
  },
  {
    "id": "network_plasticizer_linear",
    "basis_terms": [
      "XLD",
      "-LC_plasticizer"
    ],
    "fitted_expression": "0.507352*LC_plasticizer + 13.0753*XLD + 24.5479",
    "train_rmse": 2.31946,
    "inner_cv_rmse": 2.39502,
    "val_rmse": 3.07121,
    "complexity_ops": 4,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 0.6666666666666666,
    "violated_priors": [
      "LC_plasticizer"
    ]
  },
  {
    "id": "logXLD_plasticizer",
    "basis_terms": [
      "log(XLD)",
      "-LC_plasticizer"
    ],
    "fitted_expression": "0.528936*LC_plasticizer + 46.481*log(XLD) + 11.9496",
    "train_rmse": 2.27768,
    "inner_cv_rmse": 2.37627,
    "val_rmse": 3.02182,
    "complexity_ops": 5,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 0.6666666666666666,
    "violated_priors": [
      "LC_plasticizer"
    ]
  },
  {
    "id": "inverse_plasticizer",
    "basis_terms": [
      "XLD",
      "1 / LC_plasticizer"
    ],
    "fitted_expression": "13.1287*XLD + 34.725 - 51.3928/LC_plasticizer",
    "train_rmse": 2.33444,
    "inner_cv_rmse": 2.41541,
    "val_rmse": 3.34006,
    "complexity_ops": 4,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 0.6666666666666666,
    "violated_priors": [
      "LC_plasticizer"
    ]
  },
  {
    "id": "exp_unsaturation_plasticizer",
    "basis_terms": [
      "XLD",
      "exp(-v3)",
      "-LC_plasticizer"
    ],
    "fitted_expression": "0.527413*LC_plasticizer + 13.3325*XLD + 28.4343 - 5.99318*exp(-v3)",
    "train_rmse": 2.31207,
    "inner_cv_rmse": 2.70582,
    "val_rmse": 3.20499,
    "complexity_ops": 7,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 0.3333333333333333,
    "violated_priors": [
      "LC_plasticizer",
      "v3"
    ]
  },
  {
    "id": "quadratic_crosslink_oxidation_modifier",
    "basis_terms": [
      "XLD",
      "XLD**2 / LC_plasticizer",
      "-v3",
      "w4 / (1 + LC_antioxidant)"
    ],
    "fitted_expression": "15.57*XLD + 3.99192*v3 + 11.9046*w4/(LC_antioxidant + 1) + 24.6996 - 3.87081*XLD**2/LC_plasticizer",
    "train_rmse": 2.32224,
    "inner_cv_rmse": 2.86948,
    "val_rmse": 3.13782,
    "complexity_ops": 12,
    "error": null,
    "domain_safe": true,
    "monotonicity_pass_rate": 0.3333333333333333,
    "violated_priors": [
      "LC_plasticizer",
      "v3"
    ]
  }
]

Propose 8 NEW or IMPROVED candidate models (avoid exact duplicates). Fix any monotonicity violations or domain instabilities, prune low-contribution terms to improve inner-CV and validation RMSE, and explore promising compact variations of the best-performing motifs. Return ONLY the JSON array.
```

## Note S2. Polybutadiene Aging Dataset Statistics, Normalization, and Zero-Value Audit

- **Source dataset:** Experimental polybutadiene (PB) thermo-oxidative aging dataset originally published by Li et al. (*J. Mater. Inform.* 2025, Ref. [31]), comprising $N = 37$ independent dumbbell specimens across 6 aging series (`50 °C`, `60 °C`, `70 °C` unstrained; `60 °C` at `5%`, `10%`, `15%` strain; 6 durations `7, 21, 37, 51, 72, 91 d`) plus 1 unaged control specimen (`sample = 0`).
- **Fe normalization:** $F_e = \varepsilon_b / \varepsilon_{b,0}$, where $\varepsilon_{b,0}$ is the fracture elongation of the unaged control specimen (`sample = 0`, $F_e = 1.000$, Shore A hardness = `66.2 HA`, `XLD = 2.8661 mol/L`). Observed range: `[0.664, 1.000]`.
- **Input preprocessing & units:** All 11 physicochemical descriptors enter symbolic regression on their **raw, unstandardized experimental scales** (IR relative peak intensities, `XLD` in mol/L, `LCa` and `LCp` in mg/g). Consequently, fitted numerical coefficients absorb unit conversion factors, and discovered formulas should be interpreted as semi-empirical constitutive relations valid within the observed feature domain.
- **Zero-valued IR entries:** Exactly 12 aged specimens (all `21d` and `51d` specimens across all 6 series) contain exact `0.0` values for `w2`, `v1`, and `v2`. Both the prompt specification and executable domain verifier forbid placing zero-capable variables in denominators or logarithms.

| Column | Symbol | Role | Unit | Preprocessing | Min | Median | Max | Mean | SD | Zeros |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| w1 | omega1 | input | relative intensity | raw (unstandardized) | 0.04523 | 0.09144 | 0.14487 | 0.09051 | 0.02128 | 0 |
| w2 | omega2 | input | relative intensity | raw (unstandardized) | 0.0 | 0.02682 | 0.05383 | 0.0216 | 0.01656 | 12 |
| w3 | omega3 | input | relative intensity | raw (unstandardized) | 0.08824 | 0.16818 | 0.2451 | 0.16569 | 0.03334 | 0 |
| w4 | omega4 | input | relative intensity | raw (unstandardized) | 0.02113 | 0.04186 | 0.07076 | 0.04254 | 0.01018 | 0 |
| v1 | nu1 | input | relative intensity | raw (unstandardized) | 0.0 | 0.0858 | 0.13988 | 0.0665 | 0.05064 | 12 |
| v2 | nu2 | input | relative intensity | raw (unstandardized) | 0.0 | 0.03161 | 0.051 | 0.02441 | 0.01878 | 12 |
| v3 | nu3 | input | relative intensity | raw (unstandardized) | 0.07768 | 0.17839 | 0.24739 | 0.17685 | 0.03768 | 0 |
| v4 | nu4 | input | relative intensity | raw (unstandardized) | 0.01689 | 0.04578 | 0.06917 | 0.04508 | 0.01102 | 0 |
| XLD | XLD | input | mol/L | raw (unstandardized) | 2.8661 | 3.6135 | 4.1238 | 3.65677 | 0.23216 | 0 |
| LC_antioxidant | LCa | input | mg/g | raw (unstandardized) | 0.013 | 0.0371 | 0.1385 | 0.04024 | 0.02097 | 0 |
| LC_plasticizer | LCp | input | mg/g | raw (unstandardized) | 6.92 | 11.58 | 13.63 | 11.20622 | 1.54456 | 0 |
| Fe | Fe | target | dimensionless (normalized to unaged control) | normalized to unaged control sample 0 | 0.664 | 0.828 | 1.0 | 0.81965 | 0.08105 | 0 |
| Hardness | Shore A hardness | target | Shore A (HA) | raw Shore A | 66.2 | 78.6 | 83.7 | 78.11892 | 3.7331 | 0 |

## Note S3. Full Reproducibility Configuration & Executable Diagnostic Protocol

| Parameter | Specification |
| --- | --- |
| LLM Model & Endpoint | `deepseek-flash` (`DeepSeek-V4.1-Flash`), `https://api.deepseek.com/v1` |
| API Access Timestamp (UTC) | `2026-12-04T15:54:41.837029+00:00` |
| Generation & Refinement Schedule | `8` candidates/round × `3` rounds (initial + `2` diagnostic refinement rounds); temperature `0.4` → `0.2`; base seed `42` |
| Allowed Operators | G4 / G2 (Physics-Guided): `{+, -, *, /, **2, exp, log}` (no periodic functions); G3 / G1 (Unconstrained): `{+, -, *, /, **2, exp, log, sin, cos}` |
| Coefficient Fitting | Stabilized OLS (`ridge_eps = 1e-9` on non-intercept diagonal; coefficient magnitude bound `\|beta\| <= 1e6`) fitted strictly on each fold's `train` split (25–26 samples) |
| Complexity Metric | `complexity_score = ast_ops + 0.5 * symbol_count` (SymPy `count_ops`), plus explicit parameter count `n_params` |
| Executable Monotonicity Check | Evaluated strictly over each fold's `train` empirical domain `[train_min, train_max]` along 25-point linear grids anchored at 5 quantile profiles (10th, 25th, 50th, 75th, 90th), tolerance `1e-6`. Status classified as `satisfied`, `neutral_absent` (feature omitted), or `violated`. |
| Domain Safety Check | 100% finite and strictly positive predictions over all `train` samples and 200 random points inside the `train` hyper-box. |
| Candidate Selection Rule | Scale-invariant multi-objective score strictly on `train` + `val` (test set never accessed): `0.55*(val_RMSE/std_y) + 0.45*(inner_5fold_CV_RMSE/std_y) + 0.015*complexity_score + 10.0*violation_flag` (G4/G2); no physics penalty or complexity penalty in G3. |
| Software Versions | Python `3.14.7`, NumPy `2.5.5`, SciPy `1.18.1`, SymPy `1.14.0`, scikit-learn `1.9.1`, XGBoost `3.4.1` |

## Note S4. Reconciliation of Hardness RMSE Values Across Evaluation Stages

| Evaluation Stage / Artifact | Test RMSE (Mean ± SD) | Explanation |
| --- | --- | --- |
| Original Manuscript Table 4 | 2.100 ± 0.680 | Exploratory fixed candidate evaluation reported in initial submission. |
| Original Fig. 4 (`diagnostic_report_hardness.json`) | 2.244 ± 0.854 | Post-hoc fixed-coefficient diagnostic audit of Eq. (4) over 5 independent random 7:1:2 splits (26/4/7, seeds 1–5, `refit=false`). |
| Fixed Eq. (4) on Canonical 5 Folds (`hardness_formula_report.json`) | 2.182 ± 0.690 | Fixed-coefficient Eq. (4) evaluated on the canonical disjoint 5-fold partition (`1_aging_csv`, `refit=false`). |
| Strict Per-Fold Refit of Eq. (4) Skeleton (Train Only) | 2.574 ± 0.976 | Eq. (4) symbolic skeleton refitted strictly on each canonical fold's `train` split (removes coefficient leakage). |
| **Revised Leak-Free G4 Physics-Guided LLM-SR (Primary Table 4)** | **2.328 ± 0.819** | **End-to-end strictly leak-free per-fold discovery, fitting, and validation selection (`test` held out until final evaluation).** |

## Table S1. Shortlisted Candidate Equations and Rejection Audit (Representative Fold 3, G4 Physics-Guided LLM-SR)

### S1.Fe (Fold 3)

| ID | Fitted Expression | Train RMSE | Inner-CV RMSE | Val RMSE | Comp (Params) | Physics | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `0.0808187 + 2.67917/XLD` | 0.0568 | 0.0644 | 0.0827 | 2.5 (2p) | Pass | **Selected (Rank #1)** |
| C2 | `-0.590971*v4 + 0.0848694 + 2.75819/XLD` | 0.0564 | 0.0651 | 0.0799 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C3 | `0.0568697*v3/v4 - 0.126898 + 2.61403/XLD` | 0.0545 | 0.0648 | 0.0788 | 6.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C4 | `-0.0952032*v3 + 0.0817881 + 2.73495/XLD` | 0.0567 | 0.0663 | 0.0814 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C5 | `0.900212*w4 + 0.0191373 + 2.76926/XLD` | 0.0564 | 0.0666 | 0.0814 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C6 | `0.0249949 + 0.0218325*w4/v4 + 2.80057/XLD` | 0.0561 | 0.0655 | 0.0800 | 6.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C7 | `0.129138*w3 + 0.0467428 + 2.72739/XLD` | 0.0567 | 0.0677 | 0.0819 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C8 | `-0.0547102*LC_antioxidant + 0.0701007 + 2.72638/XLD` | 0.0568 | 0.0669 | 0.0828 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C9 | `-0.515473*v4 + 0.807523*w4 + 0.0290215 + 2.8289/XLD` | 0.0561 | 0.0706 | 0.0787 | 7.5 (4p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C10 | `0.0531142*XLD - 0.289704 + 3.32111/XLD` | 0.0567 | 0.0749 | 0.0820 | 4.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| Rej-1 | `0.756821*LC_antioxidant - 0.0139349*LC_plasticizer - 0.170421*XLD + 1.56676` | 0.0543 | 0.0698 | 0.0854 | 7.5 | Fail | Rejected (Monotonicity/domain violation) |
| Rej-2 | `0.03115*log(LC_antioxidant) - 0.156979*log(LC_plasticizer) + 0.661207 + 2.32288/XLD` | 0.0536 | 0.0699 | 0.0828 | 9.5 | Fail | Rejected (Monotonicity/domain violation) |
| Rej-3 | `-0.0112842*LC_plasticizer - 0.23029*XLD - 0.120521*v3 + 0.195648*w3 + 1.77584` | 0.0551 | 0.0709 | 0.0898 | 10.0 | Fail | Rejected (Monotonicity/domain violation) |

### S1.Shore A Hardness (Fold 3)

| ID | Fitted Expression | Train RMSE | Inner-CV RMSE | Val RMSE | Comp (Params) | Physics | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C1 | `12.9758*XLD + 30.6664` | 2.4329 | 2.3874 | 1.9257 | 2.5 (2p) | Pass | **Selected (Rank #1)** |
| C2 | `12.8803*XLD + 11.5997*w4 + 30.5394` | 2.4313 | 2.4628 | 1.8195 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C3 | `12.8226*XLD + 15.5822*w4/(LC_antioxidant + 1) + 30.6117` | 2.4302 | 2.4650 | 1.7794 | 7.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C4 | `13.2699*w4/(LC_antioxidant + 1) + 45.5437*log(XLD) + 18.6384` | 2.4008 | 2.4603 | 1.6904 | 8.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C5 | `13.0331*XLD + 5.16847*v4 + 30.2314` | 2.4323 | 2.6911 | 1.9527 | 5.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C6 | `11.6281*XLD + 13.1857*w4/(LC_antioxidant + 1) + 13.8541 + 22.0845/(LC_antioxidant + 1)` | 2.4060 | 2.6384 | 1.5093 | 10.5 (4p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C7 | `6.56688*v4/(LC_antioxidant + 1) + 46.1858*log(XLD) + 18.0559` | 2.4018 | 2.6776 | 1.8470 | 8.5 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C8 | `-3.79046*XLD**2 + 39.8202*XLD + 12.4169*w4/(LC_antioxidant + 1) - 17.0951` | 2.3907 | 2.9430 | 1.5988 | 10.5 (4p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C9 | `12.954*XLD + 29.8059 + 11.5668*(v4 + w4)/(LC_antioxidant + 1)` | 2.4290 | 2.6830 | 1.8774 | 10.0 (3p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| C10 | `12.8802*XLD + 9.00734*v4/(LC_antioxidant + 1) + 17.0032*w4/(LC_antioxidant + 1) + 29.9683` | 2.4285 | 2.7758 | 1.8156 | 12.0 (4p) | Pass | Not selected (higher composite val/CV/complexity loss) |
| Rej-1 | `0.507352*LC_plasticizer + 13.0753*XLD + 24.5479` | 2.3195 | 2.3950 | 3.0712 | 5.0 | Fail | Rejected (Monotonicity/domain violation) |
| Rej-2 | `0.528936*LC_plasticizer + 46.481*log(XLD) + 11.9496` | 2.2777 | 2.3763 | 3.0218 | 6.0 | Fail | Rejected (Monotonicity/domain violation) |
| Rej-3 | `13.1287*XLD + 34.725 - 51.3928/LC_plasticizer` | 2.3344 | 2.4154 | 3.3401 | 5.0 | Fail | Rejected (Monotonicity/domain violation) |

## Table S2. Fold-by-Fold Test RMSE and Paired Statistical Comparisons (Canonical 5-Fold Partition)

### S2.Fe Per-Fold Test RMSE

| Method | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± SD |
| --- | --- | --- | --- | --- | --- | --- |
| MLR_all | 0.0805 | 0.1187 | 0.1067 | 0.0809 | 0.0756 | 0.0925 ± 0.0170 |
| MLR_forward | 0.0654 | 0.0586 | 0.0781 | 0.0879 | 0.0808 | 0.0741 ± 0.0107 |
| Ridge | 0.0671 | 0.0783 | 0.0722 | 0.0711 | 0.0700 | 0.0717 ± 0.0037 |
| XGBoost_default | 0.0762 | 0.0811 | 0.0679 | 0.0756 | 0.0650 | 0.0732 ± 0.0059 |
| XGBoost_tuned | 0.0833 | 0.0733 | 0.0610 | 0.0860 | 0.0629 | 0.0733 ± 0.0102 |
| G1_Unconstrained_SR | 0.0748 | 0.0825 | 0.0995 | 0.8038 | 0.0813 | 0.2284 ± 0.2878 |
| G2_Physics_Guided_SR_NoLLM | 0.0701 | 0.0523 | 0.0776 | 0.0799 | 0.0823 | 0.0724 ± 0.0109 |
| G3_LLM_SR_NoPrior | 0.0523 | 0.0550 | 0.0793 | 0.0878 | 0.0773 | 0.0703 ± 0.0141 |
| G4_Physics_Guided_LLM_SR | 0.0686 | 0.0707 | 0.0819 | 0.0848 | 0.0674 | 0.0747 ± 0.0072 |

### S2.Fe Paired Differences (`G4_Physics_Guided_LLM_SR` minus Baseline)

| Comparison (A vs B) | Mean ΔRMSE | 95% t-CI | 95% Bootstrap CI | Paired t p | Wilcoxon p | A Wins |
| --- | --- | --- | --- | --- | --- | --- |
| G4_Physics_Guided_LLM_SR_vs_G1_Unconstrained_SR | -0.1537 | [-0.5461, +0.2387] | [-0.4369, -0.0096] | 0.3380 | 0.0625 | 5/5 |
| G4_Physics_Guided_LLM_SR_vs_G2_Physics_Guided_SR_NoLLM | +0.0022 | [-0.0127, +0.0172] | [-0.0071, +0.0116] | 0.6999 | 0.6250 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_G3_LLM_SR_NoPrior | +0.0043 | [-0.0100, +0.0187] | [-0.0046, +0.0133] | 0.4466 | 0.6250 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_MLR_all | -0.0178 | [-0.0423, +0.0067] | [-0.0340, -0.0041] | 0.1138 | 0.1250 | 4/5 |
| G4_Physics_Guided_LLM_SR_vs_MLR_forward | +0.0005 | [-0.0113, +0.0123] | [-0.0072, +0.0074] | 0.9070 | 0.8125 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_Ridge | +0.0030 | [-0.0079, +0.0138] | [-0.0038, +0.0097] | 0.4917 | 0.6250 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_XGBoost_default | +0.0015 | [-0.0115, +0.0146] | [-0.0067, +0.0098] | 0.7620 | 0.8125 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_XGBoost_tuned | +0.0014 | [-0.0148, +0.0175] | [-0.0082, +0.0121] | 0.8253 | 1.0000 | 3/5 |
| G2_vs_G1 | -0.1559 | [-0.5504, +0.2386] | [-0.4401, -0.0059] | 0.3341 | 0.1250 | 4/5 |

### S2.Hardness Per-Fold Test RMSE

| Method | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean ± SD |
| --- | --- | --- | --- | --- | --- | --- |
| MLR_all | 2.7783 | 7.1481 | 3.7442 | 4.9035 | 2.9815 | 4.3111 ± 1.6024 |
| MLR_forward | 1.9299 | 1.7725 | 2.5577 | 3.9282 | 1.6476 | 2.3672 ± 0.8409 |
| Ridge | 2.2528 | 3.0904 | 3.0624 | 4.3540 | 2.3658 | 3.0251 ± 0.7487 |
| XGBoost_default | 3.9686 | 2.9045 | 2.5050 | 5.7542 | 1.4997 | 3.3264 ± 1.4489 |
| XGBoost_tuned | 3.3792 | 2.5760 | 2.3363 | 5.7689 | 1.1597 | 3.0440 ± 1.5368 |
| G1_Unconstrained_SR | 2.9976 | 2.4885 | 3.1080 | 5.5850 | 3.4133 | 3.5185 ± 1.0754 |
| G2_Physics_Guided_SR_NoLLM | 1.9323 | 1.7725 | 2.3484 | 4.5262 | 1.8325 | 2.4824 ± 1.0416 |
| G3_LLM_SR_NoPrior | 1.8221 | 2.1435 | 2.9976 | 3.9076 | 2.7077 | 2.7157 ± 0.7247 |
| G4_Physics_Guided_LLM_SR | 1.9251 | 2.1600 | 2.0083 | 3.9282 | 1.6194 | 2.3282 ± 0.8192 |

### S2.Hardness Paired Differences (`G4_Physics_Guided_LLM_SR` minus Baseline)

| Comparison (A vs B) | Mean ΔRMSE | 95% t-CI | 95% Bootstrap CI | Paired t p | Wilcoxon p | A Wins |
| --- | --- | --- | --- | --- | --- | --- |
| G4_Physics_Guided_LLM_SR_vs_G1_Unconstrained_SR | -1.1903 | [-1.9107, -0.4698] | [-1.6222, -0.7430] | 0.0101 | 0.0625 | 5/5 |
| G4_Physics_Guided_LLM_SR_vs_G2_Physics_Guided_SR_NoLLM | -0.1542 | [-0.6146, +0.3062] | [-0.4282, +0.1507] | 0.4051 | 0.4375 | 4/5 |
| G4_Physics_Guided_LLM_SR_vs_G3_LLM_SR_NoPrior | -0.3875 | [-1.1283, +0.3533] | [-0.8467, +0.0528] | 0.2201 | 0.8125 | 2/5 |
| G4_Physics_Guided_LLM_SR_vs_MLR_all | -1.9829 | [-4.1128, +0.1470] | [-3.5107, -1.0038] | 0.0610 | 0.0625 | 5/5 |
| G4_Physics_Guided_LLM_SR_vs_MLR_forward | -0.0390 | [-0.4532, +0.3753] | [-0.3316, +0.2259] | 0.8068 | 0.6250 | 3/5 |
| G4_Physics_Guided_LLM_SR_vs_Ridge | -0.6968 | [-1.0868, -0.3069] | [-0.9431, -0.4506] | 0.0077 | 0.0625 | 5/5 |
| G4_Physics_Guided_LLM_SR_vs_XGBoost_default | -0.9982 | [-2.1334, +0.1370] | [-1.6967, -0.2997] | 0.0711 | 0.1250 | 4/5 |
| G4_Physics_Guided_LLM_SR_vs_XGBoost_tuned | -0.7158 | [-1.8660, +0.4344] | [-1.4011, -0.0305] | 0.1591 | 0.3125 | 4/5 |
| G2_vs_G1 | -1.0361 | [-1.4649, -0.6073] | [-1.3122, -0.7946] | 0.0026 | 0.0625 | 5/5 |

## Table S3. Group Out-of-Distribution Validation (LOTO / LOSO) and Domain Extrapolation Stress Test

| Target | Protocol | Held-Out Group | n | Method | Test RMSE | Test MAE |
| --- | --- | --- | --- | --- | --- | --- |
| Fe | LOTO | 50C_0pct | 6 | MLR_all | 0.0460 | 0.0391 |
| Fe | LOTO | 50C_0pct | 6 | Ridge | 0.0519 | 0.0425 |
| Fe | LOTO | 50C_0pct | 6 | XGBoost_tuned | 0.0617 | 0.0537 |
| Fe | LOTO | 50C_0pct | 6 | Manuscript_Skeleton_Refit | 0.0538 | 0.0418 |
| Fe | LOTO | 50C_0pct | 6 | G1_Unconstrained_SR | 0.0708 | 0.0530 |
| Fe | LOTO | 50C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 0.0619 | 0.0493 |
| Fe | LOTO | 60C_0pct | 6 | MLR_all | 0.0726 | 0.0649 |
| Fe | LOTO | 60C_0pct | 6 | Ridge | 0.0478 | 0.0399 |
| Fe | LOTO | 60C_0pct | 6 | XGBoost_tuned | 0.0835 | 0.0683 |
| Fe | LOTO | 60C_0pct | 6 | Manuscript_Skeleton_Refit | 0.0406 | 0.0277 |
| Fe | LOTO | 60C_0pct | 6 | G1_Unconstrained_SR | 0.0548 | 0.0456 |
| Fe | LOTO | 60C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 0.0455 | 0.0322 |
| Fe | LOTO | 70C_0pct | 6 | MLR_all | 0.1168 | 0.1073 |
| Fe | LOTO | 70C_0pct | 6 | Ridge | 0.1039 | 0.0942 |
| Fe | LOTO | 70C_0pct | 6 | XGBoost_tuned | 0.0984 | 0.0796 |
| Fe | LOTO | 70C_0pct | 6 | Manuscript_Skeleton_Refit | 0.0706 | 0.0611 |
| Fe | LOTO | 70C_0pct | 6 | G1_Unconstrained_SR | 0.0997 | 0.0849 |
| Fe | LOTO | 70C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 0.1238 | 0.1155 |
| Fe | LOSO | 60C_5% | 6 | MLR_all | 0.0609 | 0.0568 |
| Fe | LOSO | 60C_5% | 6 | Ridge | 0.0566 | 0.0463 |
| Fe | LOSO | 60C_5% | 6 | XGBoost_tuned | 0.0725 | 0.0571 |
| Fe | LOSO | 60C_5% | 6 | Manuscript_Skeleton_Refit | 0.0707 | 0.0545 |
| Fe | LOSO | 60C_5% | 6 | G1_Unconstrained_SR | 0.0729 | 0.0545 |
| Fe | LOSO | 60C_5% | 6 | G2_Physics_Guided_SR_NoLLM | 0.0884 | 0.0730 |
| Fe | LOSO | 60C_10% | 6 | MLR_all | 0.1257 | 0.1050 |
| Fe | LOSO | 60C_10% | 6 | Ridge | 0.1049 | 0.0967 |
| Fe | LOSO | 60C_10% | 6 | XGBoost_tuned | 0.1158 | 0.1013 |
| Fe | LOSO | 60C_10% | 6 | Manuscript_Skeleton_Refit | 0.1068 | 0.1000 |
| Fe | LOSO | 60C_10% | 6 | G1_Unconstrained_SR | 0.1168 | 0.1055 |
| Fe | LOSO | 60C_10% | 6 | G2_Physics_Guided_SR_NoLLM | 0.1104 | 0.1017 |
| Fe | LOSO | 60C_15% | 6 | MLR_all | 0.1216 | 0.0995 |
| Fe | LOSO | 60C_15% | 6 | Ridge | 0.0979 | 0.0783 |
| Fe | LOSO | 60C_15% | 6 | XGBoost_tuned | 0.0900 | 0.0803 |
| Fe | LOSO | 60C_15% | 6 | Manuscript_Skeleton_Refit | 0.0979 | 0.0748 |
| Fe | LOSO | 60C_15% | 6 | G1_Unconstrained_SR | 0.1637 | 0.1396 |
| Fe | LOSO | 60C_15% | 6 | G2_Physics_Guided_SR_NoLLM | 0.1360 | 0.1074 |
| Hardness | LOTO | 50C_0pct | 6 | MLR_all | 4.2728 | 3.9024 |
| Hardness | LOTO | 50C_0pct | 6 | Ridge | 4.9912 | 4.6089 |
| Hardness | LOTO | 50C_0pct | 6 | XGBoost_tuned | 5.1627 | 4.8042 |
| Hardness | LOTO | 50C_0pct | 6 | Manuscript_Skeleton_Refit | 4.7021 | 4.2893 |
| Hardness | LOTO | 50C_0pct | 6 | G1_Unconstrained_SR | 5.8477 | 5.5170 |
| Hardness | LOTO | 50C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 5.0427 | 4.7518 |
| Hardness | LOTO | 60C_0pct | 6 | MLR_all | 3.4984 | 2.8390 |
| Hardness | LOTO | 60C_0pct | 6 | Ridge | 2.5610 | 2.2392 |
| Hardness | LOTO | 60C_0pct | 6 | XGBoost_tuned | 3.1727 | 2.4268 |
| Hardness | LOTO | 60C_0pct | 6 | Manuscript_Skeleton_Refit | 2.4499 | 2.0528 |
| Hardness | LOTO | 60C_0pct | 6 | G1_Unconstrained_SR | 2.9965 | 2.6560 |
| Hardness | LOTO | 60C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 1.8328 | 1.5462 |
| Hardness | LOTO | 70C_0pct | 6 | MLR_all | 4.0970 | 3.7055 |
| Hardness | LOTO | 70C_0pct | 6 | Ridge | 3.0170 | 2.8136 |
| Hardness | LOTO | 70C_0pct | 6 | XGBoost_tuned | 4.5521 | 4.2140 |
| Hardness | LOTO | 70C_0pct | 6 | Manuscript_Skeleton_Refit | 2.2482 | 1.5942 |
| Hardness | LOTO | 70C_0pct | 6 | G1_Unconstrained_SR | 2.8724 | 2.5248 |
| Hardness | LOTO | 70C_0pct | 6 | G2_Physics_Guided_SR_NoLLM | 3.1051 | 2.8801 |
| Hardness | LOSO | 60C_5% | 6 | MLR_all | 5.5549 | 4.3132 |
| Hardness | LOSO | 60C_5% | 6 | Ridge | 4.7772 | 3.7988 |
| Hardness | LOSO | 60C_5% | 6 | XGBoost_tuned | 3.2876 | 2.3077 |
| Hardness | LOSO | 60C_5% | 6 | Manuscript_Skeleton_Refit | 4.7562 | 2.8060 |
| Hardness | LOSO | 60C_5% | 6 | G1_Unconstrained_SR | 7.8332 | 5.5663 |
| Hardness | LOSO | 60C_5% | 6 | G2_Physics_Guided_SR_NoLLM | 3.7812 | 2.2844 |
| Hardness | LOSO | 60C_10% | 6 | MLR_all | 1.5805 | 1.0547 |
| Hardness | LOSO | 60C_10% | 6 | Ridge | 0.9887 | 0.8283 |
| Hardness | LOSO | 60C_10% | 6 | XGBoost_tuned | 1.3561 | 1.0204 |
| Hardness | LOSO | 60C_10% | 6 | Manuscript_Skeleton_Refit | 1.8664 | 1.5916 |
| Hardness | LOSO | 60C_10% | 6 | G1_Unconstrained_SR | 1.8526 | 1.6466 |
| Hardness | LOSO | 60C_10% | 6 | G2_Physics_Guided_SR_NoLLM | 1.4799 | 1.2708 |
| Hardness | LOSO | 60C_15% | 6 | MLR_all | 4.0585 | 3.1951 |
| Hardness | LOSO | 60C_15% | 6 | Ridge | 1.9636 | 1.6452 |
| Hardness | LOSO | 60C_15% | 6 | XGBoost_tuned | 2.5299 | 2.2855 |
| Hardness | LOSO | 60C_15% | 6 | Manuscript_Skeleton_Refit | 2.2927 | 2.0841 |
| Hardness | LOSO | 60C_15% | 6 | G1_Unconstrained_SR | 2.3568 | 1.7863 |
| Hardness | LOSO | 60C_15% | 6 | G2_Physics_Guided_SR_NoLLM | 1.7403 | 1.5034 |
| Fe | LOTO | 50C_0pct | 6 | G4_Physics_Guided_LLM_SR | 0.0554 | 0.0427 |
| Fe | LOTO | 60C_0pct | 6 | G4_Physics_Guided_LLM_SR | 0.0505 | 0.0369 |
| Fe | LOTO | 70C_0pct | 6 | G4_Physics_Guided_LLM_SR | 0.1033 | 0.0918 |
| Fe | LOSO | 60C_5% | 6 | G4_Physics_Guided_LLM_SR | 0.0781 | 0.0607 |
| Fe | LOSO | 60C_10% | 6 | G4_Physics_Guided_LLM_SR | 0.1388 | 0.1363 |
| Fe | LOSO | 60C_15% | 6 | G4_Physics_Guided_LLM_SR | 0.1225 | 0.1013 |
| Hardness | LOTO | 50C_0pct | 6 | G4_Physics_Guided_LLM_SR | 4.3789 | 4.0606 |
| Hardness | LOTO | 60C_0pct | 6 | G4_Physics_Guided_LLM_SR | 2.0104 | 1.7919 |
| Hardness | LOTO | 70C_0pct | 6 | G4_Physics_Guided_LLM_SR | 2.2153 | 1.8645 |
| Hardness | LOSO | 60C_5% | 6 | G4_Physics_Guided_LLM_SR | 3.3640 | 2.2499 |
| Hardness | LOSO | 60C_10% | 6 | G4_Physics_Guided_LLM_SR | 1.6317 | 1.4122 |
| Hardness | LOSO | 60C_15% | 6 | G4_Physics_Guided_LLM_SR | 2.0549 | 1.7697 |

### S3.2 Applicability-Domain Extrapolation Stress Test (0%, +20%, +35% Margin Outside Observed Box)

| Model | Expression | 0% Margin Range | +20% Margin Range | +35% Margin Range | Physics Audit |
| --- | --- | --- | --- | --- | --- |
| Eq10_Fe_manuscript | `0.157 + (2.44 - 0.35*w4 + 16.33*w4**2)/XLD - 1.15*w2` | [0.695, 1.020] | [0.648, 1.109] | [0.615, 1.178] | Pass |
| G4_Fe_consensus_2param | `0.1254 + 2.5281/XLD` | [0.739, 1.007] | [0.703, 1.092] | [0.679, 1.167] | Pass |
| Eq6_Hardness_manuscript | `33.94 + 12.63*XLD + 0.192/v3 - 127.35*w4 + 1180.94*w4**2` | [67.752, 85.288] | [64.367, 91.459] | [62.056, 99.276] | Pass |
| G4_Hardness_consensus_2param | `32.26 + 12.54*XLD` | [68.201, 83.963] | [65.051, 87.123] | [62.686, 89.488] | Pass |

## Table S4. External Independent Validation on Silicone Rubber Multi-Field Aging (4-Fold LOTO: 70/90/110/130 °C)

Dataset: Baseline B0 cohort of silver-coated aluminum filled silicone rubber gaskets (`PhyAge-EMR`, 48 independent specimens × 5 checkpoints = 240 records; source: `https://github.com/a18907052542-lang/PhyAge-EMR`). Target: normalized contact-force retention $F/F_0$.

| Method | LOTO Test RMSE | LOTO Test MAE | Mean R² | Avg Complexity | Physics Violations |
| --- | --- | --- | --- | --- | --- |
| MLR_all | 0.0336 ± 0.0093 | 0.0281 | 0.9386 | — | — |
| Ridge | 0.0334 ± 0.0094 | 0.0280 | 0.9389 | — | — |
| XGBoost_tuned | 0.0435 ± 0.0122 | 0.0345 | 0.9316 | — | — |
| G1_Unconstrained_SR | 0.0110 ± 0.0008 | 0.0088 | 0.9944 | 16.4 | 1/4 |
| G2_Physics_Guided_SR_NoLLM | 0.0119 ± 0.0011 | 0.0094 | 0.9934 | 13.4 | 0/4 |
| G3_LLM_SR_NoPrior | 0.0160 ± 0.0033 | 0.0128 | 0.9905 | 14.9 | 3/4 |
| G4_Physics_Guided_LLM_SR | 0.0306 ± 0.0099 | 0.0260 | 0.9498 | 11.1 | 0/4 |

### S4.2 External Silicone Rubber Expressions Discovered by G4 Physics-Guided LLM-SR

| Held-Out T | Discovered Expression | Test RMSE | Test MAE | Physics Audit |
| --- | --- | --- | --- | --- |
| 70 °C | `0.563694*CI_surface**2 - 1.75635*CI_surface - 0.00120537*T_degC*(2*CI_surface + 1) + 0.00254811*compression_percent + 1.12936` | 0.0392 | 0.0317 | Pass |
| 90 °C | `-0.287248*CI_core - 0.181378*CI_surface*exp(T_degC/30 - 10/3) - 1.47437*CI_surface + 0.00186297*exp(T_degC/30 - 10/3) + 1.03091` | 0.0181 | 0.0151 | Pass |
| 110 °C | `-1.72923*CI_surface - 0.00117197*T_degC + 1.13168` | 0.0237 | 0.0205 | Pass |
| 130 °C | `-1.70271*CI_surface - 0.000920919*T_degC + 0.00192282*compression_percent + 1.07904` | 0.0415 | 0.0368 | Pass |
