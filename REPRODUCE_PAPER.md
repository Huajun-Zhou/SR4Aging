# Reproducing the Paper

This guide details how to verify the released data package, reproduce every table, statistical test, out-of-distribution audit, and figure in **Physics-Guided Symbolic Regression with LLM Assistance for Interpretable Modeling of Polybutadiene Rubber Aging**, and optionally re-run API-backed LLM-SR discovery loops.

---

## 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or with Conda:

```bash
conda env create -f environment.yml
conda activate sr4aging
```

---

## 2. Verify Data Integrity, Splits, and Unit Tests (Offline)

```bash
bash scripts/run_tests.sh
python scripts/verify_repository.py
python scripts/audit_dataset.py
python scripts/generate_split_manifest.py
```

Key verification outputs:
- `paper_artifacts/data/dataset_statistics.csv` — Complete descriptive statistics and 12-entry zero-value audit (Table 2 & Supplementary Note S2).
- `paper_artifacts/data/split_manifest.csv` — Exact mapping from all 37 raw PB experimental aging conditions to canonical folds 1–5 (`train`/`val`/`test`).
- `paper_artifacts/data/repository_checks.json` — Automated row-count and split-integrity verification.

---

## 3. Reproduce Phase-1 Leak-Free Baselines & Evolutionary SR (`G1`, `G2`)

```bash
python scripts/run_revision_baselines.py
```

Evaluates `Full-feature MLR`, `Forward-selected MLR`, `Ridge` (internal `train`-only standardization + CV-tuned regularization), `Default XGBoost`, `Tuned XGBoost`, `G1` (Unconstrained evolutionary SR), and `G2` (Physics-guided evolutionary SR without LLM) across all five canonical folds with strict `train`/`val`/`test` isolation. Outputs are written to `paper_artifacts/revision/baselines/`.

---

## 4. Reproduce or Audit Phase-2 LLM-SR Ablation (`G3`, `G4`)

All 20 canonical fold-level JSON traces (5 folds × 2 targets × 2 regimes: no-prior `G3` and physics-guided `G4`), containing verbatim prompts, candidate pools, stabilized OLS fits, monotonicity/domain diagnostics, and selection scores, are already archived in `paper_artifacts/revision/llm_ablation/`.

To re-run from scratch with an OpenAI-compatible LLM API:

```bash
export DEEPSEEK_API_KEY="your_api_key_here"
python scripts/run_revision_llm_ablation.py \
  --api-base https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY \
  --model deepseek-flash
```

*Note:* LLM generations are stochastic across independent API sessions even at low temperature (`0.4 → 0.2`); exact bit-for-bit verification of reported numbers is supported via the archived JSON traces in `paper_artifacts/revision/llm_ablation/`.

---

## 5. Paired Statistics, PB Group Extrapolation (LOTO/LOSO), and Domain Audit

```bash
python scripts/run_revision_stats_and_logo.py
python scripts/run_domain_extrapolation_audit.py
```

To re-run end-to-end API-backed `G4` across all 6 PB condition groups (3 LOTO temperatures: 50, 60, 70 °C; 3 LOSO pre-strain levels: 5%, 10%, 15% at 60 °C) × 2 targets = 12 group-target evaluations (already archived under `paper_artifacts/revision/stats_and_logo/pb_logo_g4/`):

```bash
python scripts/run_pb_logo_llm.py \
  --api-base https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY \
  --model deepseek-flash
```

Outputs:
- `paper_artifacts/revision/stats_and_logo/paired_statistics.json` (Supplementary Table S2)
- `paper_artifacts/revision/stats_and_logo/logo_summary.csv` & `logo_per_group.csv` (Section 3.4 & Supplementary Table S3.1)
- `paper_artifacts/revision/stats_and_logo/extrapolation_and_sensitivity_audit.json` (0%, +20%, +35% margin stress audit; Supplementary Table S3.2)

---

## 6. External Silicone-Rubber 4-Fold LOTO Validation (PhyAge-EMR B0, *N* = 240)

The curated cohort B0 dataset is included in `resource/datasets/external_silicone_aging/silicone_aging_b0.csv` (optionally rebuilt from the upstream PhyAge-EMR zip archive via `python scripts/prepare_external_silicone_dataset.py --zip-path /path/to/PhyAge-EMR.zip`).

All 8 fold-level LLM traces (`G3`, `G4`) and summary CSVs are archived in `paper_artifacts/revision/external_validation/`. To re-run:

```bash
python scripts/run_external_validation.py \
  --api-base https://api.deepseek.com/v1 \
  --api-key-env DEEPSEEK_API_KEY \
  --model deepseek-flash
```

---

## 7. Evaluate Consensus Equations (`Eq. (3)` & `Eq. (4)`) & Rebuild Figures

Evaluate fixed or per-fold refitted consensus equations across the canonical five folds (reconciling exploratory vs. leak-free Hardness RMSE in Section 3.1 & Supplementary Note S4):

```bash
python scripts/evaluate_symbolic_formula.py \
  --target Fe \
  --expression "0.157 + (2.44 - 0.35*w4 + 16.33*w4**2)/XLD - 1.15*w2"

python scripts/evaluate_symbolic_formula.py \
  --target Hardness \
  --expression "33.94 + 12.63*XLD + 0.192/v3 - 127.35*w4 + 1180.94*w4**2"
```

Regenerate publication figures (`Fig. 4`–`Fig. 8`) from archived artifacts:

```bash
python scripts/generate_revision_figures.py
```

---

## 8. Optional: DSO / uDSR Reference Wrappers

Wrapper scripts for reproducing the upstream DSO/uDSR reference benchmark (`Li et al., 2025`) are located under `external/dso_aging/` with their isolated TensorFlow environment definition in `dso.yml`.
