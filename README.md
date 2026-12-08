# SR4Aging: Physics-Guided Symbolic Regression with LLM Assistance for Polybutadiene Rubber Aging

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/)
<!-- After linking this repository to Zenodo and creating Release v1.0.0, replace the badge below with your Zenodo DOI badge -->
<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->

Official code, processed datasets, canonical and out-of-distribution splits, verbatim prompts, executable monotonicity verifiers, and archived fold-level symbolic-regression traces accompanying the manuscript:

> **Physics-Guided Symbolic Regression with LLM Assistance for Interpretable Modeling of Polybutadiene Rubber Aging**  
> Huajun Zhou<sup>1</sup>, Guozhu Jia<sup>1,*</sup>  
> <sup>1</sup>College of Physics and Electronic Engineering, Sichuan Normal University, Chengdu, China

![Workflow Overview](./assets/framework.jpg)

---

## Overview

Thermo-oxidative aging datasets for elastomers are typically small, noisy, and strongly collinear, causing unconstrained symbolic regression (SR) to produce over-complex or physically inconsistent equations. **SR4Aging** translates qualitative elastomer-aging knowledge from the literature into **soft prompt-level directional priors** paired with **executable code-level training-domain verification** inside an automated *generate–fit–diagnose–refine* loop, enforcing strict `train`/`val`/`test` isolation throughout search, parameter fitting, tuning, and model selection.

### Key Verified Results (Strictly Leak-Free Canonical 5-Fold PB Benchmark, *N* = 37)

| Target | Method | Test RMSE (Mean ± SD) | Test MAE (Mean ± SD) | Avg. AST Complexity (*N*<sub>params</sub>) | Physics Violations |
| --- | --- | :---: | :---: | :---: | :---: |
| **Shore A hardness (HA)** | Full-feature MLR (11 inputs) | 4.311 ± 1.602 | 3.501 ± 1.113 | — (12.0) | — |
| | Forward-selected MLR | 2.367 ± 0.841 | 1.999 ± 0.691 | — (2.6) | — |
| | Ridge (CV-tuned) | 3.025 ± 0.749 | 2.552 ± 0.525 | — (12.0) | — |
| | XGBoost (default) | 3.326 ± 1.449 | 2.687 ± 1.039 | Black-box | — |
| | XGBoost (tuned) | 3.044 ± 1.537 | 2.461 ± 1.158 | Black-box | — |
| | G1: Unconstrained SR (No LLM, No Phys) | 3.519 ± 1.075 | 2.884 ± 0.688 | 19.8 (6.8) | 4/5 (80%) |
| | G2: Physics-Guided SR (No LLM, With Phys) | 2.482 ± 1.042 | 2.166 ± 0.940 | 3.5 (2.2) | **0/5 (0%)** |
| | G3: LLM-SR without Prior (LLM, No Phys) | 2.716 ± 0.725 | 2.210 ± 0.663 | 11.1 (3.8) | 3/5 (60%) |
| | **G4: Physics-Guided LLM-SR (Full)** | **2.328 ± 0.819** | **1.925 ± 0.686** | **4.1 (2.4)** | **0/5 (0%)** |
| ***F*<sub>e</sub> (normalized)** | Full-feature MLR (11 inputs) | 0.0925 ± 0.0170 | 0.0758 ± 0.0138 | — (12.0) | — |
| | Forward-selected MLR | 0.0741 ± 0.0107 | 0.0604 ± 0.0082 | — (4.2) | — |
| | Ridge (CV-tuned) | 0.0717 ± 0.0037 | 0.0576 ± 0.0032 | — (12.0) | — |
| | XGBoost (default) | 0.0732 ± 0.0059 | 0.0574 ± 0.0040 | Black-box | — |
| | XGBoost (tuned) | 0.0733 ± 0.0102 | 0.0595 ± 0.0109 | Black-box | — |
| | G1: Unconstrained SR (No LLM, No Phys) | 0.2284 ± 0.2878 | 0.1264 ± 0.1187 | 14.4 (5.2) | 5/5 (100%) |
| | G2: Physics-Guided SR (No LLM, With Phys) | 0.0724 ± 0.0109 | 0.0561 ± 0.0099 | 5.8 (2.8) | **0/5 (0%)** |
| | G3: LLM-SR without Prior (LLM, No Phys) | 0.0703 ± 0.0141 | 0.0575 ± 0.0104 | 18.6 (6.0) | 3/5 (60%) |
| | **G4: Physics-Guided LLM-SR (Full)** | **0.0747 ± 0.0072** | **0.0625 ± 0.0042** | **3.0 (2.0)** | **0/5 (0%)** |

- **PB Out-of-Distribution Group Validation (LOTO & LOSO, 12 group-target evaluations):** `G4` maintains **0/12 physical violations** and achieves the lowest Shore A hardness LOTO RMSE (`2.868 ± 1.071 HA`, −33.2% vs. tuned XGBoost `4.296 HA`).
- **External Silicone-Rubber Validation (PhyAge-EMR Cohort B0, *N* = 240, 4-Fold LOTO):** `G4` transfers with **0/4 physical violations** (`RMSE = 0.0306 ± 0.0099`, *R*<sup>2</sup> = 0.9498, AST complexity 11.1), outperforming full-feature MLR (`0.0336`), Ridge (`0.0334`), and tuned XGBoost (`0.0435`).

---

## Repository Contents

- `llm_sr/` — Core Python package: dataset loaders, literature-grounded soft priors (`evidence.py`), structured prompting (`prompting.py`), stabilized OLS fitting (`fitting.py`), executable training-domain monotonicity & domain-safety verifiers (`diagnostics.py`, `sr_baselines.py`), and iterative search pipeline (`pipeline.py`, `generator.py`, `provider.py`).
- `resource/datasets/` — Processed datasets and canonical five-fold splits:
  - `srsd/` — Polybutadiene (PB) thermo-oxidative aging dataset (*N* = 37) and canonical five-fold splits (originally from Li et al., *J. Mater. Inform.* 2025).
  - `srsd_xld_inv/`, `srsd_v3_ln/` — Derived feature-ablation tables (`1/XLD`, `ln(v3)`).
  - `external_silicone_aging/` — Curated multi-field silicone-rubber aging dataset (PhyAge-EMR cohort B0, *N* = 240, 48 specimens across 70–130 °C).
- `scripts/` — End-to-end experiment, ablation, statistical testing, LOTO/LOSO, external validation, figure generation, and repository audit scripts.
- `paper_artifacts/` — Complete machine-readable reproducibility archive:
  - `data/` — Dataset dictionary, descriptive statistics, zero-value audit, and split manifest.
  - `revision/baselines/` — Phase-1 strictly leak-free ML baselines and evolutionary SR (`G1`, `G2`).
  - `revision/llm_ablation/` — All 20 raw fold-level JSON search traces (`G3`, `G4`) with prompts, candidates, diagnostics, and selections.
  - `revision/stats_and_logo/` — Paired statistical tests (95% *t*-CI, 10,000-resample bootstrap CI, paired *t*-test, Wilcoxon), PB LOTO/LOSO runs (including `pb_logo_g4/`), and 0%/+20%/+35% extrapolation stress audits.
  - `revision/external_validation/` — All 8 silicone-rubber 4-fold LOTO JSON traces and summary CSVs.
  - `revision/figures/` — High-resolution publication figures (`Fig. 3`–`Fig. 8`).
  - `final_formulas.csv` & `reported_metrics.csv` — Machine-readable consensus equations (`Eq. (3)` and `Eq. (4)`) and Table 4 summary.
- `tests/` — Unit tests verifying strict leakage isolation, monotonicity/domain verification, candidate parsing, and offline pipeline execution.
- `external/dso_aging/` — Wrapper scripts and configs for DSO/uDSR reference baselines.

See [`PROJECT_STRUCTURE.md`](./PROJECT_STRUCTURE.md) and [`REPRODUCE_PAPER.md`](./REPRODUCE_PAPER.md) for detailed documentation.

---

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Or via Conda:

```bash
conda env create -f environment.yml
conda activate sr4aging
```

### 2. Offline Verification & Unit Tests (No API Key Required)

```bash
bash scripts/run_tests.sh
python scripts/verify_repository.py
python scripts/audit_dataset.py
```

### 3. Reproduce Leak-Free Benchmarks, Ablations, Statistics & Figures

All offline baselines (`MLR`, `Ridge`, `XGBoost`, evolutionary `G1`/`G2`), paired statistics, PB LOTO/LOSO, domain-extrapolation audits, and figures run deterministically without external API calls:

```bash
python scripts/run_revision_baselines.py
python scripts/run_revision_stats_and_logo.py
python scripts/run_domain_extrapolation_audit.py
python scripts/generate_revision_figures.py
```

To re-run the API-backed LLM-SR groups (`G3`, `G4`, PB LOTO/LOSO `G4`, and external silicone LOTO `G4`), copy `.env.example` or export your OpenAI-compatible API key (never commit keys to Git):

```bash
export DEEPSEEK_API_KEY="your_api_key_here"
python scripts/run_revision_llm_ablation.py --api-base https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY --model deepseek-flash
python scripts/run_pb_logo_llm.py --api-base https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY --model deepseek-flash
python scripts/run_external_validation.py --api-base https://api.deepseek.com/v1 --api-key-env DEEPSEEK_API_KEY --model deepseek-flash
```

All raw JSON outputs from our manuscript runs (executed on `DeepSeek-V4.1-Flash` on `2026-12-04 UTC`, base seed `42`, temperature `0.4 → 0.2`) are already archived verbatim under `paper_artifacts/revision/` so every table, statistical test, and figure can be audited offline without incurring API costs.

---

## Data Sources & Acknowledgments

- **Polybutadiene (PB) Aging Dataset:** W. Li, Z. Wang, M. Zhao, J. Pei, Y. Hu, R. Yang, X. Wang, *Symbolic regression accelerates the discovery of quantitative relationships in rubber material aging*, Journal of Materials Informatics 5 (2025). DOI: `10.20517/jmi.2024.103`.
- **External Silicone-Rubber Aging Dataset:** PhyAge-EMR Open-Access Benchmark (Cohort B0, 48 specimens, 70–130 °C), [`a18907052542-lang/PhyAge-EMR`](https://github.com/a18907052542-lang/PhyAge-EMR).
- **Related Open-Source Tooling:** Built upon SR dataset conventions from [`omron-sinicx/srsd-benchmark`](https://github.com/omron-sinicx/srsd-benchmark) and optional DSO/uDSR reference wrappers for [`dso-org/deep-symbolic-optimization`](https://github.com/dso-org/deep-symbolic-optimization).

---

## Citation

If you use this repository or archived artifacts, please cite both the manuscript and this software archive (see [`CITATION.cff`](./CITATION.cff)):

```bibtex
@article{zhou2026sr4aging,
  title   = {Physics-Guided Symbolic Regression with LLM Assistance for Interpretable Modeling of Polybutadiene Rubber Aging},
  author  = {Zhou, Huajun and Jia, Guozhu},
  journal = {Journal of Rubber Research},
  year    = {2026}
}
```

## License

Released under the [MIT License](./LICENSE).
