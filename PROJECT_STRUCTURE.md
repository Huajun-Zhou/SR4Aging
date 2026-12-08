# Project Structure

```text
SR4Aging/
├── README.md                         # Repository overview, key results, and quick start
├── REPRODUCE_PAPER.md                # Step-by-step reproduction guide for all tables & figures
├── PROJECT_STRUCTURE.md              # Directory guide (this file)
├── CITATION.cff                      # Citation metadata (GitHub & Zenodo compatible)
├── .zenodo.json                      # Zenodo archive metadata (authors, ORCIDs, license)
├── LICENSE                           # MIT License
├── .env.example                      # Template for API environment variables (no secrets)
├── .gitignore                        # Excludes secrets, virtualenvs, caches, and private drafts
├── requirements.txt                  # Core Python dependencies
├── requirements-ci.txt               # Lightweight dependencies for offline GitHub Actions CI
├── environment.yml                   # Conda environment specification
├── dso.yml                           # Optional legacy TensorFlow environment for DSO/uDSR
├── .github/workflows/ci.yml          # Offline CI workflow (unit tests + integrity + smoke tests)
├── assets/
│   └── framework.jpg                 # Final revised Fig. 1 workflow schematic
├── configs/
│   └── llm_sr/aging_framework.json   # Framework configuration defaults
├── llm_sr/                           # Core Physics-Guided LLM-SR Python package
│   ├── data.py                       # Strictly leak-free split loading
│   ├── evidence.py                   # Literature-grounded monotonicity priors & domain metadata
│   ├── prompting.py                  # Structured five-dimension soft-prior prompt builder
│   ├── fitting.py                    # Stabilized OLS linear-in-parameters fitting
│   ├── diagnostics.py                # Executable 5-quantile × 25-point monotonicity & safety checks
│   ├── sr_baselines.py               # Evolutionary SR (G1/G2) & unified SymPy evaluator
│   ├── generator.py                  # Candidate proposal, JSON repair, and deduplication
│   ├── provider.py                   # OpenAI-compatible & offline template backends
│   ├── pipeline.py                   # Iterative generate-fit-diagnose-refine loop
│   └── schema.py                     # Structured candidate/diagnostic schemas
├── resource/datasets/
│   ├── srsd/                         # Canonical PB aging dataset (N = 37) & 5-fold splits
│   ├── srsd_xld_inv/                 # Derived 1/XLD feature-ablation dataset
│   ├── srsd_v3_ln/                   # Derived ln(v3) feature-ablation dataset
│   └── external_silicone_aging/      # External PhyAge-EMR silicone-rubber B0 dataset (N = 240)
├── scripts/                          # Reproducibility, ablation, OOD, external & figure scripts
├── paper_artifacts/                  # Archived tables, manifests, JSON search traces & figures
│   ├── data/                         # Dataset dictionary, stats, zero audit, split manifest
│   ├── llm/                          # Consensus Eq. (3) & Eq. (4) evaluation reports
│   ├── baselines/                    # Standardized fold-3 baseline artifacts
│   ├── revision/                     # Complete strictly leak-free revision benchmark archive
│   │   ├── baselines/                # Phase-1 ML baselines + evolutionary SR (G1/G2)
│   │   ├── llm_ablation/             # All 20 canonical G3/G4 fold-level JSON traces
│   │   ├── stats_and_logo/           # Paired stats, PB LOTO/LOSO (+ pb_logo_g4/), stress audit
│   │   ├── external_validation/      # External silicone 4-fold LOTO JSON traces & summaries
│   │   └── figures/                  # High-resolution revised manuscript figures (Fig. 3-Fig. 8)
│   ├── final_formulas.csv            # Machine-readable consensus equations Eq. (3) & Eq. (4)
│   ├── reported_metrics.csv          # Revised Manuscript Table 4 metrics
│   ├── figure_inventory.csv          # Mapping of manuscript figures to repository files
│   └── table_inventory.csv           # Mapping of manuscript & SI tables to repository files
├── external/dso_aging/               # Optional DSO/uDSR runner wrappers
├── results/                          # Retained fold-3 SVG/PNG comparison artifacts
└── tests/                            # Automated unit tests for leakage isolation & verification
```
