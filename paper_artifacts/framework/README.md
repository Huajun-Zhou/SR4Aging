# LLM-SR Framework Outputs

Run `python scripts/run_llm_sr_framework.py --target <Fe|Hardness> --fold <k>` to populate this directory.

Each run creates a subdirectory such as `fe_fold_3/` or `hardness_fold_3/` containing:

- `run_config.json`
- `evidence_package.json`
- `system_prompt.txt`
- `candidate_pool.json`
- `diagnostic_report.json`
- `selection_report.json`

The framework is intentionally scaffold-first: it preserves the evidence, prompting, diagnostics, and transform-based coefficient fitting structure described in the paper without freezing one final candidate formula in the repository.

The diagnostic layer now combines validation-set predictive adequacy, motif alignment, domain safety, monotonicity sampling against paper priors, and complexity-aware ranking.

Exact symbolic outputs are allowed to vary across runs. A successful run is defined by completion of the generate, instantiate, diagnose, and rank loop with machine-readable outputs, not by reproduction of one fixed formula string.

For Qwen-backed runs, the closed loop also includes retry on malformed responses, schema normalization, candidate deduplication, and refinement rounds that target weaknesses exposed by the first diagnostic pass.

## Optional Qwen backend

The scaffold can call the DashScope OpenAI-compatible endpoint:

```bash
export DASHSCOPE_API_KEY=your_dashscope_api_key_here
python scripts/run_llm_sr_framework.py --provider qwen --target Fe --fold 3
```

The API key is read from an environment variable and should never be committed to the repository.
