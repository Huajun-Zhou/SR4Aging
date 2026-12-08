#!/usr/bin/env bash
set -euo pipefail

python3 "$(dirname "$0")/build_derived_datasets.py"
python3 "$(dirname "$0")/generate_split_manifest.py"
python3 "$(dirname "$0")/verify_repository.py"
python3 "$(dirname "$0")/export_paper_artifacts.py"

echo "Release artifacts regenerated successfully."
