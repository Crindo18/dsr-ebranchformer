#!/usr/bin/env bash
# Full pipeline: data -> baseline/fine-tune/adapter -> evaluation -> report.
# Usage: bash scripts/run_all.sh /path/to/TORGO
set -euo pipefail
TORGO_ROOT=${1:?"usage: bash scripts/run_all.sh /path/to/TORGO"}
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"

[ -f configs/model.yaml ] && grep -q "^base_model: /" configs/model.yaml || python scripts/download_model.py
python scripts/prepare_data.py --dataset torgo --root "$TORGO_ROOT" --out data/torgo/manifest.csv
python -m dsr.train --config configs/finetune.yaml
python -m dsr.train --config configs/adapter.yaml
python -m dsr.evaluate --config configs/eval.yaml
python scripts/make_report.py --results results
echo "Done. See results/report.md. Demo: python demo/app.py --config configs/eval.yaml"
