#!/usr/bin/env bash
# Reproduce every number and figure in the README (~1.5 h on a 4-core CPU).
set -euo pipefail
cd "$(dirname "$0")"
python src/download_data.py "$@"   # 15-30 min, 22 MB parquet (raw API pages are never stored)
python src/features.py
python src/train_models.py         # XGBoost ablation, MLP, GNN, grouped split
python src/explain.py              # SHAP
python src/rank.py                 # 5-fold OOF ranking of the whole database
python src/make_figures.py
python src/extrapolation.py       # leave-one-functional-group-out study (~5 min)
