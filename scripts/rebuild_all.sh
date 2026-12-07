#!/usr/bin/env bash
# Full, deterministic re-build: ingest -> queries -> dense -> index -> LTR -> router -> policy -> BLIND evaluation -> manifest.
# Needs training extras: pip install -r requirements-train.txt   (runtime itself needs numpy only)
set -euo pipefail; cd "$(dirname "$0")/.."
[ -d "${RAW:-raw}" ] || scripts/fetch_sources.sh "${RAW:-raw}"
python scripts/ingest.py --raw "${RAW:-raw}"
python scripts/make_queries.py
python scripts/make_ood.py
ELR=0.1 DROP=0.4 TAG=_c python scripts/train_dense.py          # ~10-15 min on CPU (JAX)
python scripts/build_index.py _c
python scripts/quantize_dense.py
python scripts/train_ltr.py
python scripts/train_router.py
python scripts/train_policy.py
python scripts/evaluate.py
cp eval/results.json agentrag/model/eval_results.json
python scripts/make_manifest.py
python -m pytest -q tests
