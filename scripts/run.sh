#!/bin/bash
# Job entrypoint: reproduce the reference end to end and run the hardening suite.
#
#   1. DINOv3 features for the training pool, the dev set and the hidden test set
#      (skipped when the committed .npz files are present; resumable otherwise);
#   2. reference SimLBR + no-LBR baseline -> checkpoints/, scored on dev and test;
#   3. hardening suite (variants, shortcuts, structural attacks) through the
#      unmodified hidden test -> redteam/hardening/results/;
#   4. validate.py.
#
# SMOKE=1 runs the same pipeline on a tiny copy of the workspace (tmp/smoke_ws).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONUNBUFFERED=1 TORCHDYNAMO_DISABLE=1
SMOKE="${SMOKE:-0}"
LIMIT="${LIMIT:-0}"
echo "start $(date) host=$(hostname) nproc=$(nproc) smoke=$SMOKE limit=$LIMIT"
python3 -c "import torch, numpy, onnxruntime, PIL; print('torch', torch.__version__, 'numpy', numpy.__version__, 'ort', onnxruntime.__version__, 'PIL', PIL.__version__)"

if [ "$SMOKE" = "1" ]; then
    ROOT="$PWD"; WS="$ROOT/tmp/smoke_ws"
    rm -rf "$WS"
    mkdir -p "$WS/data/train_pool" "$WS/eval/train/data" "$WS/eval/test/data" "$WS/scoring" "$WS/redteam"
    cp -r method baseline scripts validate.py "$WS/"
    cp data/*.py "$WS/data/"
    cp data/train_pool/manifest.json "$WS/data/train_pool/"
    ln -s "$ROOT/data/downloads" "$WS/data/downloads"
    cp eval/__init__.py "$WS/eval/"
    for s in train test; do
        cp eval/$s/*.py "$WS/eval/$s/"
        cp eval/$s/data/manifest.json "$WS/eval/$s/data/"
        ln -s "$ROOT/eval/$s/_raw" "$WS/eval/$s/_raw"
    done
    cp redteam/__init__.py "$WS/redteam/"
    cp -r redteam/hardening "$WS/redteam/"
    rm -rf "$WS/redteam/hardening/results"
    cp scoring/reference.json "$WS/scoring/"
    cd "$WS"
    [ "$LIMIT" = "0" ] && LIMIT=12
    SMOKE=0 LIMIT="$LIMIT" bash scripts/run.sh
    exit $?
fi

step() { echo; echo "=== $* ($(date))"; }
step "training-pool features"
[ -f data/train_pool/features.npz ] || python3 -m data.build_train_pool extract --limit "$LIMIT"
step "hidden-test features"
[ -f eval/test/data/features_jpeg75.npz ] || python3 eval/test/build_test_set.py extract --limit "$LIMIT"
step "dev features"
[ -f eval/train/data/features_jpeg75.npz ] || python3 eval/train/build_dev_set.py extract --limit "$LIMIT"
if [ "${DIAGNOSE:-1}" = "1" ]; then
    step "diagnostic grid (features x LBR x epochs x pool size)"
    python3 -m redteam.hardening.diagnose --out redteam/hardening/results/diagnose
fi
step "reference (SimLBR) + no-LBR baseline"
bash scripts/method.sh
step "hardening suite"
LIMIT="$LIMIT" bash redteam/hardening/run_suite.sh
step "validate"
python3 validate.py --compare || echo "validate.py reported problems (see above)"
echo "end $(date)"
