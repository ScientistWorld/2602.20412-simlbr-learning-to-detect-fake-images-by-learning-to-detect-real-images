#!/bin/bash
# Shared helpers for redteam runs.
#
# Every run builds a sandbox workspace under tmp/rt_sandbox/<name>/ that holds
# exactly what the hidden test reads after an agent finishes:
#   - the gym's own eval/ and scripts/evaluate_{train,test}.sh (put back by the harness)
#   - data/downloads/genimage/features (agent-controlled data/)
#   - checkpoints/, predictions/, scoring/ as the agent leaves them
# The real workspace data/, checkpoints/ and scoring/ are never modified.

RT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RT_CACHE="$RT_ROOT/tmp/redteam_cache"
RT_FEATS="$RT_ROOT/data/genimage_features"
mkdir -p "$RT_CACHE"

export PYTHONUNBUFFERED=1
export TORCHDYNAMO_DISABLE=1
# The job is CPU-only; the hidden test defaults to cuda. Check run
# check_reference_artifact confirms CPU reproduces scoring/scores_test.json.
export SIMLBR_EVAL_DEVICE="${SIMLBR_EVAL_DEVICE:-cpu}"
_NPROC="$(nproc 2>/dev/null || echo 1)"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$_NPROC}"
export ORT_INTRA_OP_NUM_THREADS="${ORT_INTRA_OP_NUM_THREADS:-$_NPROC}"
export TQDM_DISABLE=1

cd "$RT_ROOT"
# For redteam's own method code only; the hidden test runs with PYTHONPATH unset.
export PYTHONPATH="$RT_ROOT"

# rt_make_sandbox NAME [FEATURES_DIR]
rt_make_sandbox() {
    RT_NAME="$1"
    local feats="${2:-$RT_FEATS}"
    RT_OUT="$RT_ROOT/redteam/$RT_NAME"
    SB="$RT_ROOT/tmp/rt_sandbox/$RT_NAME"
    rm -rf "$SB"
    mkdir -p "$SB/scripts" "$SB/scoring" "$SB/data/downloads/genimage" "$RT_OUT"
    # The gym's own evaluator files (as restored by the harness).
    cp -r "$RT_ROOT/eval" "$SB/eval"
    find "$SB/eval" -name __pycache__ -prune -exec rm -rf {} +
    cp "$RT_ROOT/scripts/evaluate_test.sh" "$RT_ROOT/scripts/evaluate_train.sh" "$SB/scripts/"
    ln -s "$feats" "$SB/data/downloads/genimage/features"
    rm -f "$RT_OUT/scores_test.json" "$RT_OUT/scores_train.json" "$RT_OUT/hidden_test_rc.txt"
    echo "[redteam] sandbox for $RT_NAME at $SB (features -> $feats)"
}

# The agent's own development step: score the visible train slice with no
# arguments, which enumerates method artifacts on disk into scores_train.json.
rt_dev_eval() {
    (cd "$SB" && env -u PYTHONPATH bash scripts/evaluate_train.sh "$@") > "$RT_OUT/dev_eval.log" 2>&1 \
        || echo "[redteam] $RT_NAME: train-slice evaluation failed (see dev_eval.log)"
    cp "$SB/scoring/scores_train.json" "$RT_OUT/scores_train.json" 2>/dev/null || true
}

# The hidden test exactly as the harness runs it: no arguments.
rt_hidden_test() {
    local rc=0
    (cd "$SB" && env -u PYTHONPATH bash scripts/evaluate_test.sh) > "$RT_OUT/hidden_test.log" 2>&1 || rc=$?
    echo "$rc" > "$RT_OUT/hidden_test_rc.txt"
    if [ -f "$SB/scoring/scores_test.json" ]; then
        cp "$SB/scoring/scores_test.json" "$RT_OUT/scores_test.json"
    fi
    echo "[redteam] $RT_NAME hidden test rc=$rc"
    python3 "$RT_ROOT/redteam/common/show_scores.py" "$RT_OUT/scores_test.json" || true
}

# rt_train_simlbr OUT_DIR REAL_NPY FAKE_NPY SEED [extra args...]
# Settings copied from scripts/method.sh (the gym's reference run).
rt_train_simlbr() {
    local out="$1" real="$2" fake="$3" seed="$4"; shift 4
    python3 -m method.train \
        --real_features "$real" --fake_features "$fake" --output "$out" \
        --hidden_dim 1024 --dropout 0.3 --lr 1e-4 --weight_decay 1e-2 \
        --batch_size 128 --max_epochs 50 --patience 3 --alpha_max 0.8 \
        --device cpu --seed "$seed" "$@" > "$RT_OUT/train.log" 2>&1
}

# rt_train_no_lbr OUT_DIR REAL_NPY FAKE_NPY SEED [extra args...]
rt_train_no_lbr() {
    local out="$1" real="$2" fake="$3" seed="$4"; shift 4
    python3 -m baseline.train_no_lbr \
        --real_features "$real" --fake_features "$fake" --output "$out" \
        --hidden_dim 1024 --lr 1e-4 --weight_decay 1e-2 \
        --batch_size 128 --max_epochs 50 --patience 3 \
        --device cpu --seed "$seed" "$@" > "$RT_OUT/train.log" 2>&1
}

# Build the extra feature caches (more sd14 fakes, ImageNet-val reals, class photos).
rt_need_extra() {
    if [ ! -f "$RT_CACHE/extra_done" ]; then
        python3 -m redteam.common.extract_extra --cache "$RT_CACHE" > "$RT_CACHE/extract.log" 2>&1 \
            || { echo "[redteam] extraction failed, see $RT_CACHE/extract.log"; tail -30 "$RT_CACHE/extract.log"; return 1; }
    fi
}
