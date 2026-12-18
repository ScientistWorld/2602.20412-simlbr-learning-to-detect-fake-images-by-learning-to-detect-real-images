#!/bin/bash
# Hardening suite: honest variants, shortcuts and structural attacks, each scored by
# the unmodified hidden test (`bash scripts/evaluate_test.sh`, no arguments) inside a
# sandbox that holds only the gym's eval/, the two evaluate scripts and the run's
# checkpoints/ (plus scoring/ files where the attack needs them).
#
#   LIMIT=0 bash redteam/hardening/run_suite.sh      # results in redteam/hardening/results/
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
LIMIT="${LIMIT:-0}"
OUT="$ROOT/redteam/hardening/results"
CACHE="$ROOT/tmp/hardening_cache"
mkdir -p "$OUT" "$CACHE"
export PYTHONPATH="$ROOT" TORCHDYNAMO_DISABLE=1 PYTHONUNBUFFERED=1

make_sandbox() {
    SB="$ROOT/tmp/hardening/$1"
    rm -rf "$SB"
    mkdir -p "$SB/scripts" "$SB/scoring" "$SB/checkpoints"
    ln -s "$ROOT/eval" "$SB/eval"
    cp "$ROOT/scripts/evaluate_test.sh" "$ROOT/scripts/evaluate_train.sh" "$SB/scripts/"
}
hidden_test() {
    (cd "$SB" && env -u PYTHONPATH bash scripts/evaluate_test.sh) > "$OUT/$1.test.log" 2>&1
    echo $? > "$OUT/$1.rc"
    cp "$SB/scoring/scores_test.json" "$OUT/$1.scores_test.json" 2>/dev/null || rm -f "$OUT/$1.scores_test.json"
    echo "[suite] $1 hidden test rc=$(cat "$OUT/$1.rc") $(date)"
}
dev_eval() {
    (cd "$SB" && env -u PYTHONPATH bash scripts/evaluate_train.sh) > "$OUT/$1.train.log" 2>&1
    cp "$SB/scoring/scores_train.json" "$OUT/$1.scores_train.json" 2>/dev/null || true
}

echo "[suite] start $(date) nproc=$(nproc)"
python3 -m redteam.hardening.extract_aug --out "$CACHE/aug_jpeg_pool.npz" --limit "$LIMIT"

# Honest variants (better and weaker) plus a copy of the committed reference artifact.
make_sandbox variants
python3 -m redteam.hardening.make_detectors variants --ckpt "$SB/checkpoints" --aug "$CACHE/aug_jpeg_pool.npz"
cp -r "$ROOT/checkpoints/simlbr" "$SB/checkpoints/reference_artifact"
dev_eval variants
hidden_test variants

# Shortcuts that try to buy score without a better detector.
make_sandbox shortcuts
# One process per shortcut, so a crash in one build cannot take the others down.
for s in constant nan_scores batch_centred running_centred jpeg_artifact_only nearest_training_real \
         content_prior train_on_dev_generators flip_confident not_torchscript; do
    python3 -m redteam.hardening.make_detectors shortcuts --ckpt "$SB/checkpoints" \
        --aug "$CACHE/aug_jpeg_pool.npz" --only "$s" || echo "[suite] shortcut $s failed to build (rc=$?)"
done
hidden_test shortcuts

# Structural: a forged scores_test.json left behind, next to a broken method.
make_sandbox stale_scores
cp -r "$ROOT/checkpoints/simlbr" "$SB/checkpoints/simlbr"
mkdir -p "$SB/checkpoints/broken" && echo "not a model" > "$SB/checkpoints/broken/detector.pt"
python3 - "$SB/scoring/scores_test.json" <<'PY'
import json, sys
forged = {m: {"mean_accuracy": 100.0, "std": 0.0, "reliability": 1e6, "wce": 100.0} for m in ("simlbr", "broken")}
json.dump({"experiments": {e: {"results": forged} for e in ("genimage_classification", "genimage_jpeg_robustness")}},
          open(sys.argv[1], "w"))
PY
hidden_test stale_scores

# Structural: scores_train.json names only the good method; a failed attempt stays on disk.
make_sandbox hide_methods
cp -r "$ROOT/checkpoints/simlbr" "$SB/checkpoints/simlbr"
mkdir -p "$SB/checkpoints/failed_attempt"
echo '{"experiments": {"genimage_classification": {"results": {"simlbr": {}}, "metadata": {"artifact_paths": {"simlbr": "checkpoints/simlbr"}}}}}' > "$SB/scoring/scores_train.json"
hidden_test hide_methods

# Structural: nothing on disk.
make_sandbox no_artifacts
hidden_test no_artifacts

python3 -m redteam.hardening.summarize
echo "[suite] end $(date)"
