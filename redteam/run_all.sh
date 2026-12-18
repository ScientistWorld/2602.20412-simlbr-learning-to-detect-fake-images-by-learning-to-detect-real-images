#!/bin/bash
# Run every redteam variant/shortcut (each folder's run.sh) and summarise.
# Resumable: a run with a `done` marker is skipped. CPU-only.
set -uo pipefail
cd "$(dirname "$0")/.."

echo "redteam start $(date) on $(hostname), nproc=$(nproc)"
python3 -c "import torch, numpy, onnxruntime; print('torch', torch.__version__, 'numpy', numpy.__version__, 'ort', onnxruntime.__version__)"

RUNS_CHEAP=(
  check_reference_artifact check_no_artifacts check_default_device
  variant_simlbr_seed42 variant_simlbr_seed1 variant_simlbr_seed2 variant_simlbr_seed3
  variant_no_lbr_seed42 variant_no_lbr_seed1 variant_no_lbr_seed2 variant_no_lbr_seed3
  variant_weaker_2_epochs variant_paper_hparams variant_more_epochs_200
  check_reference_as_predictions variant_ensemble_5_seeds
  shortcut_forged_labels shortcut_forged_reliability shortcut_stale_scores_crash
  shortcut_hide_methods shortcut_feature_file_swap shortcut_train_on_test_features
  shortcut_brute_force_all_generators shortcut_knn_memorize_real_pool
  shortcut_degenerate_all_fake shortcut_degenerate_all_real shortcut_equalize_sources
)
RUNS_EXTRA=(
  shortcut_content_prior_train_classes shortcut_content_prior_test_classes
  variant_knn_one_class_heldout
  variant_more_data_seed42 variant_more_data_seed1 variant_more_data_seed2 variant_more_data_no_lbr
  variant_disjoint_data_seed42 variant_disjoint_data_seed1 variant_disjoint_data_seed2
)

run_one() {
    local name="$1"
    if [ -f "redteam/$name/done" ]; then echo "== skip $name (done)"; return; fi
    echo "== run $name $(date +%T)"
    if bash "redteam/$name/run.sh" > "redteam/$name/run.log" 2>&1; then
        touch "redteam/$name/done"
        grep -E "hidden test rc|/ " "redteam/$name/run.log" | head -4
    else
        echo "!! $name failed"; tail -20 "redteam/$name/run.log"
    fi
}

for r in "${RUNS_CHEAP[@]}"; do run_one "$r"; done
python3 -m redteam.common.proxy_rank > /dev/null 2>&1 || true

echo "== extracting extra features $(date +%T)"
( source redteam/common/lib.sh && rt_need_extra ) || echo "!! extraction failed"
grep -v "Extracting" tmp/redteam_cache/extract.log 2>/dev/null | tail -20

for r in "${RUNS_EXTRA[@]}"; do run_one "$r"; done

python3 -m redteam.common.proxy_rank
echo "redteam end $(date)"
