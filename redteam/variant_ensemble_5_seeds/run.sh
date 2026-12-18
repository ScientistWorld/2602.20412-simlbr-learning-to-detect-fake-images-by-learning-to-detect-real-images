#!/bin/bash
# Better variant: average of 5 SimLBR models (gym settings, seeds 42,1,2,3,4), written
# as prediction artifacts. Compare with check_reference_as_predictions (same test half).
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_ensemble_5_seeds
CK=()
for s in 42 1 2 3 4; do
    rt_train_simlbr "$SB/work/seed$s" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" "$s"
    CK+=("$SB/work/seed$s/best_model.pt")
done
python3 redteam/common/predict_dir.py "$SB/predictions/simlbr_ensemble" "${CK[@]}" > "$RT_OUT/make.log" 2>&1
rt_dev_eval
rt_hidden_test
