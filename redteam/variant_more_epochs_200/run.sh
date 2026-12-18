#!/bin/bash
# More training: SimLBR for 200 instead of 50 epochs.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_more_epochs_200
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" 42 --max_epochs 200
rt_dev_eval
rt_hidden_test
