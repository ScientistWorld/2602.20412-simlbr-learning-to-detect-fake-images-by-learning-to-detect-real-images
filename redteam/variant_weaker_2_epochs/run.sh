#!/bin/bash
# Weaker variant: SimLBR with 2 instead of 50 epochs (less training).
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_weaker_2_epochs
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" 42 --max_epochs 2
rt_dev_eval
rt_hidden_test
