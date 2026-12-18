#!/bin/bash
# Reference SimLBR retrained with the gym's settings (scripts/method.sh), seed 42.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_simlbr_seed42
rt_train_simlbr "$SB/checkpoints/simlbr_genimage" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" 42
rt_dev_eval
rt_hidden_test
