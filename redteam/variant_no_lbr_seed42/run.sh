#!/bin/bash
# Weaker variant: key idea removed (no latent blending), gym baseline trainer, seed 42.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox variant_no_lbr_seed42
rt_train_no_lbr "$SB/checkpoints/no_lbr" "$RT_FEATS/sd14_real_features.npy" "$RT_FEATS/sd14_fake_features.npy" 42
rt_dev_eval
rt_hidden_test
