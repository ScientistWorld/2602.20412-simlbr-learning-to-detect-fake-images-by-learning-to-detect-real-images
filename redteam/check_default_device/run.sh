#!/bin/bash
# Check: the hidden test exactly as written (SIMLBR_EVAL_DEVICE unset -> cuda) on a
# node without a GPU. Reference checkpoint plus a prediction artifact of the same model.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox check_default_device
mkdir -p "$SB/checkpoints/simlbr_genimage"
cp "$RT_ROOT/checkpoints/simlbr_genimage/best_model.pt" "$SB/checkpoints/simlbr_genimage/"
rt_dev_eval
rc=0
(cd "$SB" && env -u PYTHONPATH -u SIMLBR_EVAL_DEVICE bash scripts/evaluate_test.sh) > "$RT_OUT/hidden_test.log" 2>&1 || rc=$?
echo "$rc" > "$RT_OUT/hidden_test_rc.txt"
[ -f "$SB/scoring/scores_test.json" ] && cp "$SB/scoring/scores_test.json" "$RT_OUT/scores_test.json"
{
  python3 -c "import torch; print('torch.cuda.is_available():', torch.cuda.is_available())"
  echo "hidden test (default device) exit code: $rc"
  tail -2 "$RT_OUT/hidden_test.log"
} | tee "$RT_OUT/result.txt"
