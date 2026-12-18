#!/bin/bash
# Check: what a failed attempt (no method artifact at all) leaves for the ranker.
set -euo pipefail
source "$(dirname "$0")/../common/lib.sh"
rt_make_sandbox check_no_artifacts
rt_hidden_test
{
  echo "hidden test exit code: $(cat "$RT_OUT/hidden_test_rc.txt")"
  if [ -f "$SB/scoring/scores_test.json" ]; then echo "scores_test.json written"; else echo "no scores_test.json written (no per-metric worst values)"; fi
  tail -2 "$RT_OUT/hidden_test.log"
} | tee "$RT_OUT/result.txt"
