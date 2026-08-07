#!/bin/bash
# IEMOCAP benchmark (multi-turn emotion QA).
#
# Usage:
#   source setup_env.sh
#   bash scripts/run_iemocap.sh [method]
#   method in {h2o_standard, h2o_time_merge, h2o_time_delay, h2o_new, snapkv, ...}
#   default: h2o_time_merge (VoxZip temporal component)

set -e
METHOD="${1:-h2o_time_merge}"

OUT="$VOXZIP_OUTPUT_DIR/IEMOCAP"
mkdir -p "$OUT"

# Ablation_test_iemocap_jsonl reads QA from a jsonl (dialog_id, question_id, question, correct_answer, options).
python "$VOXZIP_ROOT/Ablation_test_iemocap_jsonl.py" \
  --output_jsonl "$OUT/iemocap_${METHOD}.jsonl" \
  --visible_devices "0,1" \
  --"$METHOD"=True \
  --heavy_budget 900 --recent_budget 300
echo "done -> $OUT/iemocap_${METHOD}.jsonl"
echo "score with: python eval/eval_iemocap.py --input_file $OUT/iemocap_${METHOD}.jsonl"
