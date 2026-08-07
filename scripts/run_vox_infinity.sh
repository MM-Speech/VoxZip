#!/bin/bash
# Vox-Infinity benchmark: VoxZip (ours) vs. KV-compression baselines.
#
# Runs Ablation_test_multi.py over the four Vox-Infinity splits
# (Ultra-Multi-Turn / Beyond-Semantic / Conversational / Personal-MonoLogues).
# Each run produces a JSONL under $VOXZIP_OUTPUT_DIR/Vox/.
#
# Usage:
#   source setup_env.sh
#   bash scripts/run_vox_infinity.sh [split] [method]
#   bash scripts/run_vox_infinity.sh Conversational h2o_time_merge   # single split + method
#
# If no args, runs all four splits with the VoxZip method (h2o_time_merge).

set -e
SPLIT="${1:-all}"
METHOD="${2:-h2o_time_merge}"

DATA="$VOXZIP_DATA_DIR/Vox-Infinity"
QA="$VOXZIP_DATA_DIR/Vox-Infinity-QA"
OUT="$VOXZIP_OUTPUT_DIR/Vox"
mkdir -p "$OUT"

SPLITS="Ultra-Multi-Turn-Dialogues Beyond-Semantic-Dialogues Conversational Personal-MonoLogues"

run() {
  local split="$1"; local method="$2"; local gpus="$3"
  python "$VOXZIP_ROOT/Ablation_test_multi.py" \
    --datasets_content "$DATA/$split" \
    --datasets_qa "$QA/$split" \
    --output_jsonl "$OUT/${split}_${method}.jsonl" \
    --visible_devices "$gpus" \
    --"$method"=True \
    --heavy_budget 900 --recent_budget 300
}

for s in $SPLITS; do
  [ "$SPLIT" != "all" ] && [ "$SPLIT" != "$s" ] && continue
  echo "[$(date +%T)] split=$s method=$METHOD"
  run "$s" "$METHOD" "0,1"
done
echo "done. evaluate with: bash scripts/run_eval.sh $OUT/*_${METHOD}.jsonl"
