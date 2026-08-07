#!/bin/bash
# AudioMarathon benchmark (long-form audio understanding; emotion/scene/genre tasks).
#
# Drivers:
#   Test_on_AudioMarathon0104.py    — full-KV + KV-compression baselines
#   AudioMarathon_em_debug.py       — segment-fusion (VoxZip full method) variant
#   AudioMarathon_em_debug_noseg.py — no-segment baseline (ablation: no ASR alignment)
#   snapkv_test_AudioMarathon.py    — SnapKV / PyramidKV / StreamingLLM / CAM / L2Norm / ChunkKV baselines
#
# Usage:
#   source setup_env.sh
#   bash scripts/run_audiomarathon.sh [driver] [task]
#   driver in {fullkv, seg, noseg, baselines}; task in {RACE, GTZAN, ...} per AudioMarathon split.

set -e
DRIVER="${1:-seg}"
TASK="${2:-RACE}"

DATA="$VOXZIP_AUDIOMARATHON_DATA"
OUT="$VOXZIP_OUTPUT_DIR/AudioMarathon"
mkdir -p "$OUT"

case "$DRIVER" in
  fullkv)
    python "$VOXZIP_ROOT/Test_on_AudioMarathon0104.py" \
      --output_jsonl "$OUT/${TASK}_fullkv.jsonl" --task_name "$TASK" \
      --visible_devices "0,1" ;;
  seg)
    python "$VOXZIP_ROOT/AudioMarathon_em_debug.py" \
      --output_jsonl "$OUT/${TASK}_voxzip_seg.jsonl" --task_name "$TASK" \
      --visible_devices "0,1" ;;
  noseg)
    python "$VOXZIP_ROOT/AudioMarathon_em_debug_noseg.py" \
      --output_jsonl "$OUT/${TASK}_noseg.jsonl" --task_name "$TASK" \
      --visible_devices "0,1" ;;
  baselines)
    python "$VOXZIP_ROOT/snapkv_test_AudioMarathon.py" \
      --output_jsonl "$OUT/${TASK}_snapkv.jsonl" --task_name "$TASK" \
      --visible_devices "0,1" --snapkv=True ;;
  *) echo "unknown driver: $DRIVER"; exit 1 ;;
esac
echo "done -> $OUT"
echo "score with: python eval/evaluate_Audio_Marathon.py --input_file <jsonl>"
