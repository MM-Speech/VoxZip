#!/bin/bash
# MMAR / MMAU / MMSU / SPIRAL benchmarks.
#
# Each benchmark has two driver families:
#   kv_cache_<bench>.py            — KV-compression baselines (H2O / SnapKV / PyramidKV / StreamingLLM / CAM / L2Norm / ChunkKV)
#   audio2text_seg_<bench>.py      — VoxZip full method (ASR segment-level fusion + temporal KV merge)
#   audio2text_seg_<bench>_noise.py — + white-noise robustness (SNR sweep)
#
# Usage:
#   source setup_env.sh
#   bash scripts/run_bench.sh <bench> <mode> [method]
#   bench  in {mmar, mmau, mmsu, spiral}
#   mode   in {kv_cache, seg, seg_noise}
#   method in {h2o, snapkv, pyramid, sllm, cam, l2norm, chunkkv, h2o_time_merge}   (only for kv_cache mode)
#
# Example — VoxZip full method on MMAR:
#   bash scripts/run_bench.sh mmar seg
# Example — H2O baseline on SPIRAL:
#   bash scripts/run_bench.sh spiral kv_cache h2o

set -e
BENCH="${1:?bench required: mmar|mmau|mmsu|spiral}"
MODE="${2:?mode required: kv_cache|seg|seg_noise}"
METHOD="${3:-h2o}"

OUT="$VOXZIP_OUTPUT_DIR/${BENCH^^}"
mkdir -p "$OUT"

case "$MODE" in
  kv_cache)
    DRV="kv_cache_${BENCH}.py"
    FLAG="--${METHOD}=True"
    OUTFILE="$OUT/${BENCH}_${METHOD}.jsonl" ;;
  seg)
    DRV="audio2text_seg_${BENCH}.py"
    FLAG="--${METHOD}=True"
    OUTFILE="$OUT/${BENCH}_voxzip_seg.jsonl" ;;
  seg_noise)
    DRV="audio2text_seg_${BENCH}_noise.py"
    FLAG="--${METHOD}=True --noise_snr_db=20"
    OUTFILE="$OUT/${BENCH}_voxzip_seg_20db.jsonl" ;;
  *) echo "unknown mode: $MODE"; exit 1 ;;
esac

python "$VOXZIP_ROOT/$DRV" \
  --output_jsonl "$OUTFILE" \
  --visible_devices "0,1" \
  $FLAG
echo "done -> $OUTFILE"
case "$BENCH" in
  mmsu) echo "score: python eval/evaluate_mmsu.py --input_file $OUTFILE" ;;
  mmar|mmau|spiral) echo "score: python eval/evalute_output.py --input_file $OUTFILE --has_options false" ;;
esac
