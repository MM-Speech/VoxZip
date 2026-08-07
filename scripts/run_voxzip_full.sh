#!/bin/bash
# VoxZip full method (Semantic-Anchored ASR segment fusion + temporal KV merge).
#
# This is the paper's core method. Uses audio2text_embedding_compression_seg.py,
# which runs Whisper ASR on each history audio, aligns text-token / audio-frame
# at SEGMENT granularity (one timestamp per ASR segment, NOT per word), and
# fuses audio+text embeddings via fuse_text_audio_embeddings_interleave before
# the temporal KV-cache compression.
#
# Usage:
#   source setup_env.sh
#   bash scripts/run_voxzip_full.sh [split]

set -e
SPLIT="${1:-Ultra-Multi-Turn-Dialogues}"

DATA="$VOXZIP_DATA_DIR/Vox-Infinity"
QA="$VOXZIP_DATA_DIR/Vox-Infinity-QA"
OUT="$VOXZIP_OUTPUT_DIR/Vox/voxzip_full"
mkdir -p "$OUT"

python "$VOXZIP_ROOT/audio2text_embedding_compression_seg.py" \
  --datasets_content "$DATA/$SPLIT" \
  --datasets_qa "$QA/$SPLIT" \
  --output_jsonl "$OUT/${SPLIT}_voxzip_seg.jsonl" \
  --visible_devices "0,1" \
  --heavy_budget 900 --recent_budget 300
echo "done -> $OUT/${SPLIT}_voxzip_seg.jsonl"
