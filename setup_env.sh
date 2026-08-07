#!/bin/bash
# VoxZip-ACMMM2026 environment setup.
# Source this file before running any driver:  source setup_env.sh
#
# It exports path variables consumed by every driver's argparse defaults
# (each default is os.environ.get("VOXZIP_...", "<absolute fallback>")).
# On the original development host the fallbacks already point to the right
# places, so sourcing this file is only required when you move data/weights
# to a different location.

# --- Repository root (this file's directory) ---
export VOXZIP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- Qwen3-Omni model weights (NOT bundled; download from Qwen3-Omni-30B-A3B-Instruct) ---
# Absolute path to the HF model directory containing config.json + safetensors.
export VOXZIP_MODEL_PATH="${VOXZIP_MODEL_PATH:-$VOXZIP_ROOT/Qwen3-Omni-30B-A3B-Instruct}"

# --- Whisper ASR weights used by the segment-level fusion drivers ---
# Either a whisper model dir or a .pt checkpoint (large-v3-turbo.pt).
export VOXZIP_WHISPER_WEIGHT="${VOXZIP_WHISPER_WEIGHT:-$VOXZIP_ROOT/weights/large-v3-turbo.pt}"

# --- Datasets root (Vox-Infinity, Vox-Infinity-QA, MMSU, SPIRAL, ...) ---
export VOXZIP_DATA_DIR="${VOXZIP_DATA_DIR:-$VOXZIP_ROOT/../data}"

# --- Per-benchmark data locations (override if you store them elsewhere) ---
export VOXZIP_MMAR_DATA="${VOXZIP_MMAR_DATA:-$VOXZIP_ROOT/../Qwen3omni/huggingface.co/datasets/BoJack/MMAR}"
export VOXZIP_MMAU_DATA="${VOXZIP_MMAU_DATA:-$VOXZIP_ROOT/../Qwen3omni/huggingface.co/datasets/gamma-lab-umd/MMAU-test-mini}"
export VOXZIP_SPIRAL_DATA="${VOXZIP_SPIRAL_DATA:-$VOXZIP_ROOT/../Qwen3omni/spiral_datasets}"
export VOXZIP_AUDIOMARATHON_DATA="${VOXZIP_AUDIOMARATHON_DATA:-$VOXZIP_ROOT/../Qwen3omni/AudioMarathon}"

# --- Output directory for result JSONL files ---
export VOXZIP_OUTPUT_DIR="${VOXZIP_OUTPUT_DIR:-$VOXZIP_ROOT/results}"
mkdir -p "$VOXZIP_OUTPUT_DIR"

# --- Python path (repo root, so `from kv_compression...` / `from utils...` resolve) ---
export PYTHONPATH="${VOXZIP_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

echo "[VoxZip] VOXZIP_ROOT=$VOXZIP_ROOT"
echo "[VoxZip] VOXZIP_MODEL_PATH=$VOXZIP_MODEL_PATH"
echo "[VoxZip] VOXZIP_DATA_DIR=$VOXZIP_DATA_DIR"
echo "[VoxZip] VOXZIP_OUTPUT_DIR=$VOXZIP_OUTPUT_DIR"
echo "[VoxZip] PYTHONPATH includes vendored transformers"
