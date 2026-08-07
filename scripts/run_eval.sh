#!/bin/bash
# Evaluate result JSONL files produced by the drivers above.
#
# Generic GPT-4o-mini judge (Vox-Infinity / MMAR / MMAU / SPIRAL):
#   bash scripts/run_eval.sh file1.jsonl file2.jsonl ...
# IEMOCAP (exact-match per emotion):
#   python eval/eval_iemocap.py --input_file <jsonl>
# MMSU (ABCD accuracy by category):
#   python eval/evaluate_mmsu.py --input_file <jsonl>
# AudioMarathon (letter-match accuracy):
#   python eval/evaluate_Audio_Marathon.py --input_file <jsonl>
# Duration-bucketed accuracy (Vox-Infinity analysis):
#   python eval/summary_results.py --input_file <jsonl>
#
# The GPT judge requires an OpenAI-compatible API key (see eval/GetGPTScore_meituan_api.py).

set -e
[ $# -eq 0 ] && { echo "usage: bash scripts/run_eval.sh <jsonl> [<jsonl> ...]"; exit 1; }

EVAL="$VOXZIP_ROOT/eval/evalute_output.py"
SUFFIX="_gpt4mini_evaluated.jsonl"

for f in "$@"; do
  [ -f "$f" ] || { echo "[skip] not found: $f"; continue; }
  HAS_OPTS="false"
  case "$(basename "$f")" in
    *Conversational*) HAS_OPTS="true" ;;   # Conversational split uses A/B/C/D options
  esac
  echo "[eval] $f (has_options=$HAS_OPTS)"
  python "$EVAL" --input_file "$f" --has_options "$HAS_OPTS" \
    --output_file_suffix "$SUFFIX" --start_from 0
done
echo "done."
