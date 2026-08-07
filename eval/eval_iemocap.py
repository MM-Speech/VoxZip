#!/usr/bin/env python3
import json
import sys
import re
from collections import defaultdict

def normalize(text: str) -> str:
    return text.strip().lower()

def extract_answer(model_output: str, options: list) -> str:
    """Extract the emotion word from model_output that best matches the options"""
    out = model_output.strip()
    # First try exact match (case-insensitive)
    for opt in options:
        if normalize(opt) == normalize(out):
            return opt
    # Then try containment match (the output contains some option)
    for opt in options:
        if normalize(opt) in normalize(out):
            return opt
    # Find the first option that appears in the output (by position of appearance)
    positions = {}
    out_lower = normalize(out)
    for opt in options:
        idx = out_lower.find(normalize(opt))
        if idx != -1:
            positions[opt] = idx
    if positions:
        return min(positions, key=positions.get)
    return None  # cannot match

def evaluate(path: str, max_samples: int = None):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    if max_samples:
        records = records[:max_samples]
    total = len(records)
    correct = 0

    # per-emotion stats: {emotion: [total, correct]}
    emo_stats = defaultdict(lambda: [0, 0])
    unmatched = []

    for r in records:
        correct_answer = r['correct_answer']
        options = r.get('options', [])
        model_output = r.get('model_output', '')

        predicted = extract_answer(model_output, options)

        emo_stats[correct_answer][0] += 1
        if predicted is not None and normalize(predicted) == normalize(correct_answer):
            correct += 1
            emo_stats[correct_answer][1] += 1
        else:
            unmatched.append({
                'question_id': r.get('question_id'),
                'correct': correct_answer,
                'predicted': predicted,
                'raw_output': model_output[:80],
            })

    # ── output results ──────────────────────────────────────────────────
    print(f"\n{'='*55}")
    print(f"{'Emotion':<18} {'Total':>6} {'Correct':>8} {'Accuracy':>10}")
    print(f"{'-'*55}")

    for emo in sorted(emo_stats.keys()):
        n, c = emo_stats[emo]
        acc = c / n * 100 if n > 0 else 0
        print(f"{emo:<18} {n:>6} {c:>8} {acc:>9.1f}%")

    print(f"{'='*55}")
    overall = correct / total * 100 if total > 0 else 0
    print(f"{'OVERALL':<18} {total:>6} {correct:>8} {overall:>9.1f}%")
    print(f"{'='*55}\n")

    if unmatched:
        print(f"Unmatched / wrong predictions: {len(unmatched)}")
        for u in unmatched[:5]:
            print(f"  [{u['question_id']}] correct={u['correct']} predicted={u['predicted']} raw={u['raw_output']!r}")
        if len(unmatched) > 5:
            print(f"  ... and {len(unmatched)-5} more")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/IEMOCAP/iemocap_results_only_audio.jsonl")
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()
    evaluate(args.jsonl, max_samples=args.max_samples)
