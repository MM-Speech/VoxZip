import json
import argparse
import os
from collections import defaultdict
from typing import Dict, List, Tuple

class HistoryDurationAnalyzer:
    def __init__(self, ranges: List[Tuple[float, float]] = None, max_samples: int = None):
        if ranges is None:
            self.ranges = [(0, 120), (120, 240), (240, 360), (360, float('inf'))]
        else:
            self.ranges = ranges
        self.max_samples = max_samples

    def analyze_accuracy_by_duration(self, data: List[dict]) -> Dict[str, dict]:
        range_stats = {}
        for range_start, range_end in self.ranges:
            range_key = f"{range_start}-{range_end}" if range_end != float('inf') else f"{range_start}+"
            range_stats[range_key] = {
                'range': (range_start, range_end),
                'total_samples': 0,
                'correct_samples': 0,
                'accuracy': 0.0,
                'samples': []
            }

        valid_samples_count = 0
        total_samples_count = len(data)
        invalid_evaluation_count = 0
        count = 0
        for sample in data:
            count += 1
            if self.max_samples is not None and count > self.max_samples:
                break

            evaluation = sample['result']['evaluation']
            if evaluation not in ['Correct', 'Incorrect','Unknown']:
                invalid_evaluation_count += 1
                continue

            valid_samples_count += 1

            duration = None
            for key in ['HistoryDuration', 'history_duration', 'duration']:
                if key in sample:
                    duration = sample[key]
                    break

            if duration is None:
                continue

            for range_start, range_end in self.ranges:
                if range_start <= duration < range_end:
                    range_key = f"{range_start}-{range_end}" if range_end != float('inf') else f"{range_start}+"

                    range_stats[range_key]['total_samples'] += 1
                    if evaluation == 'Correct':
                        range_stats[range_key]['correct_samples'] += 1

                    range_stats[range_key]['samples'].append({
                        'duration': duration,
                        'evaluation': evaluation
                    })
                    break

        # Compute accuracy
        for range_key in range_stats:
            stats = range_stats[range_key]
            if stats['total_samples'] > 0:
                stats['accuracy'] = stats['correct_samples'] / stats['total_samples']
            else:
                stats['accuracy'] = 0.0

        print(f"Data statistics: total samples={total_samples_count}, valid samples={valid_samples_count} (evaluation is Correct/Incorrect)")
        if invalid_evaluation_count > 0:
            print(f"Skipped samples={invalid_evaluation_count} (evaluation is not Correct or Incorrect)")

        return range_stats

    def print_statistics(self, range_stats: Dict[str, dict]):
        print("Accuracy statistics by history duration range:")
        print("-" * 60)
        print(f"{'Range':<15} {'Total':<10} {'Correct':<10} {'Accuracy':<10}")
        print("-" * 60)

        for range_key, stats in sorted(range_stats.items()):
            if stats['total_samples'] > 0:
                print(f"{range_key:<15} {stats['total_samples']:<10} {stats['correct_samples']:<10} {stats['accuracy']:.3f}")

        print("-" * 60)

        total_samples = sum(stats['total_samples'] for stats in range_stats.values())
        total_correct = sum(stats['correct_samples'] for stats in range_stats.values())
        if total_samples > 0:
            overall_accuracy = total_correct / total_samples
            print(f"Overall statistics: total samples={total_samples}, overall accuracy={overall_accuracy:.3f}")

def read_jsonl_file(jsonl_file_path: str) -> List[dict]:
    data = []
    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
                data.append(item)
            except json.JSONDecodeError as e:
                print(f"Warning: JSON parse error on line {line_num}: {e}")
    return data

def analyze_jsonl_file(jsonl_file_path: str, ranges: List[Tuple[float, float]] = None, max_samples: int = None) -> Dict[str, dict]:
    print(f"Analyzing JSONL file: {jsonl_file_path}")
    data = read_jsonl_file(jsonl_file_path)

    if not data:
        print("No valid data read")
        return {}

    print(f"Successfully read {len(data)} records")
    if max_samples is not None:
        print(f"Will only evaluate the first {max_samples} samples")

    analyzer = HistoryDurationAnalyzer(ranges, max_samples)
    stats = analyzer.analyze_accuracy_by_duration(data)
    analyzer.print_statistics(stats)

    return stats

def main():
    parser = argparse.ArgumentParser(description="Compute the history-duration-range accuracy of the first N samples in a JSONL")
    parser.add_argument("--jsonl_path", type=str, nargs='?', default="/data/KVCompression/Qwen3Omni/results/h2o/Ultra-Multi-Turn/qwen3_omni_results_1k_gpt4mini_evaluated.jsonl", help="JSONL file path to analyze")
    parser.add_argument("--max_samples", type=int, default=99999, help="only count the first N samples (count all by default)")
    args = parser.parse_args()

    # custom_ranges = [(0, 120), (120, 240), (240,70000)]
    custom_ranges = [(0, 120), (120, 240), (240, 480), (480, 100000)]
    analyze_jsonl_file(args.jsonl_path, custom_ranges, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
