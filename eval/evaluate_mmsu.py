"""
MMSU result evaluation script

Features:
- Dynamically categorize based on specified classification fields (e.g. task_name, sub-category, etc.)
- Compute the accuracy and sample count for each category
- Support combinations of multiple classification fields
"""

import argparse
import json
from collections import defaultdict
from typing import Dict, List, Optional, Any


def load_results(jsonl_path: str) -> List[Dict[str, Any]]:
    """Load results from a JSONL file"""
    results = []
    with open(jsonl_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))
    return results


def is_valid_abcd(answer: str) -> bool:
    """
    Check whether the answer is a valid ABCD format

    Args:
        answer: answer string

    Returns:
        whether it is a valid ABCD letter (A/B/C/D)
    """
    return answer.upper() in {'A', 'B', 'C', 'D'}


def evaluate_by_category(
    results: List[Dict[str, Any]],
    category_fields: List[str],
    verbose: bool = True,
    skip_invalid_abcd: bool = True,  # whether to skip samples whose answer_gt_abcd is not ABCD
    skip_tasks: Optional[List[str]] = None  # list of task names to skip
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate results based on the specified classification fields

    Args:
        results: list of results
        category_fields: list of fields used for classification, e.g. ['task_name', 'category', 'sub-category']
        verbose: whether to print verbose information
        skip_invalid_abcd: whether to skip samples whose answer_gt_abcd is not in ABCD format
                         (some tasks have groundtruth as a float or other format, not suitable for ABCD evaluation)
        skip_tasks: optional list of task names to skip, e.g. ['speech_duration_estimation']
                    these tasks can match ABCD but are too hard or not suitable for evaluation

    Returns:
        dictionary of classification statistics
    """
    # Initialize the list of tasks to skip
    if skip_tasks is None:
        skip_tasks = []

    # Dynamically maintain the classification statistics dictionary
    # structure: {field_value: {'correct': count, 'total': count, 'samples': []}}
    category_stats = defaultdict(lambda: {
        'correct': 0,
        'total': 0,
        'samples': []
    })

    # Collect all field values that appear (for reporting)
    all_field_values = defaultdict(set)

    # Count skipped samples
    skipped_count = 0
    skipped_invalid_abcd_count = 0
    skipped_task_count = 0
    skipped_details = []

    for result in results:
        model_output = result.get('model_output', '').strip().upper()
        answer_gt = result.get('answer_gt_abcd', '').strip().upper()
        task_name = result.get('task_name', '')

        # Skip specified tasks (e.g. speech_duration_estimation)
        if task_name in skip_tasks:
            skipped_task_count += 1
            if verbose:
                skipped_details.append({
                    'id': result.get('id', ''),
                    'task_name': task_name,
                    'reason': 'task is in the blacklist'
                })
            continue

        # Skip samples whose answer_gt_abcd is not a valid ABCD format
        if skip_invalid_abcd and not is_valid_abcd(answer_gt):
            skipped_invalid_abcd_count += 1
            if verbose:
                skipped_details.append({
                    'id': result.get('id', ''),
                    'task_name': task_name,
                    'model_output': model_output,
                    'answer_gt_abcd': answer_gt,
                    'answer_gt': result.get('answer_gt', ''),
                    'reason': 'answer_gt_abcd is not a valid ABCD format'
                })
            continue

        is_correct = model_output == answer_gt

        # Update statistics for each classification field
        for field in category_fields:
            field_value = result.get(field, 'unknown')
            # If the field value is a list, convert it to a string (to avoid unhashable type errors)
            if isinstance(field_value, list):
                field_value = ', '.join(str(v) for v in field_value)
            all_field_values[field].add(field_value)

            category_stats[(field, field_value)]['total'] += 1
            if is_correct:
                category_stats[(field, field_value)]['correct'] += 1

            # Save sample info (optional, for debugging)
            if verbose:
                category_stats[(field, field_value)]['samples'].append({
                    'id': result.get('id', ''),
                    'model_output': model_output,
                    'answer_gt': answer_gt,
                    'is_correct': is_correct,
                    'question': result.get('question', '')[:50]  # take the first 50 chars of the question
                })

    # Print skipped sample info
    total_skipped = skipped_invalid_abcd_count + skipped_task_count
    if total_skipped > 0:
        print(f"\nNote: a total of {total_skipped} samples were skipped")
        print(f"  - because answer_gt_abcd is not in ABCD format: {skipped_invalid_abcd_count}")
        print(f"  - because the task is in the blacklist: {skipped_task_count}")
        if verbose and skipped_details:
            print("\nExamples of skipped samples (first 10):")
            for detail in skipped_details[:10]:
                print(f"  ID: {detail['id']}")
                print(f"    Task: {detail['task_name']}")
                print(f"    Reason: {detail.get('reason', '')}")
                if 'answer_gt_abcd' in detail:
                    print(f"    answer_gt_abcd: {detail['answer_gt_abcd']}")
                    print(f"    answer_gt (raw): {detail['answer_gt']}")
                print()

    # Convert to a plain dict and compute accuracy
    final_stats = {}
    for (field, field_value), stats in sorted(category_stats.items()):
        accuracy = stats['correct'] / stats['total'] * 100 if stats['total'] > 0 else 0
        final_stats[f"{field}={field_value}"] = {
            'correct': stats['correct'],
            'total': stats['total'],
            'accuracy': round(accuracy, 2),
            'field': field,
            'field_value': field_value
        }

    return final_stats


def print_evaluation_results(
    results: Dict[str, Dict[str, Any]],
    title: str = "Evaluation results",
    sort_by: str = 'accuracy'  # 'accuracy' or 'field'
):
    """Print evaluation results"""
    print("\n" + "=" * 80)
    print(f"{title}")
    print("=" * 80)

    # Sort by accuracy (high to low)
    sorted_results = sorted(
        results.items(),
        key=lambda x: (x[1]['field'], -x[1]['accuracy'])
    )

    # Sort by accuracy
    if sort_by == 'accuracy':
        sorted_results = sorted(results.items(), key=lambda x: -x[1]['accuracy'])

    # Collect per-field statistics
    field_summary = defaultdict(lambda: {'correct': 0, 'total': 0})

    for key, stats in sorted_results:
        field = stats['field']
        field_summary[field]['correct'] += stats['correct']
        field_summary[field]['total'] += stats['total']

    # Print results for each category
    current_field = None
    for key, stats in sorted_results:
        field = stats['field']

        # Print field separator
        if field != current_field:
            if current_field is not None:
                # Print the summary of the previous field
                f = current_field
                summary = field_summary[f]
                acc = summary['correct'] / summary['total'] * 100 if summary['total'] > 0 else 0
                print(f"  [{f} summary] correct: {summary['correct']}/{summary['total']} ({acc:.2f}%)")
                print()
            current_field = field
            print(f"\n[{field}]")

        # Print the result for each value
        print(f"  {stats['field_value']:30s} | correct: {stats['correct']:3d}/{stats['total']:3d} | "
              f"accuracy: {stats['accuracy']:6.2f}% | "
              f"[{stats['correct']}/{stats['total']}]")

    # Print the summary of the last field
    if current_field is not None:
        summary = field_summary[current_field]
        acc = summary['correct'] / summary['total'] * 100 if summary['total'] > 0 else 0
        print(f"\n  [{current_field} summary] correct: {summary['correct']}/{summary['total']} ({acc:.2f}%)")

    # Print overall statistics
    print("\n" + "-" * 80)
    total_correct = sum(stats['correct'] for stats in results.values())
    total_samples = sum(stats['total'] for stats in results.values())
    overall_accuracy = total_correct / total_samples * 100 if total_samples > 0 else 0

    print(f"[Overall statistics]")
    print(f"  Total correct: {total_correct}")
    print(f"  Total samples: {total_samples}")
    print(f"  Overall accuracy: {overall_accuracy:.2f}%")
    print("=" * 80)


def print_summary_table(results: Dict[str, Dict[str, Any]]):
    """Print the summary table"""
    print("\n[Summary table]")
    print("-" * 100)
    print(f"{'Category':40s} | {'Correct':>6s} | {'Total':>6s} | {'Accuracy':>10s}")
    print("-" * 100)

    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: -x[1]['accuracy'])

    for key, stats in sorted_results:
        print(f"{key:40s} | {stats['correct']:6d} | {stats['total']:6d} | {stats['accuracy']:9.2f}%")

    print("-" * 100)

    # Overall
    total_correct = sum(stats['correct'] for stats in results.values())
    total_samples = sum(stats['total'] for stats in results.values())
    overall_accuracy = total_correct / total_samples * 100 if total_samples > 0 else 0
    print(f"{'Total':40s} | {total_correct:6d} | {total_samples:6d} | {overall_accuracy:9.2f}%")


def export_to_csv(results: Dict[str, Dict[str, Any]], output_path: str):
    """Export results to a CSV file"""
    import csv

    # Sort by accuracy
    sorted_results = sorted(results.items(), key=lambda x: -x[1]['accuracy'])

    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['Category', 'Field', 'Field value', 'Correct', 'Total', 'Accuracy(%)'])

        for key, stats in sorted_results:
            writer.writerow([
                key,
                stats['field'],
                stats['field_value'],
                stats['correct'],
                stats['total'],
                stats['accuracy']
            ])

    print(f"\nResults exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='MMSU result evaluation script')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='input JSONL file path')
    parser.add_argument('--category', '-c', type=str, default='task_name',
                        help='classification field, supports multiple fields separated by commas, e.g. "task_name,category,sub-category"')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='output CSV file path (optional)')
    parser.add_argument('--sort', '-s', type=str, default='field',
                        choices=['accuracy', 'field'],
                        help='sort method: accuracy or field (field name)')
    parser.add_argument('--max_samples', '-n', type=int, default=None,
                        help='only count the first N samples (optional); if unspecified, count all')
    parser.add_argument('--quiet', '-q', action='store_true',
                        help='quiet mode, reduce output')

    args = parser.parse_args()

    # Parse classification fields
    category_fields = [f.strip() for f in args.category.split(',')]

    print(f"Loading result file: {args.input}")
    results = load_results(args.input)
    print(f"Loaded {len(results)} results in total")

    # Limit the number of samples
    if args.max_samples is not None:
        results = results[:args.max_samples]
        print(f"Using only the first {len(results)} samples for statistics")

    print(f"Classification fields: {category_fields}")

    # Evaluate
    evaluation_results = evaluate_by_category(
        results,
        category_fields,
        verbose=not args.quiet
    )

    # Print results
    if not args.quiet:
        title = f"Evaluation results categorized by {', '.join(category_fields)}"
        print_evaluation_results(evaluation_results, title=title, sort_by=args.sort)
        print_summary_table(evaluation_results)

    # Export CSV
    if args.output:
        export_to_csv(evaluation_results, args.output)

    return evaluation_results


if __name__ == "__main__":
    main()
