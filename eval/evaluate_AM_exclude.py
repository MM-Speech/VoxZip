#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate the accuracy of AudioMarathon test results"""

import json
import argparse
from typing import Dict, Optional


def normalize_answer(answer: str) -> str:
    """Normalize the answer to an uppercase letter"""
    if not answer:
        return ""
    answer = str(answer).strip()
    # Handle the <think>...</think>\n\n{answer} format
    if '</think>' in answer:
        after_think = answer.split('</think>')[-1].strip()
        if after_think:
            answer = after_think
    answer = answer.strip().upper()
    if answer and answer[0].isalpha():
        return answer[0]
    return answer


def extract_answer_from_options(correct_answer: str, options: str) -> Optional[str]:
    """Extract the letter label corresponding to correct_answer from options"""
    if not options or not correct_answer:
        return None

    option_list = [opt.strip() for opt in options.split('|')]
    option_list = [opt for opt in option_list if opt]
    labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']

    # Exact match
    for i, option in enumerate(option_list):
        if option.strip() == correct_answer.strip():
            return labels[i] if i < len(labels) else None

    # Fuzzy match
    correct_answer_lower = correct_answer.strip().lower()
    for i, option in enumerate(option_list):
        if correct_answer_lower in option.lower() or option.lower() in correct_answer_lower:
            return labels[i] if i < len(labels) else None

    return None


def parse_correct_answer(correct_answer: str, options: str) -> str:
    """Parse correct_answer and return the letter label (supports letter or text format)"""
    correct_answer = str(correct_answer).strip()
    normalized = normalize_answer(correct_answer)

    if normalized and len(normalized) == 1 and normalized.isalpha() and normalized >= 'A' and normalized <= 'Z':
        original_clean = correct_answer.upper().strip()
        if len(original_clean) == 1 or (len(original_clean) <= 2 and original_clean[0].isalpha()):
            return normalized

    if options:
        extracted = extract_answer_from_options(correct_answer, options)
        if extracted:
            return extracted

    return normalized if normalized else ""


def calculate_accuracy(jsonl_path: str, verbose: bool = True, max_samples: Optional[int] = None) -> Dict:
    """Compute accuracy statistics"""
    results = []
    correct_count = 0
    total_count = 0
    error_cases = []

    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                except json.JSONDecodeError as e:
                    if verbose:
                        print(f"Warning: JSON parsing failed on line {line_num}: {e}")
                    continue

                model_output = data.get('model_output', '')
                correct_answer = data.get('correct_answer', '')
                options = data.get('options', '')

                if not model_output or not correct_answer:
                    if verbose:
                        print(f"Warning: line {line_num} is missing required fields")
                    continue

                model_answer = normalize_answer(model_output)
                correct_label = parse_correct_answer(correct_answer, options)

                # Keep only samples whose correct answer is A or B
                if correct_label not in ('A', 'B'):
                    continue

                is_correct = (model_answer == correct_label)

                total_count += 1
                if is_correct:
                    correct_count += 1
                else:
                    error_cases.append({
                        'line': line_num,
                        'model_output': model_output,
                        'model_answer': model_answer,
                        'correct_answer': correct_answer,
                        'correct_label': correct_label,
                        'options': options
                    })

                results.append({
                    'line': line_num,
                    'is_correct': is_correct,
                    'model_answer': model_answer,
                    'correct_label': correct_label
                })

                if max_samples is not None and total_count >= max_samples:
                    break

    except FileNotFoundError:
        print(f"Error: file does not exist: {jsonl_path}")
        return {}
    except Exception as e:
        print(f"Error: error while reading the file: {e}")
        return {}

    accuracy = (correct_count / total_count * 100) if total_count > 0 else 0.0
    stats = {
        'total_count': total_count,
        'correct_count': correct_count,
        'error_count': total_count - correct_count,
        'accuracy': accuracy,
        'error_cases': error_cases[:10] if verbose else []
    }

    if verbose:
        print("=" * 60)
        print(f"Accuracy statistics: {jsonl_path}")
        print("=" * 60)
        print(f"Total samples: {total_count}")
        print(f"Correct: {correct_count}")
        print(f"Errors: {total_count - correct_count}")
        print(f"Accuracy: {accuracy:.2f}%")
        print("=" * 60)

        if error_cases:
            print(f"\nError cases (showing the first {min(10, len(error_cases))}):")
            for i, case in enumerate(error_cases[:10], 1):
                print(f"\nError case {i}:")
                print(f"  Line: {case['line']}")
                print(f"  Model output: {case['model_output']} (normalized: {case['model_answer']})")
                print(f"  Correct answer: {case['correct_answer']} (label: {case['correct_label']})")
                print(f"  Options: {case['options']}")

    return stats


def main():
    parser = argparse.ArgumentParser(description='Evaluate the accuracy of AudioMarathon test results')
    parser.add_argument('--jsonl_path', type=str, required=False, default='/data/KVCompression/Qwen3Omni/results/AudioMarathon/snapkv/RACE/qwen3omni_cam.jsonl', help='result file path')
    parser.add_argument('--verbose', action='store_true', default=True, help='show verbose information')
    parser.add_argument('--max_samples', type=int, required=False, default=None, help='only evaluate the first max_samples valid samples (unlimited by default)')
    args = parser.parse_args()

    calculate_accuracy(args.jsonl_path, verbose=args.verbose, max_samples=args.max_samples)


if __name__ == '__main__':
    main()
