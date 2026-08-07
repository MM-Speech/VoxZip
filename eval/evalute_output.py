import json
import os
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from GetGPTScore_meituan_api import GPTScoreEvaluator

def evaluate_jsonl_file(input_file_path: str, start_from: int = 0, output_file_suffix: str = "_evaluated.jsonl", has_options: bool = False):
    """
    Evaluate the accuracy of model outputs in a jsonl file

    Args:
        input_file_path: input jsonl file path
        start_from: the record to start evaluating from (0-based; default 0 means starting from the 1st record)
    """
    # Initialize the evaluator
    evaluator = GPTScoreEvaluator()

    # Statistics
    total_count = 0
    correct_count = 0
    error_count = 0

    input_path = Path(input_file_path)

    # Prepare the output file path
    output_file_name = input_path.stem + output_file_suffix
    output_file_path = input_path.parent / output_file_name

    # If starting from the middle, check whether the output file exists and tally existing results
    existing_correct_count = 0
    existing_total_count = 0
    file_mode = 'w'  # overwrite mode by default

    if start_from > 0:
        if output_file_path.exists():
            # Read existing results, count correct and total records
            try:
                with open(output_file_path, 'r', encoding='utf-8') as f:
                    for line in f:
                        try:
                            data = json.loads(line.strip())
                            existing_total_count += 1
                            result = data.get("result", {})
                            if result.get("evaluation") == "Correct":
                                existing_correct_count += 1
                        except:
                            continue

                if existing_total_count < start_from:
                    file_mode = 'a'  # append mode
                    print(f"Detected existing output file; {existing_total_count} records already evaluated ({existing_correct_count} correct)")
                    print(f"Will continue evaluating from record {start_from + 1} (skipping the first {start_from})")
                elif existing_total_count == start_from:
                    file_mode = 'a'  # append mode
                    print(f"Detected existing output file; {existing_total_count} records already evaluated ({existing_correct_count} correct)")
                    print(f"Will continue evaluating from record {start_from + 1}")
                else:
                    print(f"Warning: existing output file contains {existing_total_count} records, but start_from={start_from}")
                    print(f"Will append new results to the end of the file (may produce duplicate records)")
                    file_mode = 'a'
            except Exception as e:
                print(f"Error reading existing output file: {e}; will create a new file")
                file_mode = 'w'
        else:
            print(f"Output file does not exist; will start evaluating from record {start_from + 1} (skipping the first {start_from})")
            file_mode = 'w'
    else:
        # start_from = 0, start from scratch, overwrite the file
        if output_file_path.exists():
            print(f"Warning: output file already exists and will be overwritten (start_from=0)")
        file_mode = 'w'

    print(f"Start evaluating from record {start_from + 1} (start_from={start_from})")

    # Open the output file, ready to write in real time
    with open(output_file_path, file_mode, encoding='utf-8') as output_f:
        with open(input_file_path, 'r', encoding='utf-8') as input_f:
            for line_num, line in enumerate(input_f, 1):
                # Skip preceding lines
                if line_num <= start_from:
                    continue

                # Tally data for the current session
                total_count += 1
                try:
                    data = json.loads(line.strip())

                    # Extract required fields
                    question = data.get("question", "")
                    correct_answer = data.get("correct_answer", "")
                    model_output = data.get("model_output", "")
                    options = data.get("options", None)

                    # Determine whether there are valid options
                    # has_valid_options = is_valid_options(options)
                    has_valid_options = has_options

                    if has_valid_options:
                        result = evaluator.evaluate_model_response(
                            question=question,
                            correct_answer=correct_answer,
                            model_output=model_output,
                            has_options=True,
                            options=options
                        )
                    else:
                        result = evaluator.evaluate_model_response(
                            question=question,
                            correct_answer=correct_answer,
                            model_output=model_output,
                            has_options=False,
                            options=None
                        )

                    # Tally correct count
                    if result.get("evaluation") == "Correct":
                        correct_count += 1

                    # Keep all original fields, add the result field
                    output_data = {**data}
                    output_data["result"] = result

                    # Write the result in real time
                    output_f.write(json.dumps(output_data, ensure_ascii=False) + '\n')
                    output_f.flush()  # ensure immediate write to disk

                    # Print evaluation info
                    print(f"\n[Record {line_num}]")
                    print(f"Question: {question}")
                    print(f"Model Output: {model_output[:200]}{'...' if len(model_output) > 200 else ''}")  # limit output length
                    if has_valid_options:
                        print(f"Options: {options}")
                    else:
                        print("Options: None")
                    print(f"Evaluation: {result.get('evaluation', 'Unknown')} (Score: {result.get('score', 0.0)})")
                    print("-" * 80)

                except json.JSONDecodeError as e:
                    error_count += 1
                    print(f"\n[Record {line_num}] JSON parse error: {e}")
                    continue
                except Exception as e:
                    error_count += 1
                    print(f"\n[Record {line_num}] processing error: {e}")
                    continue

    # Compute accuracy (current session): error_count is the number of records that failed processing, total_count is the total number of records, processed_count is the number of successfully processed records, correct_count is the number of correct predictions, session_accuracy is the accuracy of the current session
    processed_count = total_count - error_count
    session_accuracy = correct_count / processed_count if processed_count > 0 else 0.0

    # Compute overall accuracy (including existing results)
    total_processed = existing_total_count + processed_count
    total_correct = existing_correct_count + correct_count
    overall_accuracy = total_correct / total_processed if total_processed > 0 else 0.0


    print("\n" + "=" * 80)
    print("Evaluation complete!")
    print("=" * 80)
    print(f"[Current session statistics]")
    print(f"  Records processed: {processed_count}")
    print(f"  Errors: {error_count}")
    print(f"  Correct predictions: {correct_count}")
    print(f"  Accuracy: {session_accuracy * 100:.2f}%")
    if start_from > 0:
        print(f"\n[Overall statistics (including existing results)]")
        print(f"  Total processed: {total_processed}")
        print(f"  Total correct: {total_correct}")
        print(f"  Overall accuracy: {overall_accuracy * 100:.2f}%")
    print(f"\nResults saved to: {output_file_path}")
    print("=" * 80)

    return {
        "total_count": total_count,
        "processed_count": processed_count,
        "error_count": error_count,
        "correct_count": correct_count,
        "session_accuracy": session_accuracy,
        "overall_accuracy": overall_accuracy,
        "output_file": str(output_file_path)
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate the accuracy of model outputs')
    parser.add_argument('--input_file', type=str,
                       default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/results/Vox/h2o/Personal/h2o_5k.jsonl",
                       help='input jsonl file path')
    parser.add_argument('--start_from', type=int, default=0,
                       help='the record to start evaluating from (0-based; default 0 means starting from the 1st record)')
    parser.add_argument('--output_file_suffix', type=str, default="_gpt4mini_evaluated.jsonl",
                       help='output file suffix')
    parser.add_argument('--has_options', action='store_true', default=True, help='whether options are present')
    parser.add_argument('--no_has_options', action='store_false', dest='has_options', help='no options present')
    args = parser.parse_args()

    evaluate_jsonl_file(args.input_file, start_from=args.start_from, output_file_suffix=args.output_file_suffix, has_options=args.has_options)
