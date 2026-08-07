import json
import statistics
from pathlib import Path

def analyze_past_key_values(jsonl_file_path):
    """
    Analyze statistics of the past_key_values field in a JSONL file

    Args:
        jsonl_file_path: JSONL file path

    Returns:
        dict: dictionary containing the statistics
    """
    past_key_values = []

    # Read the JSONL file
    with open(jsonl_file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                if 'past_kv_length' in data:
                    past_key_values.append(data['past_kv_length'])
                else:
                    print(f"Warning: line {line_num} has no past_key_values field")
            except json.JSONDecodeError as e:
                print(f"Error: JSON parsing failed on line {line_num}: {e}")
                continue

    if not past_key_values:
        print("Error: no valid past_key_values data found")
        return None

    # Compute statistics
    stats = {
        'count': len(past_key_values),
        'min': min(past_key_values),
        'max': max(past_key_values),
        'mean': statistics.mean(past_key_values),
        'median': statistics.median(past_key_values),
        'sum': sum(past_key_values),
        'data': past_key_values
    }

    return stats

def print_statistics(stats):
    """Print the statistics"""
    if not stats:
        return

    print("=" * 50)
    print("past_key_values statistics")
    print("=" * 50)
    print(f"Total count: {stats['count']}")
    print(f"Min: {stats['min']}")
    print(f"Max: {stats['max']}")
    print(f"Mean: {stats['mean']:.2f}")
    print(f"Median: {stats['median']}")
    print(f"Sum: {stats['sum']}")
    print("=" * 50)

    # Print data distribution (if the data size is small)
    if stats['count'] <= 20:
        print("\nDetailed data:")
        for i, value in enumerate(stats['data'], 1):
            print(f"  {i:2d}. {value}")

    # Print some extra statistics
    print(f"\nData range: {stats['max'] - stats['min']}")
    print(f"Difference between mean and median: {abs(stats['mean'] - stats['median']):.2f}")

def main():
    # File path - modify to your actual path
    jsonl_file_path = "/mnt/dolphinfs/hdd_pool/docker/user/hadoop-fsprisk/telemarketing/jiawenxu02/KVCompression/Qwen3omni/results/MMAR/audio-only/mmar.jsonl"

    # Check whether the file exists
    if not Path(jsonl_file_path).exists():
        print(f"Error: file '{jsonl_file_path}' does not exist")
        return

    # Analyze the data
    stats = analyze_past_key_values(jsonl_file_path)

    if stats:
        print_statistics(stats)

        # Optional: save the results to a file
        # output_file = "past_key_values_statistics.json"
        # with open(output_file, 'w', encoding='utf-8') as f:
        #     json.dump(stats, f, indent=2, ensure_ascii=False)
        # print(f"\nStatistics saved to: {output_file}")

if __name__ == "__main__":
    main()
