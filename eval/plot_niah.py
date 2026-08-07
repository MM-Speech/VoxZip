"""
NIAH (Needle-In-A-HayStack) Heatmap
====================================
Usage:
    python plot_niah.py -i file1.jsonl file2.jsonl ...
    python plot_niah.py -i results/Vox/embed_compression/Ultra/audio2text_time/*_gpt4mini_evaluated.jsonl
    python plot_niah.py -i file1.jsonl -o my_output.png

Records from multiple files are merged and counted together to produce a single heatmap.
- X axis: history_total_duration (total conversation duration, representing the "haystack" length)
- Y axis: history_duration / history_total_duration (relative position of the answer, representing the "needle" position)
- Color: average score within each cell (0=all wrong, 1=all correct)
"""

import argparse
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ── Default parameters ───────────────────────────────────────────────────────
DEFAULT_FILES = [
    "results/Vox/embed_compression/Ultra/audio2text_time/average_1_1_10%_70_280_gpt4mini_evaluated.jsonl",
]

N_DUR_BINS = 15   # number of bins on the X axis (total duration)
N_POS_BINS = 15   # number of bins on the Y axis (relative position)
OUTPUT_FILE = Path(__file__).parent / "niah_heatmap.png"
# ─────────────────────────────────────────────────────────────────────────────


def load_files(paths):
    records = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            print(f"[WARN] file does not exist, skipping: {p}")
            continue
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                score = (obj.get("result") or {}).get("score", None)
                if score is None:
                    continue
                total = obj.get("history_total_duration", 0)
                hist  = obj.get("history_duration", 0)
                if total <= 0:
                    continue
                rel = min(max(hist / total, 0.0), 1.0)
                records.append({
                    "total": total,
                    "rel":   rel,
                    "score": float(score),
                })
    return records


def build_heatmap(records, n_dur, n_pos, dur_cap=None):
    # If a cap is specified, samples exceeding it are skipped directly
    if dur_cap is not None:
        before = len(records)
        records = [r for r in records if r["total"] < dur_cap]
        print(f"[cap={dur_cap:.0f}s] filtered out {before - len(records)} records, {len(records)} remaining")

    totals = [r["total"] for r in records]

    dur_edges = np.percentile(totals, np.linspace(0, 100, n_dur + 1))
    dur_edges[0]  -= 1e-6
    dur_edges[-1] += 1e-6
    dur_edges = np.unique(dur_edges)

    n_dur_actual = len(dur_edges) - 1
    pos_edges    = np.linspace(0.0, 1.0 + 1e-6, n_pos + 1)

    total_score = np.zeros((n_pos, n_dur_actual))
    count       = np.zeros((n_pos, n_dur_actual), dtype=int)

    for r in records:
        di = int(np.searchsorted(dur_edges, r["total"], side="right")) - 1
        pi = int(np.searchsorted(pos_edges, r["rel"],   side="right")) - 1
        di = min(max(di, 0), n_dur_actual - 1)
        pi = min(max(pi, 0), n_pos        - 1)
        total_score[pi, di] += r["score"]
        count[pi, di]       += 1

    with np.errstate(invalid="ignore"):
        heat = np.where(count > 0, total_score / count, np.nan)

    return heat, dur_edges, pos_edges, count, None


def plot(heat, dur_edges, pos_edges, count, title, out_path, cap_label=None):  # cap_label kept for signature compatibility, no longer used
    n_pos, n_dur = heat.shape

    fig, ax = plt.subplots(figsize=(14, 8))

    cmap = plt.cm.RdYlGn.copy()
    cmap.set_bad(color=cmap(1.0))  # cells with no samples are shown in green (the color corresponding to score=1.0)

    im = ax.imshow(
        heat,
        aspect="auto",
        origin="lower",
        cmap=cmap,
        vmin=0.0,
        vmax=1.0,
        interpolation="nearest",
    )

    # ── X axis ticks (total duration, in seconds) ────────────────────────────
    x_ticks = np.arange(n_dur)
    x_labels = [f"{dur_edges[i]:.0f}" for i in range(n_dur)]
    # If the last bin has a cap, change it to a >=xxx label
    if cap_label is not None:
        x_labels[-1] = cap_label
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=35, ha="right", fontsize=8)

    # ── Y axis ticks (relative position, percentage) ─────────────────────────
    y_ticks  = np.arange(n_pos)
    y_labels = [f"{pos_edges[i]*100:.0f}%" for i in range(n_pos)]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)

    # ── Grid lines (to help visual alignment) ────────────────────────────────
    ax.set_xticks(np.arange(n_dur) - 0.5, minor=True)
    ax.set_yticks(np.arange(n_pos) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=0.5)
    ax.tick_params(which="minor", length=0)

    # ── Labels ───────────────────────────────────────────────────────────────
    ax.set_xlabel("Total Conversational Duration", fontsize=11)
    ax.set_ylabel("Needle position", fontsize=11)

    # ── Color bar ────────────────────────────────────────────────────────────
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Average Score", fontsize=10)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["0.0\n(Wrong)", "0.25", "0.5", "0.75", "1.0\n(Correct)"])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"[OK] image saved: {out_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw NIAH heatmap from evaluated jsonl files.")
    parser.add_argument(
        "-i", "--input",
        nargs="+",
        metavar="FILE",
        help="one or more *_gpt4mini_evaluated.jsonl files, supports wildcard expansion",
    )
    parser.add_argument(
        "-o", "--output",
        default=str(OUTPUT_FILE),
        metavar="PNG",
        help=f"output image path (default: {OUTPUT_FILE})",
    )
    parser.add_argument(
        "--cap",
        type=float,
        default=None,
        metavar="SEC",
        help="samples exceeding this duration (seconds) are all placed in the last bin, e.g. --cap 500",
    )
    args = parser.parse_args()

    input_files = args.input if args.input else [Path(__file__).parent / f for f in DEFAULT_FILES]

    print(f"Loading {len(input_files)} files ...")
    records = load_files(input_files)
    print(f"{len(records)} valid records in total")

    if not records:
        print("[ERROR] no usable records, exiting")
        sys.exit(1)

    # Compute and print the average accuracy before the cap
    all_scores = [r["score"] for r in records]
    avg_accuracy_all = np.mean(all_scores) if all_scores else 0.0
    print(f"\n{'='*60}")
    print(f"Average accuracy (all, before cap): {avg_accuracy_all:.4f} ({avg_accuracy_all*100:.2f}%)")

    heat, dur_edges, pos_edges, count, cap_label = build_heatmap(
        records, N_DUR_BINS, N_POS_BINS, dur_cap=args.cap
    )

    # Compute and print the average accuracy after the cap
    if args.cap is not None:
        filtered_records = [r for r in records if r["total"] < args.cap]
        filtered_scores = [r["score"] for r in filtered_records]
        avg_accuracy_capped = np.mean(filtered_scores) if filtered_scores else 0.0
        print(f"Average accuracy (cap={args.cap:.0f}s after, {len(filtered_records)} records): {avg_accuracy_capped:.4f} ({avg_accuracy_capped*100:.2f}%)")
    print(f"{'='*60}\n")

    # Title: list all file names (truncated when too many)
    names = [Path(f).name for f in input_files]
    if len(names) <= 3:
        title_files = "\n".join(names)
    else:
        title_files = ", ".join(names[:3]) + f" ... (+{len(names)-3} more)"
    title = f"NIAH Heatmap  —  {len(records)} samples from {len(input_files)} file(s)\n{title_files}"

    plot(heat, dur_edges, pos_edges, count, None, args.output, cap_label=cap_label)
