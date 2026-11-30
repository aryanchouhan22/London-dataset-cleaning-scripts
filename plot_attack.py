#!/usr/bin/env python3
"""
Plot normal vs attack patterns for SAME user & SAME window
Supports:
  --consumer 5
  --consumer ABCD123...
"""

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt

# -------- GLOBAL STYLE SETTINGS --------
plt.rcParams['font.family'] = 'Nimbus Roman'
plt.rcParams['axes.labelsize'] = 20       # Increased from 16 (+2 points)
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titlesize'] = 22       # Increased from 18 (+2 points)
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['legend.fontsize'] = 13

# New settings for tick labels (the numbers on axes)
plt.rcParams['xtick.labelsize'] = 14      # Increased size
plt.rcParams['ytick.labelsize'] = 14      # Increased size

def plot_attacks(npz_path, consumer=None, start=None, save="attack_plot.png"):
    data = np.load(npz_path, allow_pickle=True)

    X_seq = data['X_seq']
    y = data['y'].astype(int)
    sample_ids = data['sample_ids'].astype(str)
    consumer_idx = data['consumer_idx'].astype(int)
    date_start = data['date_start'].astype(int)
    attack_map = json.loads(data['attack_map'].tolist())

    # ---------- Select Consumer ----------
    if consumer is None:
        chosen_consumer = consumer_idx[0]
        print(f"[INFO] Auto-selected consumer index: {chosen_consumer}")
    else:
        if consumer.isdigit():
            chosen_consumer = int(consumer)
        else:
            mask_id = sample_ids == consumer
            if not mask_id.any():
                raise RuntimeError("Consumer ID not found in dataset!")
            chosen_consumer = consumer_idx[mask_id][0]

    mask_cons = consumer_idx == chosen_consumer
    if not mask_cons.any():
        raise RuntimeError("No samples found for selected consumer!")

    # ---------- Select Same Window ----------
    starts = np.unique(date_start[mask_cons])
    chosen_start = starts[0] if start is None else start

    mask = mask_cons & (date_start == chosen_start)
    indices = np.where(mask)[0]

    if len(indices) == 0:
        raise RuntimeError("No window found for this consumer!")

    print(f"[INFO] Using consumer index: {chosen_consumer}, window start: {chosen_start}")

    # ---------- Collect Normal + Attacks ----------
    normal = None
    attacks = {}

    for idx in indices:
        label = int(y[idx])
        name = attack_map.get(label, f"Attack-{label}")
        seq = X_seq[idx]

        if label == 0:
            normal = seq
        else:
            attacks[name] = seq

    if normal is None:
        normal = X_seq[indices[0]]

    # ---------- Vibrant Colors ----------
    vibrant_colors = [
        "#FF000D",  # Bright Red
        "#9C27B0",  # Vibrant Purple
        "#39FF14",  # Bright Green
        "#0000FF",  # Bright Blue
        "#FFED29",  # Vibrant Orange
        "#FF1493",  # Deep Pink
        "#0000FF",  # Cyan
    ]

    # ---------- Separate Markers ----------
    markers = ['o', 'd', '*', 'D', 'P', 'X', '*']

    x = np.arange(len(normal))

    fig, ax = plt.subplots(figsize=(11, 5))

    # Normal thick black line (no marker)
    ax.plot(
        x, normal,
        color='black',
        linewidth=3,
        label='Normal',
        zorder=10
    )

    # Plot attacks with unique marker + color
    for i, (name, series) in enumerate(attacks.items()):
        color = vibrant_colors[i % len(vibrant_colors)]
        marker = markers[i % len(markers)]

        ax.plot(
            x, series,
            linewidth=2,
            marker=marker,
            markersize=6,
            alpha=0.95,
            color=color,
            label=name
        )

    # Bold the tick labels (the values on the axes)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontweight('bold')

    ax.set_xlabel("Time Steps(Days)")
    ax.set_ylabel("Electricity Consumption(KWh)")
    ax.set_title("Normal vs FDI Attack Patterns")
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend()
    plt.tight_layout()

    plt.savefig(save, dpi=300)
    plt.show()
    print("[SAVED]", save)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", required=True,
                        help="Path to sequences.npz")
    parser.add_argument("--consumer", default=None,
                        help="Consumer index OR string ID")
    parser.add_argument("--start", type=int, default=None,
                        help="Window start index")
    parser.add_argument("--save", default="attack_plot.png",
                        help="Output figure path")
    args = parser.parse_args()

    plot_attacks(args.npz, args.consumer, args.start, args.save)

if __name__ == "__main__":
    main()
