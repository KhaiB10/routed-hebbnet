"""Novelty-threshold sweep for RoutedHebbianLoRALayer.

Run:
    python benchmarks/threshold_sweep.py
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.ablations import train_routed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--thresholds", type=float, nargs="+", default=[0.05, 0.10, 0.15, 0.25, 0.50, 0.90])
    args = parser.parse_args()

    print("Novelty threshold sweep")
    for threshold in args.thresholds:
        vals = []
        slots = []
        for seed in range(args.seeds):
            forgetting, active_slots = train_routed(seed, 60, 20, 8, 4, 256, threshold)
            vals.append(forgetting)
            slots.append(active_slots)
        print(
            f"threshold={threshold:4.2f} "
            f"forgetting={statistics.mean(vals):8.3f} "
            f"active_slots={statistics.mean(slots):4.2f}"
        )


if __name__ == "__main__":
    main()
