"""Synthetic ablations for routed Hebbian adapter memory.

This script compares four modes on clustered two-task regression:

1. single: one HebbianLoRA adapter
2. routed: novelty-routed Hebbian adapter bank
3. random: random slot routing control
4. task_id: oracle task-ID routing upper-bound

Run:
    python benchmarks/ablations.py
"""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from hebbnet import HebbianLoRALayer, RoutedHebbianLoRALayer


def make_task(seed: int, center_sign: float, n: int, d: int, h: int):
    gen = torch.Generator().manual_seed(seed)
    center = torch.ones(d) * center_sign
    x = center + torch.randn(n, d, generator=gen) * 0.20
    w = torch.randn(h, d, generator=gen) * 0.20
    y = torch.tanh(F.linear(x, w))
    return x, y


def relative_forgetting(before: float, after: float) -> float:
    return (after - before) / max(before, 1e-8)


def train_single(seed: int, epochs: int, d: int, h: int, rank: int, n: int):
    xa, ya = make_task(seed, 1.0, n, d, h)
    xb, yb = make_task(seed + 1000, -1.0, n, d, h)
    base = nn.Linear(d, h)
    layer = HebbianLoRALayer.from_linear(base, rank=rank, confirm_threshold=1, lr_B=0.03)
    for _ in range(epochs):
        layer.hebb_update(xa[: n // 2], ya[: n // 2])
    before = F.mse_loss(layer(xa[n // 2 :]), ya[n // 2 :]).item()
    for _ in range(epochs):
        layer.hebb_update(xb[: n // 2], yb[: n // 2])
    after = F.mse_loss(layer(xa[n // 2 :]), ya[n // 2 :]).item()
    return relative_forgetting(before, after), 1


def train_routed(seed: int, epochs: int, d: int, h: int, rank: int, n: int, threshold: float):
    xa, ya = make_task(seed, 1.0, n, d, h)
    xb, yb = make_task(seed + 1000, -1.0, n, d, h)
    base = nn.Linear(d, h)
    layer = RoutedHebbianLoRALayer.from_linear(
        base, rank=rank, slots=4, novelty_threshold=threshold, lr_B=0.03
    )
    for _ in range(epochs):
        layer.hebb_update(xa[: n // 2], ya[: n // 2])
    before = F.mse_loss(layer(xa[n // 2 :]), ya[n // 2 :]).item()
    for _ in range(epochs):
        layer.hebb_update(xb[: n // 2], yb[: n // 2])
    after = F.mse_loss(layer(xa[n // 2 :]), ya[n // 2 :]).item()
    return relative_forgetting(before, after), layer.active_slots


def train_task_id(seed: int, epochs: int, d: int, h: int, rank: int, n: int):
    xa, ya = make_task(seed, 1.0, n, d, h)
    xb, yb = make_task(seed + 1000, -1.0, n, d, h)
    base = nn.Linear(d, h)
    layer_a = HebbianLoRALayer.from_linear(base, rank=rank, confirm_threshold=1, lr_B=0.03)
    layer_b = HebbianLoRALayer.from_linear(base, rank=rank, confirm_threshold=1, lr_B=0.03)
    for _ in range(epochs):
        layer_a.hebb_update(xa[: n // 2], ya[: n // 2])
    before = F.mse_loss(layer_a(xa[n // 2 :]), ya[n // 2 :]).item()
    for _ in range(epochs):
        layer_b.hebb_update(xb[: n // 2], yb[: n // 2])
    after = F.mse_loss(layer_a(xa[n // 2 :]), ya[n // 2 :]).item()
    return relative_forgetting(before, after), 2


def train_random(seed: int, epochs: int, d: int, h: int, rank: int, n: int):
    """Random control: separate slots exist but assignment is unrelated to novelty."""
    gen = torch.Generator().manual_seed(seed)
    xa, ya = make_task(seed, 1.0, n, d, h)
    xb, yb = make_task(seed + 1000, -1.0, n, d, h)
    base = nn.Linear(d, h)
    slots = [HebbianLoRALayer.from_linear(base, rank=rank, confirm_threshold=1, lr_B=0.03) for _ in range(2)]
    slot_a = int(torch.randint(0, 2, (1,), generator=gen).item())
    slot_b = int(torch.randint(0, 2, (1,), generator=gen).item())
    for _ in range(epochs):
        slots[slot_a].hebb_update(xa[: n // 2], ya[: n // 2])
    before = F.mse_loss(slots[slot_a](xa[n // 2 :]), ya[n // 2 :]).item()
    for _ in range(epochs):
        slots[slot_b].hebb_update(xb[: n // 2], yb[: n // 2])
    after = F.mse_loss(slots[slot_a](xa[n // 2 :]), ya[n // 2 :]).item()
    return relative_forgetting(before, after), len(set([slot_a, slot_b]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--n", type=int, default=256)
    parser.add_argument("--d", type=int, default=20)
    parser.add_argument("--h", type=int, default=8)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.15)
    parser.add_argument("--csv", type=Path, default=None)
    args = parser.parse_args()

    modes = {
        "single": lambda s: train_single(s, args.epochs, args.d, args.h, args.rank, args.n),
        "routed": lambda s: train_routed(s, args.epochs, args.d, args.h, args.rank, args.n, args.threshold),
        "random": lambda s: train_random(s, args.epochs, args.d, args.h, args.rank, args.n),
        "task_id": lambda s: train_task_id(s, args.epochs, args.d, args.h, args.rank, args.n),
    }

    rows = []
    for mode, fn in modes.items():
        for seed in range(args.seeds):
            forgetting, active_slots = fn(seed)
            rows.append({"mode": mode, "seed": seed, "forgetting": forgetting, "active_slots": active_slots})

    print("Synthetic ablation results")
    for mode in modes:
        vals = [r["forgetting"] for r in rows if r["mode"] == mode]
        slots = [r["active_slots"] for r in rows if r["mode"] == mode]
        print(f"{mode:8s} forgetting={statistics.mean(vals):8.3f} slots={statistics.mean(slots):4.2f}")

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["mode", "seed", "forgetting", "active_slots"])
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
