"""Compare single-slot and routed Hebbian adapters on two synthetic tasks.

This benchmark is intentionally small. Its purpose is to test whether routing
can reduce interference relative to a single Hebbian adapter under a controlled
task-free setup. It is not a publication-grade result.

Run:
    python benchmarks/routed_two_task_sanity.py
"""

from __future__ import annotations

import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F

from hebbnet import HebbianLoRALayer, RoutedHebbianLoRALayer


def make_clustered_task(seed: int, center_sign: float, n: int = 256, d: int = 20, h: int = 8):
    gen = torch.Generator().manual_seed(seed)
    center = torch.ones(d) * center_sign
    x = center + torch.randn(n, d, generator=gen) * 0.20
    w = torch.randn(h, d, generator=gen) * 0.20
    y = torch.tanh(F.linear(x, w))
    return x, y


def forgetting_ratio(layer, xa, ya, xb, yb) -> float:
    for _ in range(60):
        layer.hebb_update(xa[:192], ya[:192])
    before = F.mse_loss(layer(xa[192:]), ya[192:]).item()

    for _ in range(60):
        layer.hebb_update(xb[:192], yb[:192])
    after = F.mse_loss(layer(xa[192:]), ya[192:]).item()
    return (after - before) / max(before, 1e-8)


def run(seed: int):
    torch.manual_seed(seed)
    d, h, rank = 20, 8, 4
    xa, ya = make_clustered_task(seed, center_sign=1.0, d=d, h=h)
    xb, yb = make_clustered_task(seed + 999, center_sign=-1.0, d=d, h=h)

    base1 = nn.Linear(d, h)
    base2 = nn.Linear(d, h)
    base2.load_state_dict(base1.state_dict())

    single = HebbianLoRALayer.from_linear(
        base1, rank=rank, k=0.5, confirm_threshold=1, lr_A=0.003, lr_B=0.03
    )
    routed = RoutedHebbianLoRALayer.from_linear(
        base2,
        rank=rank,
        slots=4,
        k=0.5,
        novelty_threshold=0.15,
        lr_A=0.003,
        lr_B=0.03,
    )

    return forgetting_ratio(single, xa, ya, xb, yb), forgetting_ratio(routed, xa, ya, xb, yb), routed.active_slots


def main():
    seeds = list(range(10))
    results = [run(seed) for seed in seeds]
    single = [r[0] for r in results]
    routed = [r[1] for r in results]
    slots = [r[2] for r in results]
    print("Routed two-task synthetic sanity check")
    print(f"Single Hebbian adapter forgetting: {statistics.mean(single):.3f}")
    print(f"Routed Hebbian adapter forgetting: {statistics.mean(routed):.3f}")
    print(f"Mean active slots:                 {statistics.mean(slots):.2f}")
    print("Note: this is a smoke benchmark, not a research claim.")


if __name__ == "__main__":
    main()
