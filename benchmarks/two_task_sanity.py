"""Two-task sanity benchmark for HebbianLoRALayer.

This is not a publication-grade continual-learning benchmark. It is a small,
fast check that compares a frozen base + local Hebbian adapter against a simple
gradient-trained low-rank adapter on two synthetic regression tasks.

Run:
    python benchmarks/two_task_sanity.py
"""

from __future__ import annotations

import statistics

import torch
import torch.nn as nn
import torch.nn.functional as F

from hebbnet import HebbianLoRALayer


def make_task(seed: int, n: int = 256, d: int = 20, h: int = 10):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    w = torch.randn(h, d, generator=gen) * 0.25
    y = torch.tanh(F.linear(x, w))
    return x, y


def train_hebb(seed: int) -> float:
    torch.manual_seed(seed)
    d, h, rank = 20, 10, 6
    xa, ya = make_task(seed, d=d, h=h)
    xb, yb = make_task(seed + 10_000, d=d, h=h)

    base = nn.Linear(d, h)
    layer = HebbianLoRALayer.from_linear(
        base, rank=rank, k=0.5, confirm_threshold=1, lr_A=0.003, lr_B=0.03
    )

    for _ in range(80):
        layer.hebb_update(xa[:192], ya[:192])
    before = F.mse_loss(layer(xa[192:]), ya[192:]).item()

    for _ in range(80):
        layer.hebb_update(xb[:192], yb[:192])
    after = F.mse_loss(layer(xa[192:]), ya[192:]).item()

    return (after - before) / max(before, 1e-8)


def train_adapter_gd(seed: int) -> float:
    torch.manual_seed(seed)
    d, h, rank = 20, 10, 6
    xa, ya = make_task(seed, d=d, h=h)
    xb, yb = make_task(seed + 10_000, d=d, h=h)

    base = nn.Linear(d, h)
    for p in base.parameters():
        p.requires_grad_(False)

    A = nn.Parameter(torch.randn(rank, d) * 0.01)
    B = nn.Parameter(torch.randn(h, rank) * 0.01)
    opt = torch.optim.SGD([A, B], lr=0.08)

    def pred(x):
        return base(x) + F.linear(F.linear(x, A), B)

    for _ in range(80):
        opt.zero_grad()
        loss = F.mse_loss(pred(xa[:192]), ya[:192])
        loss.backward()
        opt.step()
    before = F.mse_loss(pred(xa[192:]), ya[192:]).item()

    for _ in range(80):
        opt.zero_grad()
        loss = F.mse_loss(pred(xb[:192]), yb[:192])
        loss.backward()
        opt.step()
    after = F.mse_loss(pred(xa[192:]), ya[192:]).item()

    return (after - before) / max(before, 1e-8)


def main():
    seeds = list(range(10))
    hebb = [train_hebb(seed) for seed in seeds]
    gd = [train_adapter_gd(seed) for seed in seeds]
    print("Two-task synthetic sanity check")
    print(f"Hebbian adapter mean relative forgetting: {statistics.mean(hebb):.3f}")
    print(f"GD adapter mean relative forgetting:       {statistics.mean(gd):.3f}")
    print("Note: this is a smoke benchmark, not a research claim.")


if __name__ == "__main__":
    main()
