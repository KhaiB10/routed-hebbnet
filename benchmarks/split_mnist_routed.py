"""Split-MNIST benchmark scaffold for routed Hebbian adapters.

This script requires torchvision:

    pip install -e ".[vision]"
    python benchmarks/split_mnist_routed.py --quick

It is intentionally simple and CPU-friendly. Treat results as an experimental
baseline, not as a claim of state-of-the-art performance.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torchvision import datasets, transforms
except Exception as exc:  # pragma: no cover - optional dependency
    raise SystemExit(
        "split_mnist_routed.py requires torchvision. Install with: pip install -e '.[vision]'"
    ) from exc

from hebbnet import RoutedHebbianLoRALayer


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def patch_final_layer(model: MLP, rank: int, slots: int):
    model.fc2 = RoutedHebbianLoRALayer.from_linear(
        model.fc2, rank=rank, slots=slots, novelty_threshold=0.20, lr_B=0.05
    )
    return model


def load_mnist(root: str):
    transform = transforms.ToTensor()
    train = datasets.MNIST(root=root, train=True, download=True, transform=transform)
    test = datasets.MNIST(root=root, train=False, download=True, transform=transform)
    return train, test


def subset_by_digits(dataset, digits, limit):
    xs, ys = [], []
    for x, y in dataset:
        if int(y) in digits:
            xs.append(x)
            ys.append(int(y))
            if len(xs) >= limit:
                break
    return torch.stack(xs), torch.tensor(ys)


def update_final(model, x, y):
    with torch.no_grad():
        h = F.relu(model.fc1(x.view(x.shape[0], -1)))
        logits = model.fc2(h)
        target = logits.clone()
        target[torch.arange(y.shape[0]), y] = logits.max(dim=1).values + 1.0
        model.fc2.hebb_update(h, target)


def accuracy(model, x, y):
    with torch.no_grad():
        pred = model(x).argmax(dim=1)
        return (pred == y).float().mean().item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="./data")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--slots", type=int, default=5)
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.quick:
        args.limit = 200

    train, test = load_mnist(args.root)
    model = patch_final_layer(MLP(), rank=args.rank, slots=args.slots)

    tasks = [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
    seen = []
    print("Split-MNIST routed final-layer correction benchmark")
    for task_idx, digits in enumerate(tasks):
        x_train, y_train = subset_by_digits(train, digits, args.limit)
        update_final(model, x_train, y_train)
        seen.extend(digits)

        x_test, y_test = subset_by_digits(test, seen, args.limit)
        acc = accuracy(model, x_test, y_test)
        print(
            f"after task {task_idx + 1} digits={digits} "
            f"seen_acc={acc:.3f} active_slots={model.fc2.active_slots}"
        )

    print("Note: this is an untrained-backbone smoke benchmark. Use stronger baselines before making claims.")


if __name__ == "__main__":
    main()
