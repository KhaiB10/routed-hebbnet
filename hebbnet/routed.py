"""Task-free routed Hebbian LoRA adapters.

The routed adapter is the experimental novelty path for hebbnet. Instead of
forcing every online update through one low-rank adapter, it maintains a small
bank of Hebbian adapter slots. Each slot has:

* a routing key learned from the inputs assigned to that slot
* an A matrix updated by local Hebbian/Oja-style learning
* a B matrix updated by a local residual delta rule

At update time, the layer routes an input batch to the closest slot. If no slot
is close enough and capacity remains, a new slot is allocated. This gives the
model a task-free way to reduce interference by placing conflicting patterns in
different adapter subspaces.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RoutedHebbianLoRALayer(nn.Module):
    """A frozen linear layer plus a routed bank of Hebbian LoRA slots.

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        rank: Rank per adapter slot.
        slots: Maximum number of adapter slots.
        k: k-WTA sparsity over the rank dimension.
        novelty_threshold: Cosine distance threshold for allocating a new slot.
        lr_A: Local learning rate for A.
        lr_B: Local residual update rate for B.
        key_lr: Routing-key update rate.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        slots: int = 8,
        k: float = 0.5,
        novelty_threshold: float = 0.25,
        lr_A: float = 0.003,
        lr_B: float = 0.01,
        key_lr: float = 0.1,
        pretrained_weight: Optional[torch.Tensor] = None,
        pretrained_bias: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if slots <= 0:
            raise ValueError("slots must be positive")
        if not 0 < k <= 1:
            raise ValueError("k must be in (0, 1]")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.slots = int(slots)
        self.k = float(k)
        self.novelty_threshold = float(novelty_threshold)
        self.lr_A = float(lr_A)
        self.lr_B = float(lr_B)
        self.key_lr = float(key_lr)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank
        self.last_input: Optional[torch.Tensor] = None

        if pretrained_weight is None:
            weight = torch.randn(out_features, in_features) * (1.0 / math.sqrt(in_features))
        else:
            weight = pretrained_weight.detach().float().clone()
        self.register_buffer("pretrained_weight", weight)

        if pretrained_bias is None:
            self.register_buffer("pretrained_bias", None)
        else:
            self.register_buffer("pretrained_bias", pretrained_bias.detach().float().clone())

        A = torch.randn(slots, rank, in_features) * 0.01
        A = F.normalize(A, p=2, dim=2)
        self.register_buffer("lora_A", A)

        self.lora_B = nn.Parameter(torch.zeros(slots, out_features, rank))
        nn.init.normal_(self.lora_B, std=0.01)

        self.register_buffer("keys", torch.zeros(slots, in_features))
        self.register_buffer("slot_active", torch.zeros(slots, dtype=torch.bool))
        self.register_buffer("slot_counts", torch.zeros(slots, dtype=torch.long))
        self.register_buffer("last_routes", torch.empty(0, dtype=torch.long))

    @classmethod
    def from_linear(
        cls, linear: nn.Linear, rank: int = 4, slots: int = 8, **kwargs
    ) -> "RoutedHebbianLoRALayer":
        return cls(
            linear.in_features,
            linear.out_features,
            rank=rank,
            slots=slots,
            pretrained_weight=linear.weight.data,
            pretrained_bias=linear.bias.data if linear.bias is not None else None,
            **kwargs,
        )

    def _flatten_batch(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"Expected last dimension {self.in_features}, got {x.shape[-1]}")
        return x.reshape(-1, self.in_features).detach().float()

    def _k_wta(self, z: torch.Tensor) -> torch.Tensor:
        winners = max(1, int(round(self.k * z.shape[-1])))
        topk = torch.topk(z.abs(), winners, dim=-1).values
        threshold = topk[..., -1:]
        return z * (z.abs() >= threshold).to(z.dtype)

    def _route(self, x2: torch.Tensor) -> torch.Tensor:
        if not self.slot_active.any():
            return torch.zeros(x2.shape[0], dtype=torch.long, device=x2.device)

        q = F.normalize(x2, p=2, dim=1)
        active_idx = torch.where(self.slot_active)[0].to(x2.device)
        active_keys = F.normalize(self.keys[active_idx].to(x2.device), p=2, dim=1)
        sims = q @ active_keys.T
        best_local = sims.argmax(dim=1)
        return active_idx[best_local]

    @torch.no_grad()
    def _maybe_allocate(self, x2: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
        """Allocate at most one new slot per update batch.

        Per-sample allocation is too eager for mini-batches and burns capacity.
        A batch centroid is a better proxy for the current context/task.
        """

        centroid = F.normalize(x2.mean(0), p=2, dim=0).cpu()
        routes = routes.clone()

        if not self.slot_active.any():
            self.slot_active[0] = True
            self.keys[0] = centroid
            return torch.zeros_like(routes)

        active_idx = torch.where(self.slot_active)[0]
        active_keys = F.normalize(self.keys[active_idx], p=2, dim=1)
        sims = active_keys @ centroid
        best_pos = int(sims.argmax().item())
        best_sim = float(sims[best_pos].item())

        is_novel = (1.0 - best_sim) > self.novelty_threshold
        if is_novel and (~self.slot_active).any():
            new_slot = int(torch.where(~self.slot_active)[0][0].item())
            self.slot_active[new_slot] = True
            self.keys[new_slot] = centroid
            return torch.full_like(routes, new_slot)

        return routes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_input = x.detach()
        original_shape = x.shape[:-1]
        x2 = self._flatten_batch(x)

        base = F.linear(x2, self.pretrained_weight, self.pretrained_bias)
        routes = self._route(x2)
        self.last_routes = routes.detach().cpu()

        out = base.clone()
        for slot in torch.unique(routes).tolist():
            mask = routes == slot
            A = self.lora_A[slot]
            B = self.lora_B[slot]
            adapter = F.linear(F.linear(x2[mask], A), B) * self.scaling
            out[mask] = out[mask] + adapter
        return out.reshape(*original_shape, self.out_features)

    @torch.no_grad()
    def hebb_update(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> None:
        """Update routed slots from layer inputs and optional desired outputs."""

        x2 = self._flatten_batch(x)
        routes = self._route(x2)
        routes = self._maybe_allocate(x2, routes)
        self.last_routes = routes.detach().cpu()

        y = None
        if target is not None:
            y = target.detach().float().reshape(-1, self.out_features)
            if y.shape[0] == 1 and x2.shape[0] > 1:
                y = y.expand(x2.shape[0], -1)
            if y.shape[0] != x2.shape[0]:
                raise ValueError("target batch size must match input batch size")

        for slot in torch.unique(routes).tolist():
            mask = routes == slot
            xs = x2[mask]
            if xs.numel() == 0:
                continue

            z = self._k_wta(F.linear(xs, self.lora_A[slot]))
            recon = F.linear(z, self.lora_A[slot].t())
            dA = torch.einsum("br,bi->ri", z, xs - recon) / max(1, xs.shape[0])
            self.lora_A[slot] += self.lr_A * dA - 0.0003 * self.lora_A[slot]
            self.lora_A[slot] = F.normalize(self.lora_A[slot], p=2, dim=1)

            if y is not None:
                ys = y[mask]
                base = F.linear(xs, self.pretrained_weight, self.pretrained_bias)
                desired_adapter = (ys - base) / self.scaling
                z_new = F.linear(xs, self.lora_A[slot])
                adapter_pred = F.linear(z_new, self.lora_B[slot])
                err = adapter_pred - desired_adapter
                dB = torch.einsum("bo,br->or", err, z_new) / max(1, xs.shape[0])
                self.lora_B.data[slot] -= self.lr_B * dB

            key = F.normalize(xs.mean(0), p=2, dim=0).cpu()
            self.keys[slot] = F.normalize(
                (1.0 - self.key_lr) * self.keys[slot] + self.key_lr * key,
                p=2,
                dim=0,
            )
            self.slot_counts[slot] += int(mask.sum().item())

    @property
    def active_slots(self) -> int:
        return int(self.slot_active.sum().item())

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, slots={self.slots}, active={self.active_slots}"
        )


def patch_model_routed(
    model: nn.Module,
    rank: int = 4,
    slots: int = 8,
    target_modules: Optional[list[str]] = None,
    k: float = 0.5,
    novelty_threshold: float = 0.25,
    lr_A: float = 0.003,
    lr_B: float = 0.01,
    verbose: bool = True,
) -> nn.Module:
    """Replace matching ``nn.Linear`` layers with routed Hebbian adapters."""

    def should_patch(full_name: str) -> bool:
        return target_modules is None or any(token in full_name for token in target_modules)

    def patch(module: nn.Module, prefix: str = "") -> int:
        count = 0
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and should_patch(full):
                new_layer = RoutedHebbianLoRALayer.from_linear(
                    child,
                    rank=rank,
                    slots=slots,
                    k=k,
                    novelty_threshold=novelty_threshold,
                    lr_A=lr_A,
                    lr_B=lr_B,
                )
                setattr(module, name, new_layer)
                count += 1
                if verbose:
                    print(f"routed patched {full}: {child.in_features}->{child.out_features}")
            else:
                count += patch(child, full)
        return count

    patched = patch(model)
    if verbose:
        print(f"hebbnet routed patched {patched} nn.Linear layer(s)")
    return model
