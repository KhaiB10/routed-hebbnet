"""Hebbian low-rank adapters for PyTorch.

This module is intentionally conservative: it patches only ``nn.Linear`` layers,
keeps copied base weights frozen, and routes online updates into a small adapter.
It is experimental and does not guarantee zero forgetting.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class HebbianLoRALayer(nn.Module):
    """Low-rank adapter with a Hebbian/Oja-style update for the A matrix.

    The layer computes:

    ``linear(x, frozen_weight, frozen_bias) + scaling * linear(linear(x, A), B)``

    ``A`` is a registered buffer updated without autograd. ``B`` is a parameter so
    users may optionally train it with an optimizer, but ``hebb_update`` also
    supports a local delta-rule update for ``B`` when a target is provided.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 4,
        k: float = 0.5,
        lr_A: float = 0.003,
        lr_B: float = 0.01,
        tag_lifetime: int = 10,
        confirm_threshold: int = 2,
        pretrained_weight: Optional[torch.Tensor] = None,
        pretrained_bias: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        if not 0 < k <= 1:
            raise ValueError("k must be in (0, 1]")

        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.k = float(k)
        self.lr_A = float(lr_A)
        self.lr_B = float(lr_B)
        self.tag_lifetime = int(tag_lifetime)
        self.confirm_threshold = int(confirm_threshold)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / self.rank
        self._update_count = 0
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

        A = torch.randn(rank, in_features) * 0.01
        A = F.normalize(A, p=2, dim=1)
        self.register_buffer("lora_A", A)

        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        nn.init.normal_(self.lora_B, std=0.01)

        self.register_buffer("_tag_sum", torch.zeros(rank, in_features))
        self.register_buffer("_tag_count", torch.zeros(rank, in_features))
        self.register_buffer("_tag_age", torch.zeros(rank, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_input = x.detach()
        base = F.linear(x, self.pretrained_weight, self.pretrained_bias)
        adapter = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base + adapter

    def _flatten_batch(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(
                f"Expected last dimension {self.in_features}, got {x.shape[-1]}"
            )
        return x.reshape(-1, self.in_features).detach().float()

    def _k_wta(self, z: torch.Tensor) -> torch.Tensor:
        winners = max(1, int(round(self.k * z.shape[-1])))
        topk = torch.topk(z.abs(), winners, dim=-1).values
        threshold = topk[..., -1:]
        return z * (z.abs() >= threshold).to(z.dtype)

    @torch.no_grad()
    def hebb_update(self, x: torch.Tensor, target: Optional[torch.Tensor] = None) -> None:
        """Update adapter state from layer-input activations.

        Args:
            x: Layer input activations with final dimension ``in_features``.
            target: Optional desired *total layer output*. When provided, ``B`` is
                updated to reduce the residual error after the frozen base output.
        """

        x2 = self._flatten_batch(x)

        z = self._k_wta(F.linear(x2, self.lora_A))
        recon = F.linear(z, self.lora_A.t())
        dA = torch.einsum("br,bi->ri", z, x2 - recon) / max(1, x2.shape[0])
        dA = self.lr_A * dA - 0.0003 * self.lora_A

        active = dA.abs() > 1e-8
        self._tag_sum[active] += dA[active]
        self._tag_count[active] += 1
        self._tag_age[active] += 1
        self._tag_age[~active] += 1

        commit = self._tag_count >= self.confirm_threshold
        expire = self._tag_age >= self.tag_lifetime

        if commit.any():
            self.lora_A[commit] += self._tag_sum[commit] / self.confirm_threshold

        reset = commit | expire
        self._tag_sum[reset] = 0
        self._tag_count[reset] = 0
        self._tag_age[reset] = 0

        self.lora_A.copy_(F.normalize(self.lora_A, p=2, dim=1))

        if target is not None:
            y = target.detach().float().reshape(-1, self.out_features)
            if y.shape[0] != x2.shape[0]:
                if y.shape[0] == 1:
                    y = y.expand(x2.shape[0], -1)
                else:
                    raise ValueError("target batch size must match x batch size")
            base = F.linear(x2, self.pretrained_weight, self.pretrained_bias)
            desired_adapter = (y - base) / self.scaling
            z_new = F.linear(x2, self.lora_A)
            adapter_pred = F.linear(z_new, self.lora_B)
            err = adapter_pred - desired_adapter
            dB = torch.einsum("bo,br->or", err, z_new) / max(1, x2.shape[0])
            self.lora_B.data -= self.lr_B * dB

        self._update_count += 1

    @classmethod
    def from_linear(cls, linear: nn.Linear, rank: int = 4, **kwargs) -> "HebbianLoRALayer":
        return cls(
            linear.in_features,
            linear.out_features,
            rank=rank,
            pretrained_weight=linear.weight.data,
            pretrained_bias=linear.bias.data if linear.bias is not None else None,
            **kwargs,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, k={self.k}"
        )


def _should_patch(full_name: str, target_modules: Optional[List[str]]) -> bool:
    return target_modules is None or any(token in full_name for token in target_modules)


def patch_model(
    model: nn.Module,
    rank: int = 4,
    target_modules: Optional[List[str]] = None,
    k: float = 0.5,
    lr_A: float = 0.003,
    lr_B: float = 0.01,
    verbose: bool = True,
) -> nn.Module:
    """Replace matching ``nn.Linear`` children in-place with ``HebbianLoRALayer``."""

    def _patch(module: nn.Module, prefix: str = "") -> int:
        patched = 0
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and _should_patch(full, target_modules):
                new_layer = HebbianLoRALayer.from_linear(
                    child, rank=rank, k=k, lr_A=lr_A, lr_B=lr_B
                )
                setattr(module, name, new_layer)
                patched += 1
                if verbose:
                    print(f"patched {full}: {child.in_features}->{child.out_features}")
            else:
                patched += _patch(child, full)
        return patched

    count = _patch(model)
    if verbose:
        print(f"hebbnet patched {count} nn.Linear layer(s)")
    return model


class AdaptedModel(nn.Module):
    """Model wrapper returned by :func:`adapt`.

    ``remember`` runs a forward pass, uses each adapted layer's cached input for
    local updates, and applies classification feedback to the final adapted layer.
    """

    def __init__(self, model: nn.Module, lora_layers: List[Tuple[str, HebbianLoRALayer]]):
        super().__init__()
        self.model = model
        self._lora_layers = lora_layers

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    @property
    def lora_layers(self) -> List[Tuple[str, HebbianLoRALayer]]:
        return list(self._lora_layers)

    @torch.no_grad()
    def remember(
        self,
        x: torch.Tensor,
        label: Optional[int] = None,
        target: Optional[torch.Tensor] = None,
        margin: float = 1.0,
    ) -> None:
        """Apply an online correction.

        For unsupervised use, omit ``label`` and ``target``. For classification,
        pass ``label`` and the wrapper will update the final adapted layer toward
        logits where the correct class is above the current maximum by ``margin``.
        """

        output = self.model(x)
        final_target = target

        if label is not None:
            if output.ndim < 2:
                raise ValueError("label corrections require batched class logits")
            final_target = output.detach().clone().reshape(-1, output.shape[-1])
            labels = torch.full(
                (final_target.shape[0],),
                int(label),
                dtype=torch.long,
                device=final_target.device,
            )
            max_vals = final_target.max(dim=-1).values + margin
            final_target[torch.arange(final_target.shape[0]), labels] = max_vals

        for idx, (_, layer) in enumerate(self._lora_layers):
            if layer.last_input is None:
                continue
            layer_target = final_target if idx == len(self._lora_layers) - 1 else None
            if layer_target is not None and layer_target.shape[-1] != layer.out_features:
                layer_target = None
            layer.hebb_update(layer.last_input, layer_target)

    def lora_parameters(self) -> Iterable[nn.Parameter]:
        for _, layer in self._lora_layers:
            yield layer.lora_B

    def save_adapter(self, path: str) -> None:
        state: Dict[str, Dict[str, torch.Tensor]] = {}
        for name, layer in self._lora_layers:
            state[name] = {
                "lora_A": layer.lora_A.detach().cpu(),
                "lora_B": layer.lora_B.detach().cpu(),
            }
        torch.save(state, path)

    def load_adapter(self, path: str) -> None:
        state = torch.load(path, map_location="cpu")
        layers = dict(self._lora_layers)
        for name, weights in state.items():
            if name not in layers:
                continue
            layers[name].lora_A.copy_(weights["lora_A"])
            layers[name].lora_B.data.copy_(weights["lora_B"])


def adapt(
    model: nn.Module,
    rank: int = 4,
    target_modules: Optional[List[str]] = None,
    k: float = 0.5,
    lr_A: float = 0.003,
    lr_B: float = 0.01,
    verbose: bool = False,
) -> AdaptedModel:
    """Patch a model with Hebbian adapters and return an ``AdaptedModel``."""

    lora_layers: List[Tuple[str, HebbianLoRALayer]] = []

    def _patch(module: nn.Module, prefix: str = "") -> None:
        for name, child in list(module.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear) and _should_patch(full, target_modules):
                new_layer = HebbianLoRALayer.from_linear(
                    child, rank=rank, k=k, lr_A=lr_A, lr_B=lr_B
                )
                setattr(module, name, new_layer)
                lora_layers.append((full, new_layer))
                if verbose:
                    print(f"adapted {full}")
            else:
                _patch(child, full)

    _patch(model)
    return AdaptedModel(model, lora_layers)
