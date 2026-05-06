import torch
import torch.nn as nn
import torch.nn.functional as F

from hebbnet import RoutedHebbianLoRALayer, patch_model_routed


def test_forward_output_shape():
    layer = RoutedHebbianLoRALayer(16, 7, rank=3, slots=4)
    y = layer(torch.randn(5, 16))
    assert y.shape == (5, 7)


def test_from_linear_copies_base_weights():
    linear = nn.Linear(12, 6)
    layer = RoutedHebbianLoRALayer.from_linear(linear, rank=3, slots=4)
    assert torch.allclose(layer.pretrained_weight, linear.weight.data)
    assert torch.allclose(layer.pretrained_bias, linear.bias.data)


def test_novel_inputs_allocate_multiple_slots():
    layer = RoutedHebbianLoRALayer(
        8, 4, rank=2, slots=3, novelty_threshold=0.1, lr_B=0.05
    )
    a = F.normalize(torch.ones(4, 8), dim=1)
    b = F.normalize(-torch.ones(4, 8), dim=1)
    layer.hebb_update(a, torch.randn(4, 4))
    assert layer.active_slots >= 1
    layer.hebb_update(b, torch.randn(4, 4))
    assert layer.active_slots >= 2


def test_familiar_inputs_reuse_slot():
    layer = RoutedHebbianLoRALayer(8, 4, rank=2, slots=3, novelty_threshold=0.5)
    a = F.normalize(torch.ones(4, 8), dim=1)
    layer.hebb_update(a, torch.randn(4, 4))
    slots_after_first = layer.active_slots
    layer.hebb_update(a + torch.randn_like(a) * 0.01, torch.randn(4, 4))
    assert layer.active_slots == slots_after_first


def test_target_update_reduces_loss_for_single_slot():
    torch.manual_seed(0)
    layer = RoutedHebbianLoRALayer(
        10, 3, rank=4, slots=2, novelty_threshold=1.0, lr_B=0.05
    )
    x = torch.randn(32, 10)
    target = torch.randn(32, 3)
    before = F.mse_loss(layer(x), target).item()
    for _ in range(80):
        layer.hebb_update(x, target)
    after = F.mse_loss(layer(x), target).item()
    assert after < before


def test_base_weights_do_not_change():
    linear = nn.Linear(10, 3)
    layer = RoutedHebbianLoRALayer.from_linear(linear, rank=4, slots=2)
    before = layer.pretrained_weight.clone()
    layer.hebb_update(torch.randn(8, 10), torch.randn(8, 3))
    assert torch.allclose(layer.pretrained_weight, before)


def test_patch_model_routed_replaces_linear_layers():
    model = nn.Sequential(nn.Linear(8, 12), nn.ReLU(), nn.Linear(12, 3))
    patched = patch_model_routed(model, rank=2, slots=3, verbose=False)
    routed = [m for m in patched.modules() if isinstance(m, RoutedHebbianLoRALayer)]
    assert len(routed) == 2
