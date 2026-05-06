import os
import tempfile

import torch
import torch.nn as nn
import torch.nn.functional as F

import hebbnet
from hebbnet import AgentMemory, HebbianLoRALayer, adapt, patch_lora


class TestHebbianLoRALayer:
    def test_forward_output_shape(self):
        layer = HebbianLoRALayer(64, 32, rank=4)
        out = layer(torch.randn(8, 64))
        assert out.shape == (8, 32)

    def test_from_linear_copies_weights(self):
        linear = nn.Linear(64, 32)
        layer = HebbianLoRALayer.from_linear(linear, rank=4)
        assert torch.allclose(layer.pretrained_weight, linear.weight.data)
        assert torch.allclose(layer.pretrained_bias, linear.bias.data)

    def test_pretrained_weights_frozen_after_update(self):
        linear = nn.Linear(32, 16)
        layer = HebbianLoRALayer.from_linear(linear, rank=4, confirm_threshold=1)
        before = layer.pretrained_weight.clone()
        layer.hebb_update(torch.randn(4, 32), torch.randn(4, 16))
        assert torch.allclose(layer.pretrained_weight, before)

    def test_lora_A_is_buffer_not_parameter(self):
        layer = HebbianLoRALayer(32, 16, rank=4)
        names = [name for name, _ in layer.named_parameters()]
        assert "lora_A" not in names
        assert "lora_B" in names

    def test_hebb_update_changes_A(self):
        layer = HebbianLoRALayer(32, 16, rank=4, confirm_threshold=1)
        before = layer.lora_A.clone()
        for _ in range(3):
            layer.hebb_update(torch.randn(8, 32))
        assert not torch.allclose(layer.lora_A, before)

    def test_backward_does_not_give_A_grad(self):
        layer = HebbianLoRALayer(32, 16, rank=4)
        loss = layer(torch.randn(4, 32)).sum()
        loss.backward()
        assert layer.lora_A.grad is None
        assert layer.lora_B.grad is not None

    def test_target_update_reduces_loss(self):
        torch.manual_seed(0)
        layer = HebbianLoRALayer(12, 5, rank=4, confirm_threshold=1, lr_B=0.05)
        x = torch.randn(32, 12)
        target = torch.randn(32, 5)
        before = F.mse_loss(layer(x), target).item()
        for _ in range(80):
            layer.hebb_update(x, target)
        after = F.mse_loss(layer(x), target).item()
        assert after < before


class TestAdapt:
    def _simple_model(self):
        return nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))

    def test_adapt_returns_wrapper(self):
        model = adapt(self._simple_model(), rank=4)
        assert isinstance(model, hebbnet.AdaptedModel)
        assert len(model.lora_layers) == 2

    def test_forward_shape_unchanged(self):
        model = adapt(self._simple_model(), rank=4)
        assert model(torch.randn(4, 32)).shape == (4, 10)

    def test_remember_runs_and_uses_cached_layer_inputs(self):
        model = adapt(self._simple_model(), rank=4)
        x = torch.randn(2, 32)
        model.remember(x, label=3)
        assert model.lora_layers[0][1].last_input.shape[-1] == 32
        assert model.lora_layers[1][1].last_input.shape[-1] == 64

    def test_patch_lora_alias(self):
        model = self._simple_model()
        patched = patch_lora(model, rank=2, verbose=False)
        assert any(isinstance(m, HebbianLoRALayer) for m in patched.modules())

    def test_save_load_adapter_identical_base(self):
        torch.manual_seed(0)
        base = self._simple_model()
        model1 = adapt(base, rank=4)
        x = torch.randn(4, 32)
        for _ in range(5):
            model1.remember(x, label=2)

        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            model1.save_adapter(path)
            import copy

            torch.manual_seed(0)
            base2 = copy.deepcopy(base)
            model2 = adapt(base2, rank=4)
            model2.load_adapter(path)
            assert model1(x).shape == model2(x).shape
        finally:
            os.unlink(path)


class TestAgentMemory:
    def test_first_experience_stored(self):
        mem = AgentMemory(dim=32)
        assert mem.experience(torch.randn(32)) is True
        assert mem.stats["episodic_stored"] == 1

    def test_duplicate_not_stored(self):
        mem = AgentMemory(dim=32, novelty_threshold=0.05)
        e = torch.randn(32)
        mem.experience(e)
        mem.experience(e.clone())
        assert mem.stats["episodic_stored"] == 1

    def test_recall_shape_and_norm(self):
        mem = AgentMemory(dim=64)
        for _ in range(10):
            mem.experience(torch.randn(64))
        result = mem.recall(torch.randn(64))
        assert result.shape == (64,)
        assert abs(result.norm().item() - 1.0) < 1e-4

    def test_list_input_and_metadata(self):
        mem = AgentMemory(dim=4)
        emb = [0.1, 0.2, 0.3, 0.4]
        mem.experience(emb, metadata={"text": "hello"})
        results = mem.recall_with_metadata(emb, top_k=1)
        assert results[0]["text"] == "hello"

    def test_sleep_and_clear(self):
        mem = AgentMemory(dim=16)
        for _ in range(12):
            mem.experience(torch.randn(16))
        assert isinstance(mem.sleep(), int)
        mem.clear_working()
        assert mem._working.sum().item() == 0

    def test_save_load(self):
        mem = AgentMemory(dim=16)
        for i in range(5):
            mem.experience(torch.randn(16), metadata={"idx": i})
        with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
            path = f.name
        try:
            mem.save(path)
            mem2 = AgentMemory.load(path)
            assert mem2.dim == mem.dim
            assert mem2.stats["episodic_stored"] == mem.stats["episodic_stored"]
            assert mem2.n_experiences == mem.n_experiences
        finally:
            os.unlink(path)

    def test_recall_finds_relevant_topic(self):
        torch.manual_seed(42)
        mem = AgentMemory(dim=64)
        topics = [F.normalize(torch.randn(64), dim=0) for _ in range(3)]
        for i in range(30):
            mem.experience(topics[i % 3] + torch.randn(64) * 0.05)
        query = topics[0] + torch.randn(64) * 0.05
        recalled = mem.recall(query, blend=0.0)
        sims = [F.cosine_similarity(recalled, t, dim=0).item() for t in topics]
        assert sims[0] == max(sims)

    def test_repr(self):
        assert "AgentMemory" in repr(AgentMemory(dim=64))
