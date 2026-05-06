# hebbnet

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.13%2B-EE4C2C.svg)](https://pytorch.org)
[![Status](https://img.shields.io/badge/status-alpha-orange.svg)](#limitations)

Experimental task-free routed Hebbian adapters and local memory tools for PyTorch.

`hebbnet` explores a simple question:

> What if a model could store new corrections in sparse adapter memory slots instead of overwriting the same weights every time?

The main experiment is `RoutedHebbianLoRALayer`: a LoRA-style adapter bank that learns routing keys, sends familiar inputs back to existing slots, and allocates new slots for novel input contexts. The goal is to reduce interference without task IDs, replay buffers, or base-weight updates.

This is alpha research software. It is designed for experiments, critique, and replication. It does not claim to solve catastrophic forgetting.

## Quickstart in 60 seconds

```bash
git clone https://github.com/KhaiB10/routed-hebbnet
cd hebbnet
pip install -e ".[dev]"
pytest -q
python benchmarks/ablations.py --seeds 5
```

Expected smoke-test output should look roughly like:

```text
27 passed

Synthetic ablation results
single   forgetting=  20-25   slots=1.00
routed   forgetting=   0.000  slots=2.00
random   forgetting=  10-15   slots=~1.4
task_id  forgetting=   0.000  slots=2.00
```

This benchmark is intentionally easy. It shows the routing mechanism works on separable synthetic task clusters, not that the method wins on real continual-learning benchmarks.

## The core idea

```text
input
  |
  v
frozen base Linear layer --------------------------+
  |                                                |
  |                                                v
  +--> novelty router --> slot 0: low-rank adapter +
                    |--> slot 1: low-rank adapter +--> output
                    |--> slot 2: low-rank adapter +
                    +--> ...                      |
                                                     |
new context -> allocate an unused slot              |
known context -> reuse closest slot                 |
```

One adapter can still interfere with itself. A routed adapter bank gives new contexts a place to go.

See `docs/ARCHITECTURE.md` for a deeper explanation of the routed adapter design.
See `docs/PLAIN_ENGLISH.md` if you want the friendly version with analogies, jokes, and less math fog.

## Plain-English version

Imagine your model is a skilled machinist.

You do not want to retrain the whole machinist every time they make one bad cut. You want to hand them a small notebook: “When the part looks like this, adjust like that.” `hebbnet` is that notebook.

- `adapt()` wraps a model and gives it a correction notebook.
- `HebbianLoRALayer` is one small notebook page attached to a layer.
- `RoutedHebbianLoRALayer` is a notebook with tabs, so different kinds of mistakes go to different pages instead of smearing all corrections together.
- `AgentMemory` is the drawer where your local AI assistant keeps useful memories between sessions.

The project is not saying the machinist has become a philosopher. It is saying: maybe small, organized correction notes are better than rewriting the whole training manual every time.

## Tools included

### `adapt()` for correction-style updates

```python
import torch
import torch.nn as nn
from hebbnet import adapt

model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
model = adapt(model, rank=4)

x = torch.randn(1, 32)
prediction = model(x)

# Correct a classification mistake without updating base weights.
model.remember(x, label=3)

model.save_adapter("corrections.pt")
```

### `HebbianLoRALayer` for local adapter experiments

```python
from hebbnet import HebbianLoRALayer

layer = HebbianLoRALayer(128, 64, rank=8)
out = layer(x)
layer.hebb_update(x, target=desired_output)
```

The low-rank `A` matrix is updated with a k-WTA/Oja-style local rule. The `B` matrix can be updated by a local delta rule when a target is provided, or trained with an optimizer if you want hybrid behavior.

### `RoutedHebbianLoRALayer` for task-free interference reduction

```python
from hebbnet import RoutedHebbianLoRALayer

layer = RoutedHebbianLoRALayer(128, 64, rank=8, slots=16)
layer.hebb_update(x_task_a, target_a)
layer.hebb_update(x_task_b, target_b)

print(layer.active_slots)
```

This experimental layer keeps a small bank of Hebbian adapter slots. Each slot learns a routing key. Novel inputs can allocate unused slots, while familiar inputs route back to the closest existing slot. The goal is to reduce interference without requiring task IDs.

You can also patch every linear layer in a model:

```python
from hebbnet import patch_model_routed

model = patch_model_routed(model, rank=4, slots=8)
```

### `AgentMemory` for local AI memory

```python
from hebbnet import AgentMemory

memory = AgentMemory(dim=512)
memory.experience(embedding, metadata={"text": "user asked about Python lists"})
context_embedding = memory.recall(query_embedding)
matches = memory.recall_with_metadata(query_embedding, top_k=3)

memory.sleep()
memory.save("agent_memory.pt")
memory = AgentMemory.load("agent_memory.pt")
```

`AgentMemory` stores normalized embeddings, filters near-duplicates, supports metadata recall, and includes simple consolidation. It is not a replacement for a production vector database; it is a lightweight local memory primitive for experiments and small agents.

## Why this approach can help

Standard fine-tuning updates many parameters through gradient descent, which can interfere with earlier behavior. `hebbnet` keeps the base model frozen and routes updates into sparse low-rank adapters. k-WTA sparsity means different examples can activate different adapter subspaces, reducing direct interference in supported cases.

This is a practical engineering approximation inspired by Hebbian learning, Oja's rule, synaptic tagging, Hopfield memory, and hippocampal-neocortical memory theories. It is not a claim that biological memory has been fully reproduced.

## Limitations

- Only `nn.Linear` layers are patched.
- Some transformer implementations use custom projection layers that are not `nn.Linear`.
- `remember(label=...)` currently targets the last patched layer in classification-style models.
- Continual-learning quality depends on data, task order, rank, sparsity, and target construction.
- Benchmarks in this repo are sanity checks until full published baselines are added.
- There is no CUDA kernel or PEFT integration yet.
- Routed slots help most when contexts are separable in activation/input space.

## Local smoke test

```bash
python scripts/smoke_test.py
```

This runs imports, tests, examples, and the main synthetic ablation.

## Benchmarks

```bash
python benchmarks/two_task_sanity.py
python benchmarks/routed_two_task_sanity.py
python benchmarks/ablations.py
python benchmarks/threshold_sweep.py
```

This benchmark is a smoke test, not a research claim. It exists to make early changes measurable while stronger baselines are added.

For optional MNIST experiments:

```bash
pip install -e ".[vision]"
python benchmarks/split_mnist_routed.py --quick
```

See `docs/BENCHMARKS.md` for details.
See `docs/CLAIMS.md` for what the current evidence does and does not support.

## What would make this useful

This project becomes valuable if other people can prove where it works and where it breaks. The highest-impact contributions are:

- EWC, SI, replay, and PEFT LoRA baselines.
- Better Split-MNIST and Split-CIFAR benchmarks.
- Small transformer experiments.
- Failure cases where novelty routing chooses bad slots.
- Better routing strategies, adapter merging, or slot compression.

## Roadmap

- Split-MNIST benchmark against EWC, SI, replay, and standard LoRA.
- PEFT/HuggingFace adapter integration.
- Better task-aware routing and adapter merging.
- Metadata-first `AgentMemory` examples for Ollama/local agents.
- Optional approximate nearest-neighbor retrieval for larger memory stores.

## Contributing

The most useful contributions are failed replications, stronger baselines, and clearer benchmarks. See `CONTRIBUTING.md`.

## Citation

```bibtex
@software{hebbnet2026,
  author = {Khai B.},
  title = {hebbnet: Experimental Hebbian Adapters and Local Memory for PyTorch},
  year = {2026},
  url = {https://github.com/KhaiB10/routed-hebbnet},
  note = {Alpha software for sparse Hebbian adapters, correction-style updates, and local agent memory}
}
```

## License

MIT.

Built in Wichita, Kansas.
