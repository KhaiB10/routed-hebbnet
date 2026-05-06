# Claims and evidence

This project should stay honest. These are the claims the current repo can and cannot support.

## Supported by tests

- `HebbianLoRALayer` preserves frozen copied base weights.
- `lora_A` is a buffer and does not receive gradients.
- `lora_B` can be updated by a local residual delta rule.
- `adapt()` caches per-layer activations and uses them for updates.
- `AgentMemory` stores embeddings, filters exact/near duplicates, recalls metadata, and saves/loads state.
- `RoutedHebbianLoRALayer` allocates separate slots for clearly novel input clusters in the synthetic benchmark.

## Supported only as early smoke-benchmark evidence

- Routed adapter slots can reduce interference when tasks are clearly separable in input space.
- Novelty routing can behave similarly to oracle task-ID routing on the included synthetic two-cluster benchmark.

## Not yet proven

- That hebbnet prevents catastrophic forgetting in real neural networks.
- That routed Hebbian LoRA beats PEFT LoRA, EWC, SI, replay, or other continual-learning methods.
- That the method works reliably on transformer fine-tuning.
- That the biological interpretation is more than inspiration.
- That this should be used in production.

## Language to use publicly

Use:

> Experimental task-free routed Hebbian adapters for reducing interference in PyTorch continual-learning experiments.

Use:

> The current synthetic ablation suggests routing can isolate clearly separable task clusters, but stronger benchmarks are needed.

Avoid:

> Any PyTorch model can keep learning without forgetting.

Avoid:

> Zero forgetting.

Avoid:

> Solves catastrophic forgetting.
