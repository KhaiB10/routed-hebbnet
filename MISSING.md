# Missing before strong public claims

This project is mechanically working as an alpha, but it should not claim
"zero forgetting" or "beats LoRA" until these items are done.

## Research validation

- Add Split-MNIST, Permuted-MNIST, Split-CIFAR10/100, and at least one small
  transformer benchmark.
- Compare against standard LoRA, replay, EWC, SI, and frozen-feature baselines.
- Validate `RoutedHebbianLoRALayer` against single-adapter HebbianLoRA on
  task-free continual learning without task IDs.
- Report confidence intervals, seeds, task order, metrics, and raw logs.
- Separate "adapter does not mutate base weights" from "model does not forget."

## Engineering

- Add support for common transformer projection classes beyond `nn.Linear`.
- Add PEFT/HuggingFace integration.
- Add device and dtype preservation tests.
- Add serialization compatibility tests across CPU/GPU.
- Add large-memory retrieval strategy for `AgentMemory`.

## API

- Decide whether `lora_B` should be trainable by default or buffer-only for a
  fully gradient-free mode.
- Add explicit `remember_unsupervised`, `remember_classification`, and
  `remember_regression` helpers if the single `remember()` API becomes unclear.
- Expose layer update statistics for debugging.

## Documentation

- Add diagrams explaining cached activations and final-layer correction.
- Add a limitations section to every benchmark.
- Replace the placeholder GitHub URL before posting.
