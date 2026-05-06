# Starter issues to open after publishing

Copy these into GitHub issues so visitors have clear ways to help.

## Add EWC and SI baselines

`hebbnet` needs fair continual-learning baselines. Add Elastic Weight Consolidation and Synaptic Intelligence comparisons to `benchmarks/`.

Acceptance criteria:

- Runs with one command.
- Reports seeds, metric definition, and raw results.
- Includes a short note in `docs/BENCHMARKS.md`.

## Improve Split-MNIST benchmark

The current Split-MNIST script is a scaffold. Improve it into a fair benchmark.

Acceptance criteria:

- Train or load a reasonable feature extractor.
- Compare single Hebbian, routed Hebbian, replay, and standard LoRA-style adapter baselines.
- Save raw CSV results.

## Add PEFT LoRA comparison

Add a HuggingFace/PEFT baseline for a small model.

Acceptance criteria:

- Uses a tiny or commonly available model.
- Does not require a high-end GPU.
- Documents install requirements and expected runtime.

## Find a routing failure case

Find a dataset or synthetic setup where novelty routing allocates the wrong slot or causes interference.

Acceptance criteria:

- Minimal reproduction.
- Expected vs actual behavior.
- Suggested reason the router failed.

## Add slot merge/compression

Routed adapters can run out of slots. Add a method to merge similar slots or compress old slots.

Acceptance criteria:

- Clear API.
- Tests for merge behavior.
- Benchmark showing whether merging hurts or helps.
