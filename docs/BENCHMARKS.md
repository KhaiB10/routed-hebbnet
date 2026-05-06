# Benchmarks

The current benchmarks are designed to make the project measurable, not to claim state-of-the-art results.

## Synthetic ablations

```bash
python benchmarks/ablations.py
python benchmarks/threshold_sweep.py
```

The ablation compares:

- `single`: one Hebbian adapter
- `routed`: novelty-routed adapter bank
- `random`: random slot assignment control
- `task_id`: oracle task-ID routing upper bound

The key question is whether novelty routing behaves closer to task-ID routing than random routing.

## Routed two-task sanity check

```bash
python benchmarks/routed_two_task_sanity.py
```

This benchmark uses two clearly separated synthetic task clusters. It should be treated as a unit test for the routing idea, not as a real continual-learning result.

## Split-MNIST scaffold

```bash
pip install -e ".[vision]"
python benchmarks/split_mnist_routed.py --quick
```

This is intentionally simple and CPU-friendly. It patches the final layer only and is not yet a fair comparison against EWC, SI, replay, or PEFT methods.

## What would make the results stronger

- Use trained feature extractors or train the backbone before adapter updates.
- Run many seeds.
- Report confidence intervals.
- Compare against EWC, SI, replay, standard LoRA, random routing, and task-ID routing.
- Save raw CSV logs.
- Publish exact commands and hardware.
