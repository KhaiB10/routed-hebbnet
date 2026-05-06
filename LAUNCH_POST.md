# Launch post draft

I just published my first GitHub experiment: **hebbnet**.

It is an experimental PyTorch library for sparse Hebbian adapters, local AI-agent memory, and task-free routed LoRA-style adapter slots.

The part I am most excited about is `RoutedHebbianLoRALayer`: instead of forcing every update into one adapter, it keeps a small bank of adapter slots. Familiar inputs route back to an existing slot, while novel inputs can allocate a new slot. The goal is to reduce interference without task IDs, replay buffers, or updating the base model weights.

I am not claiming this solves continual learning. The repo is alpha, the benchmarks are early, and I want people to break it, test it, and suggest better baselines. The main question is whether novelty-routed adapter slots can reduce continual-learning interference without task IDs.

What is included:

- `adapt()` for correction-style PyTorch model updates
- `AgentMemory` for persistent local embedding memory
- `HebbianLoRALayer` for local low-rank adapter experiments
- `RoutedHebbianLoRALayer` for task-free adapter slot routing
- synthetic ablations, threshold sweeps, and a Split-MNIST scaffold
- a plain-English guide for people who do not want to be jumped by math on sight

I built this from Wichita as a first serious open-source experiment. If you are into continual learning, local AI agents, LoRA, or biologically inspired learning, I would appreciate feedback, issues, replications, or PRs.

GitHub: https://github.com/KhaiB10/routed-hebbnet

Best first issues:

- Run the benchmark scripts and post results
- Add EWC, SI, replay, or PEFT LoRA baselines
- Improve the Split-MNIST benchmark
- Try it on a small HuggingFace model
- Find failure cases

What I would love from people:

- negative results
- better baselines
- cleaner benchmark designs
- ideas for routing/slot merging
- small-model experiments I can reproduce
