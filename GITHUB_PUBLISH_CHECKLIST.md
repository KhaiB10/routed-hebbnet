# GitHub publish checklist

Before posting:

- [x] Replace every `YOUR_USERNAME` placeholder with your GitHub username.
- [ ] Create the GitHub repo.
- [ ] Push the code.
- [ ] Confirm GitHub Actions passes.
- [ ] Confirm the README badges work after the repo is public.
- [ ] Run `pytest -q` locally.
- [ ] Run `python benchmarks/ablations.py --seeds 5`.
- [ ] Run `python scripts/smoke_test.py`.
- [ ] Read `docs/PLAIN_ENGLISH.md` once and make sure it still sounds like you.
- [ ] Open 3 starter issues:
  - Add EWC/SI baseline
  - Improve Split-MNIST benchmark
  - Try routed adapters on a small HuggingFace model
- [ ] Add repo topics from the list below.
- [ ] Pin the launch post or share it on X/Reddit/Discord.
- [ ] Ask people for failures, not praise.

Suggested repo description:

> Experimental task-free routed Hebbian adapters and local memory tools for PyTorch.

Suggested topics:

- pytorch
- continual-learning
- lora
- hebbian-learning
- ai-agents
- local-ai
- memory
- experimental

Suggested first README tagline:

> A first open-source experiment in task-free routed Hebbian adapter memory for PyTorch.

Suggested launch question:

> Can novelty-routed adapter slots reduce continual-learning interference without task IDs?
