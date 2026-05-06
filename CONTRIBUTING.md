# Contributing to hebbnet

Thanks for checking out hebbnet. This is an experimental project, and the best contributions are skeptical, reproducible, and concrete.

## Good first contributions

- Run the benchmarks on your machine and share raw results.
- Add a baseline: EWC, SI, replay, standard LoRA, PEFT LoRA, or random routing.
- Improve the Split-MNIST benchmark.
- Add a small HuggingFace example.
- Find cases where routed adapters fail.
- Improve documentation or diagrams.
- Try a slot merge or slot eviction strategy.

## Development setup

```bash
git clone https://github.com/KhaiB10/routed-hebbnet
cd hebbnet
pip install -e ".[dev]"
pytest -q
python scripts/smoke_test.py
```

Optional extras:

```bash
pip install -e ".[vision]"  # MNIST benchmarks
pip install -e ".[hf]"      # HuggingFace examples
```

## Contribution style

- Keep claims measured.
- Include commands to reproduce results.
- Prefer small PRs.
- Add tests for new behavior.
- If you add a benchmark result, include seeds, metrics, and raw outputs.

## Project philosophy

hebbnet is not claiming to solve continual learning. It is exploring whether task-free routed Hebbian adapter memory can reduce interference in practical PyTorch workflows.
