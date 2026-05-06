"""Optional HuggingFace demo.

Install extras first:

    pip install -e ".[hf]"

Then run:

    python examples/huggingface_optional.py
"""

from __future__ import annotations

try:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
except Exception as exc:  # pragma: no cover - optional dependency
    raise SystemExit("Install HuggingFace extras with: pip install -e '.[hf]'") from exc

import torch

from hebbnet import patch_model_routed


def main():
    name = "distilbert-base-uncased"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    model = patch_model_routed(model, rank=4, slots=8, target_modules=["classifier"], verbose=True)

    batch = tokenizer("hebbnet is an experimental adapter memory project", return_tensors="pt")
    with torch.no_grad():
        print(model(**batch).logits)


if __name__ == "__main__":
    main()
