"""hebbnet: experimental Hebbian adapters and local memory for PyTorch."""

from .lora import AdaptedModel, HebbianLoRALayer, adapt, patch_model, patch_model as patch_lora
from .memory import AgentMemory
from .routed import RoutedHebbianLoRALayer, patch_model_routed

__version__ = "0.1.0"
__author__ = "Khai B."
__license__ = "MIT"

__all__ = [
    "adapt",
    "patch_model",
    "patch_lora",
    "AdaptedModel",
    "HebbianLoRALayer",
    "RoutedHebbianLoRALayer",
    "patch_model_routed",
    "AgentMemory",
]
