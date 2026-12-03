"""Model backends. All expose:  forward_batch(list[str]) -> (logits[n,3], embeddings[n,d])."""
from __future__ import annotations

from pathlib import Path


def load_model(backend: str, path: str | Path):
    if backend == "sklearn":
        from .sklearn_model import SklearnIntentModel
        return SklearnIntentModel.load(path)
    if backend == "transformer":
        from .transformer import TransformerIntentModel
        return TransformerIntentModel.load(path)
    if backend == "onnx":
        from .onnx_model import ONNXIntentModel
        return ONNXIntentModel.load(path)
    raise ValueError(f"unknown backend {backend}")
