"""ONNX Runtime backend (fp32 or int8-dynamic-quantised). No torch needed at serving time."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np


class ONNXIntentModel:
    backend = "onnx"

    def __init__(self, directory, file: str = "model.int8.onnx", max_len: int = 32, threads: int = 1):
        import onnxruntime as ort
        from transformers import AutoTokenizer
        self.dir, self.file, self.max_len = Path(directory), file, max_len
        self.tokenizer = AutoTokenizer.from_pretrained(self.dir)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(self.dir / file), so, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self.sess.get_inputs()}

    def forward_batch(self, texts: list[str], batch_size: int = 64):
        L, E = [], []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], padding=True, truncation=True,
                                 max_length=self.max_len, return_tensors="np")
            feed = {k: v.astype(np.int64) for k, v in enc.items() if k in self._inputs}
            logits, emb = self.sess.run(["logits", "embedding"], feed)
            L.append(logits); E.append(emb)
        return np.concatenate(L), np.concatenate(E)

    def save(self, path) -> None:
        p = Path(path)
        if p.resolve() == self.dir.resolve():
            return
        shutil.copytree(self.dir, p, dirs_exist_ok=True)

    @classmethod
    def load(cls, path) -> "ONNXIntentModel":
        meta = json.loads((Path(path) / "onnx_meta.json").read_text())
        return cls(path, meta["file"], meta["max_len"])
