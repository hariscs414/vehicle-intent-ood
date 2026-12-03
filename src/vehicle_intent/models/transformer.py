"""Transformer encoder + mean-pool + linear head.

Why this architecture (see README for the full rationale)
---------------------------------------------------------
* Uncased small encoder (DistilBERT / MiniLM / ELECTRA-small): ASR text is lower-case and
  un-punctuated, utterances are 1-20 tokens, so a 6-layer model at max_len 32 is plenty.
* Mean pooling gives a stable sentence embedding that we reuse for Mahalanobis OOD scoring.
* The encoder is called with (input_ids, attention_mask) only -> identical for torch and ONNX.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def _torch():
    import torch  # lazy: package stays importable without torch
    return torch


def pick_device(requested: str | None = None):
    torch = _torch()
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_net(encoder, n_classes: int = 3, dropout: float = 0.1):
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            hidden = encoder.config.hidden_size
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(hidden, n_classes)

        def forward(self, input_ids, attention_mask):
            h = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            m = attention_mask.unsqueeze(-1).to(h.dtype)
            emb = (h * m).sum(1) / m.sum(1).clamp(min=1.0)       # masked mean pooling
            return self.head(self.drop(emb)), emb

    return Net()


class TransformerIntentModel:
    backend = "transformer"

    def __init__(self, model_name: str = "distilbert-base-uncased", max_len: int = 32,
                 dropout: float = 0.1, device: str | None = None):
        self.model_name, self.max_len, self.dropout = model_name, max_len, dropout
        self.device_name = device
        self.net = None
        self.tokenizer = None

    # ------------------------------------------------------------------ construction
    def build(self) -> "TransformerIntentModel":
        from transformers import AutoModel, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.net = build_net(AutoModel.from_pretrained(self.model_name), 3, self.dropout)
        self.net.to(pick_device(self.device_name))
        return self

    @property
    def device(self):
        return next(self.net.parameters()).device

    def tokenize(self, texts: list[str]):
        return self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt")

    # --------------------------------------------------------------------- inference
    def forward_batch(self, texts: list[str], batch_size: int = 64):
        torch = _torch()
        self.net.eval()
        L, E = [], []
        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenize(texts[i:i + batch_size]).to(self.device)
                logits, emb = self.net(enc["input_ids"], enc["attention_mask"])
                L.append(logits.float().cpu().numpy()); E.append(emb.float().cpu().numpy())
        return np.concatenate(L), np.concatenate(E)

    # ------------------------------------------------------------------- persistence
    def save(self, path) -> None:
        torch = _torch()
        p = Path(path); p.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), p / "weights.pt")
        self.net.encoder.config.save_pretrained(p)
        self.tokenizer.save_pretrained(p)
        (p / "meta.json").write_text(json.dumps({"model_name": self.model_name, "max_len": self.max_len,
                                                 "dropout": self.dropout}))

    @classmethod
    def load(cls, path, device: str | None = None) -> "TransformerIntentModel":
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        torch = _torch()
        p = Path(path)
        meta = json.loads((p / "meta.json").read_text())
        m = cls(meta["model_name"], meta["max_len"], meta["dropout"], device)
        m.tokenizer = AutoTokenizer.from_pretrained(p)
        net = build_net(AutoModel.from_config(AutoConfig.from_pretrained(p)), 3, m.dropout)
        net.load_state_dict(torch.load(p / "weights.pt", map_location="cpu"))
        m.net = net.to(pick_device(device)).eval()
        return m

    # ------------------------------------------------------------------------- ONNX
    def export_onnx(self, path) -> None:
        torch = _torch()
        net = self.net.eval().cpu()
        dummy = self.tokenizer(["do you own a vehicle"], return_tensors="pt", padding="max_length",
                               max_length=16, truncation=True)
        kw = dict(input_names=["input_ids", "attention_mask"], output_names=["logits", "embedding"],
                  dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                                "logits": {0: "batch"}, "embedding": {0: "batch"}},
                  opset_version=17, do_constant_folding=True)
        args = (dummy["input_ids"], dummy["attention_mask"])
        try:
            torch.onnx.export(net, args, str(path), dynamo=False, **kw)   # torch>=2.5: use legacy tracer
        except TypeError:
            torch.onnx.export(net, args, str(path), **kw)
        self.net.to(pick_device(self.device_name))
