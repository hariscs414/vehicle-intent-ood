"""Tiny randomly-initialised BERT + local WordPiece vocab (no network).

For offline smoke tests of the transformer code path ONLY (training loop, calibration, ONNX export,
int8 quantisation, ONNX serving). It is not a quality model."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from .augmentation import CONFUSIONS, GENERIC_WORDS, build_vocab


def make_tiny_bert(out: str | Path, texts: Iterable[str]) -> Path:
    from transformers import BertConfig, BertModel, BertTokenizer
    words = set(build_vocab(list(texts))) | set(GENERIC_WORDS) | set(CONFUSIONS)
    chars = sorted({c for w in words for c in w} | set("abcdefghijklmnopqrstuvwxyz'0123456789"))
    vocab = list(dict.fromkeys(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(words) + chars
                               + ["##" + c for c in chars]))
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.txt").write_text("\n".join(vocab))
    tok = BertTokenizer(str(out / "vocab.txt"), do_lower_case=True)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=128, max_position_embeddings=64)
    BertModel(cfg).save_pretrained(out)
    tok.save_pretrained(out)
    return out
