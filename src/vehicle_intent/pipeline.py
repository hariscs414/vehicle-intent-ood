"""Data -> train -> calibrate -> save. Shared by all backends."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .augmentation import ASRNoiser, OODSynthesizer, build_vocab
from .data import build_synthetic_dataset, load_csv
from .engine import IntentEngine, fit_calibration
from .models.sklearn_model import SklearnIntentModel
from .preprocessing import clean_asr_text


def prepare_data(out_dir: str | Path = "data/processed", csv: str | None = None,
                 unseen_ood_csv: str | None = None, seed: int = 13) -> dict[str, pd.DataFrame]:
    sets = load_csv(csv, seed, unseen_ood_csv=unseen_ood_csv) if csv else build_synthetic_dataset(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in sets.items():
        v.to_csv(out / f"{k}.csv", index=False)
    return sets


def load_prepared(data_dir: str | Path = "data/processed") -> dict[str, pd.DataFrame]:
    d = Path(data_dir)
    return {k: pd.read_csv(d / f"{k}.csv") for k in ("train", "val", "test", "test_ood_unseen")}


def clean_all(texts) -> list[str]:
    return [clean_asr_text(t) for t in texts]


def noisy_copy(texts: list[str], noiser: ASRNoiser, level: float | None = None) -> list[str]:
    """`texts` must already be cleaned; returns re-cleaned noisy variants (fillers survive only if lexical)."""
    return [clean_asr_text(noiser(t, level)) or t for t in texts]


def make_noiser(train_clean: list[str], seed: int) -> ASRNoiser:
    return ASRNoiser(build_vocab(train_clean), seed=seed)


def train_sklearn(sets: dict[str, pd.DataFrame], out: str | Path, seed: int = 0, n_aug: int = 3,
                  ood_ratio: float = 0.30, use_maha: bool = True) -> IntentEngine:
    tr = sets["train"]
    tr_clean = clean_all(tr["text"])
    y = tr["label"].to_numpy()
    noiser = make_noiser(tr_clean, seed)
    texts, labels = list(tr_clean), list(y)
    for _ in range(n_aug):                                   # offline ASR-noise augmentation
        texts += noisy_copy(tr_clean, noiser)
        labels += list(y)
    syn = OODSynthesizer(seed).sample(int(ood_ratio * len(tr)))   # outlier exposure
    texts += [clean_asr_text(s) or s for s in syn]
    labels += [2] * len(syn)
    model = SklearnIntentModel(seed=seed).fit(texts, np.array(labels))
    return _calibrate_and_save(model, sets, texts, np.array(labels), out, use_maha, seed)


def _calibrate_and_save(model, sets, train_texts, train_labels, out, use_maha: bool = True, seed: int = 0) -> IntentEngine:
    va = sets["val"]
    va_clean = clean_all(va["text"])
    va_noisy = noisy_copy(va_clean, make_noiser(train_texts, seed + 777), 0.2)
    cal = fit_calibration(model, va_clean, va_noisy, va["label"].to_numpy(), list(train_texts),
                          np.asarray(train_labels), use_maha=use_maha, seed=seed)
    engine = IntentEngine(model, cal)
    engine.save(out)
    Path(out, "calibration_summary.json").write_text(json.dumps(
        {**cal.to_json(), "ece_before": cal.ece_before, "ece_after": cal.ece_after}, indent=2))  # type: ignore[attr-defined]
    return engine


def recalibrate(artifact: str | Path, sets, seed: int = 0, **fit_kwargs) -> IntentEngine:
    """Refit ONLY the calibration (temperature, thresholds, gates) of a trained artifact.
    Model weights are untouched, so this takes seconds and needs no retraining."""
    eng = IntentEngine.load(artifact)
    tr, va = sets["train"], sets["val"]
    train_texts = clean_all(tr["text"])
    va_clean = clean_all(va["text"])
    va_noisy = noisy_copy(va_clean, make_noiser(train_texts, seed + 777), 0.2)
    eng.cal = fit_calibration(eng.model, va_clean, va_noisy, va["label"].to_numpy(), train_texts,
                              tr["label"].to_numpy(), seed=seed, **fit_kwargs)
    eng.save_calibration(artifact)
    return eng
