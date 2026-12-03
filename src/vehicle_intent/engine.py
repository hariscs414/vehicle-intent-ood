"""Production decision logic + inference engine.

Decision policy (identical code path is used by `evaluate.py`, so reported numbers describe the
exact production behaviour):

    probs = softmax(logits / T)                    # temperature-scaled on validation data
    top, conf = argmax(probs), max(probs)
    far = mahalanobis(embedding) > tau_maha        # off-manifold w.r.t. in-domain clusters
    p_ood = probs[OOD]                             # calibrated probability of the dedicated OOD class
    ood_hi = p_ood >= tau_ood                      # OOD-probability gate (separate from class confidence)

    top == OOD                                  -> OOD,           fallback          (reason: ood_class)
    far                                         -> OOD,           fallback          (far_from_training_data)
    ood_hi                                      -> OOD,           fallback          (ood_probability)
    conf <  tau_reject                          -> OOD,           fallback          (low_confidence)
    tau_reject <= conf < tau_accept             -> top class,     fallback (confirm)(uncertain_confirm)
    conf >= tau_accept                          -> top class,     NO fallback       (accepted)

An utterance only reaches `requires_fallback=False` if it passes ALL gates; any one gate firing
is sufficient to stop an OOD input from becoming an affirmative/negative decision.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import softmax

from .labels import ID2LABEL, IN_DOMAIN_IDS, LABELS, OOD_ID
from sklearn.metrics import roc_auc_score

from .ood import Mahalanobis, expected_calibration_error, fit_temperature
from .preprocessing import clean_asr_text

REASONS = ["accepted", "uncertain_confirm", "ood_class", "far_from_training_data", "ood_probability",
           "low_confidence", "empty_input"]


@dataclass
class Calibration:
    temperature: float = 1.0
    tau_accept: float = 0.90
    tau_reject: float = 0.50
    tau_maha: float | None = None
    tau_ood: float | None = None          # gate on P(OOD class); None = gate off
    maha_val_auroc: float | None = None   # validation AUROC of the distance gate (None = not fitted)
    maha_enabled: bool = False
    maha: Mahalanobis | None = field(default=None, repr=False)

    def to_json(self) -> dict:
        d = asdict(self)
        d.pop("maha")
        return d


def decide(logits: np.ndarray, emb: np.ndarray | None, cal: Calibration) -> dict[str, np.ndarray]:
    """Vectorised decision policy. Returns arrays keyed by name (see below)."""
    probs = softmax(logits / cal.temperature, axis=1)
    top, conf = probs.argmax(1), probs.max(1)
    n = len(top)
    maha = cal.maha.score(emb) if (cal.maha is not None and emb is not None) else np.zeros(n)
    far = (maha > cal.tau_maha) if cal.tau_maha is not None else np.zeros(n, bool)
    ood_hi = (probs[:, OOD_ID] >= cal.tau_ood) if cal.tau_ood is not None else np.zeros(n, bool)
    blocked = far | ood_hi

    is_ood_cls = top == OOD_ID
    low = (~is_ood_cls) & (~blocked) & (conf < cal.tau_reject)
    accepted = (~is_ood_cls) & (~blocked) & (conf >= cal.tau_accept)
    uncertain = (~is_ood_cls) & (~blocked) & (conf >= cal.tau_reject) & (conf < cal.tau_accept)

    final = np.where(accepted | uncertain, top, OOD_ID)
    reason = np.full(n, "accepted", dtype=object)
    reason[uncertain] = "uncertain_confirm"
    reason[low] = "low_confidence"
    reason[(~is_ood_cls) & ood_hi] = "ood_probability"
    reason[(~is_ood_cls) & far] = "far_from_training_data"
    reason[is_ood_cls] = "ood_class"
    return dict(probs=probs, top=top, conf=conf, maha=maha, final=final, accepted=accepted,
                requires_fallback=~accepted, reason=reason)


def fit_calibration(model, val_clean: list[str], val_noisy: list[str], y_val: np.ndarray,
                    train_texts: list[str], y_train: np.ndarray, *, target_selective_risk: float = 0.01,
                    maha_percentile: float = 99.0, use_maha: bool = True, maha_min_auroc: float = 0.65, max_train_for_maha: int = 4000,
                    use_pood_gate: bool = True, target_ood_leak: float = 0.01,
                    seed: int = 0) -> Calibration:
    """Fit T, Mahalanobis stats and thresholds. Validation contains OOD *families the model never
    trained on* (see data.py), so thresholds are tuned for generalisation to novel OOD."""
    rng = np.random.RandomState(seed)
    texts = list(val_clean) + list(val_noisy)
    y = np.r_[y_val, y_val]
    logits, emb = model.forward_batch(texts)

    cal = Calibration(temperature=fit_temperature(logits, y))

    if use_maha:
        idx = rng.permutation(len(train_texts))[:max_train_for_maha]
        _, tr_emb = model.forward_batch([train_texts[i] for i in idx])
        cal.maha = Mahalanobis.fit(tr_emb, y_train[idx])
        in_dom = np.isin(y, IN_DOMAIN_IDS)
        scores = cal.maha.score(emb)
        # The distance gate must EARN its place: keep it only if, on validation, it separates OOD
        # (incl. families unseen in training) from in-domain better than `maha_min_auroc`.
        cal.maha_val_auroc = float(roc_auc_score(~in_dom, scores))
        if cal.maha_val_auroc >= maha_min_auroc:
            cal.tau_maha = float(np.percentile(scores[in_dom], maha_percentile))
            cal.maha_enabled = True
        # else: statistics are kept for diagnostics (AUROC in the report) but tau_maha stays None => gate off

    # tau_ood: gate on the calibrated P(OOD class). Chosen as the LARGEST threshold (= least in-domain
    # rejection) that still lets at most `target_ood_leak` of validation OOD (seen + unseen families)
    # through to a non-OOD decision. This decouples "is it OOD?" from "how sure am I of the class?",
    # so one noisy affirmative/negative confusion no longer forces a huge tau_accept.
    if use_pood_gate:
        is_ood_val = y == OOD_ID
        p_ood = softmax(logits / cal.temperature, axis=1)[:, OOD_ID]
        cal.tau_reject = 0.0
        chosen = None
        for tau in np.linspace(0.02, 0.50, 97):
            cal.tau_ood = float(tau)
            d = decide(logits, emb, cal)
            if (d["final"][is_ood_val] != OOD_ID).mean() <= target_ood_leak:
                chosen = float(tau)          # keep going: larger tau = fewer in-domain rejections
            else:
                break
        cal.tau_ood = chosen if chosen is not None else 0.02
        cal.tau_reject = 0.50

    # tau_accept: smallest threshold whose *selective risk* on val (errors among auto-accepted,
    # where accepting an OOD input counts as an error) is <= target.
    cal.tau_accept = 0.999
    for tau in np.linspace(0.50, 0.999, 200):
        cal.tau_accept, cal.tau_reject = float(tau), 0.0
        d = decide(logits, emb, cal)
        acc = d["accepted"]
        if acc.sum() >= 10 and (d["top"][acc] != y[acc]).mean() <= target_selective_risk:
            break
    # tau_reject: below this the top class is too unreliable even for a "please confirm" reprompt.
    cal.tau_reject = 0.50
    for tau in np.linspace(0.34, 0.90, 57):
        cal.tau_reject = float(tau)
        d = decide(logits, emb, cal)
        sel = (d["conf"] >= tau) & (d["top"] != OOD_ID)
        if sel.sum() and (d["top"][sel] == y[sel]).mean() >= 0.90:
            break
    cal.tau_reject = min(cal.tau_reject, cal.tau_accept)
    cal.ece_before = expected_calibration_error(softmax(logits, axis=1), y)   # type: ignore[attr-defined]
    cal.ece_after = expected_calibration_error(softmax(logits / cal.temperature, axis=1), y)  # type: ignore[attr-defined]
    return cal


# --------------------------------------------------------------------------------- engine
class IntentEngine:
    """raw ASR string -> JSON-serialisable dict."""

    def __init__(self, model, calibration: Calibration):
        self.model, self.cal = model, calibration

    # ---- public API -------------------------------------------------------------
    def predict_batch(self, raw_texts: list[str]) -> list[dict]:
        t0 = time.perf_counter()
        cleaned = [clean_asr_text(t) for t in raw_texts]
        nonempty = [i for i, c in enumerate(cleaned) if c]
        results: list[dict | None] = [None] * len(raw_texts)
        for i, c in enumerate(cleaned):
            if not c:
                results[i] = self._payload(OOD_ID, 1.0, True, "empty_input", c, None)
        if nonempty:
            logits, emb = self.model.forward_batch([cleaned[i] for i in nonempty])
            d = decide(logits, emb, self.cal)
            for j, i in enumerate(nonempty):
                results[i] = self._payload(
                    int(d["final"][j]), float(d["conf"][j]), bool(d["requires_fallback"][j]),
                    str(d["reason"][j]), cleaned[i], d["probs"][j], raw_top=int(d["top"][j]),
                    maha=float(d["maha"][j]))
        ms = (time.perf_counter() - t0) * 1000 / max(len(raw_texts), 1)
        for r in results:
            r["latency_ms"] = round(ms, 3)  # type: ignore[index]
        return results  # type: ignore[return-value]

    def predict(self, raw_text: str) -> dict:
        return self.predict_batch([raw_text])[0]

    def predict_json(self, raw_text: str) -> str:
        return json.dumps(self.predict(raw_text), ensure_ascii=False)

    @staticmethod
    def _payload(final, conf, fallback, reason, cleaned, probs, raw_top=None, maha=None) -> dict:
        return {
            "predicted_class": ID2LABEL[final],
            "confidence_score": round(conf, 4),
            "requires_fallback": fallback,
            "reason": reason,
            "raw_top_class": ID2LABEL[final if raw_top is None else raw_top],
            "probabilities": None if probs is None else {l: round(float(p), 4) for l, p in zip(LABELS, probs)},
            "mahalanobis": None if maha is None else round(maha, 4),
            "cleaned_text": cleaned,
        }

    # ---- persistence --------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model.save(d / "model")
        meta = {"backend": self.model.backend, "calibration": self.cal.to_json(),
                "ece_before": getattr(self.cal, "ece_before", None),
                "ece_after": getattr(self.cal, "ece_after", None)}
        (d / "engine.json").write_text(json.dumps(meta, indent=2))
        if self.cal.maha is not None:
            np.savez(d / "maha.npz", means=self.cal.maha.means, precision=self.cal.maha.precision)

    def save_calibration(self, directory: str | Path) -> None:
        """Rewrite only engine.json / maha.npz (used by `recalibrate`; model weights untouched)."""
        d = Path(directory)
        meta = json.loads((d / "engine.json").read_text())
        meta["calibration"] = self.cal.to_json()
        meta["ece_before"] = getattr(self.cal, "ece_before", None)
        meta["ece_after"] = getattr(self.cal, "ece_after", None)
        (d / "engine.json").write_text(json.dumps(meta, indent=2))
        if self.cal.maha is not None:
            np.savez(d / "maha.npz", means=self.cal.maha.means, precision=self.cal.maha.precision)

    @classmethod
    def load(cls, directory: str | Path) -> "IntentEngine":
        from .models import load_model
        d = Path(directory)
        meta = json.loads((d / "engine.json").read_text())
        model = load_model(meta["backend"], d / "model")
        c = meta["calibration"]
        cal = Calibration(c["temperature"], c["tau_accept"], c["tau_reject"], c["tau_maha"],
                          tau_ood=c.get("tau_ood"), maha_val_auroc=c.get("maha_val_auroc"),
                          maha_enabled=c.get("maha_enabled", False))
        if (d / "maha.npz").exists():
            z = np.load(d / "maha.npz")
            cal.maha = Mahalanobis(z["means"], z["precision"])
        cal.ece_before, cal.ece_after = meta.get("ece_before"), meta.get("ece_after")  # type: ignore[attr-defined]
        return cls(model, cal)
