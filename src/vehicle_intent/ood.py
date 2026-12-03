"""OOD scoring utilities (backend-agnostic: they only see logits and embeddings).

Layered defence (see README):
  L1  dedicated OOD class trained with real + synthetic outliers (outlier exposure)
  L2  calibrated softmax confidence threshold  (temperature scaling, then max-prob gate)
  L3  Mahalanobis distance of the sentence embedding to the in-domain class clusters
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score, roc_curve

from .labels import IN_DOMAIN_IDS, OOD_ID


# ------------------------------------------------------------------------- calibration
def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Single-parameter temperature scaling (Guo et al., 2017) by NLL minimisation."""
    def nll(t: float) -> float:
        lp = logits / t - logsumexp(logits / t, axis=1, keepdims=True)
        return -lp[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


# ---------------------------------------------------------------------------- scores
def msp_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Higher = more OOD-like. 1 - max softmax prob over the *in-domain* logits."""
    p = softmax(logits[:, list(IN_DOMAIN_IDS)] / T, axis=1)
    return 1.0 - p.max(1)


def energy_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    """Energy (Liu et al., 2020): -T*logsumexp(logits/T) over in-domain logits. Higher = more OOD."""
    return -T * logsumexp(logits[:, list(IN_DOMAIN_IDS)] / T, axis=1)


def p_ood_score(logits: np.ndarray, T: float = 1.0) -> np.ndarray:
    return softmax(logits / T, axis=1)[:, OOD_ID]


@dataclass
class Mahalanobis:
    """Class-conditional Gaussians with a tied, shrinkage-regularised covariance, fitted on
    IN-DOMAIN (affirmative/negative) embeddings only. Score = min_k d^2(x, mu_k) / dim."""
    means: np.ndarray            # (K, d)
    precision: np.ndarray        # (d, d)

    @classmethod
    def fit(cls, emb: np.ndarray, y: np.ndarray) -> "Mahalanobis":
        mask = np.isin(y, IN_DOMAIN_IDS)
        x, yy = emb[mask], y[mask]
        means = np.stack([x[yy == k].mean(0) for k in IN_DOMAIN_IDS])
        centred = x - means[np.searchsorted(IN_DOMAIN_IDS, yy)]
        prec = LedoitWolf().fit(centred).precision_     # shrinkage: d can exceed n (768 vs ~2k)
        return cls(means, prec)

    def score(self, emb: np.ndarray) -> np.ndarray:
        d = emb.shape[1]
        out = np.stack([np.einsum("nd,de,ne->n", emb - m, self.precision, emb - m) for m in self.means], 1)
        return out.min(1) / d


# ---------------------------------------------------------------------------- metrics
def ood_detection_metrics(score_in: np.ndarray, score_ood: np.ndarray) -> dict[str, float]:
    """OOD is the positive class; `score_*` higher = more OOD. Returns AUROC and FPR@95%TPR
    (fraction of in-domain samples wrongly flagged when 95% of OOD is caught)."""
    y = np.r_[np.zeros(len(score_in)), np.ones(len(score_ood))]
    s = np.r_[score_in, score_ood]
    auroc = float(roc_auc_score(y, s))
    fpr, tpr, _ = roc_curve(y, s)
    fpr95 = float(fpr[np.searchsorted(tpr, 0.95, side="left")])
    return {"auroc": auroc, "fpr_at_95_tpr": fpr95}
