"""Evaluation: accuracy, confusion matrices, OOD detection, ablations, robustness, calibration, latency.

All "production" numbers go through `engine.decide` – the very function used at inference time.
"""
from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .augmentation import independent_char_noise
from .engine import Calibration, IntentEngine, decide
from .labels import ID2LABEL, IN_DOMAIN_IDS, LABELS, OOD_ID
from .ood import energy_score, expected_calibration_error, msp_score, ood_detection_metrics, p_ood_score
from .pipeline import clean_all, make_noiser, noisy_copy
from .preprocessing import clean_asr_text


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def _rate(mask: np.ndarray, sel: np.ndarray) -> dict:
    n, k = int(sel.sum()), int((mask & sel).sum())
    lo, hi = wilson(k, n)
    return {"rate": (k / n) if n else float("nan"), "k": k, "n": n, "ci95": [round(lo, 4), round(hi, 4)]}


def build_eval_variants(sets, seed: int = 2024) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    test, unseen = sets["test"].copy(), sets["test_ood_unseen"].copy()
    test["kind"] = np.where(test["label"] == OOD_ID, "seen_ood", "in_domain")
    unseen["kind"] = "unseen_ood"
    df = pd.concat([test, unseen], ignore_index=True)
    clean = clean_all(df["text"])
    train_clean = clean_all(sets["train"]["text"])
    noiser = make_noiser(train_clean, seed)
    variants = {
        "clean": clean,
        "asr_light": noisy_copy(clean, noiser, 0.15),
        "asr_heavy": noisy_copy(clean, make_noiser(train_clean, seed + 1), 0.30),
        "char_noise_indep": [clean_asr_text(independent_char_noise(t, 0.08, seed + i)) or t
                             for i, t in enumerate(clean)],
    }
    return df, variants


def _plot_cm(cm, xlabels, ylabels, title, path):
    fig, ax = plt.subplots(figsize=(1.6 * len(xlabels) + 2, 4.2))
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]:.0%})", ha="center", va="center",
                    color="white" if norm[i, j] > .55 else "black", fontsize=9)
    ax.set_xticks(range(len(xlabels)), xlabels, rotation=20, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    ax.set_xlabel("system decision"); ax.set_ylabel("true class"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, fraction=0.04); fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def policy_ablation(logits, emb, y, kind, cal: Calibration) -> list[dict]:
    """How much does each OOD layer buy? Accept-rule variants on the same logits."""
    inn = np.isin(y, IN_DOMAIN_IDS)
    two = softmax(logits[:, :2] / cal.temperature, axis=1)
    top3 = (softmax(logits / cal.temperature, axis=1)).argmax(1)
    full = decide(logits, emb, cal)
    conf_only = decide(logits, emb, replace(cal, maha=None, tau_maha=None, tau_ood=None))
    plus_maha = decide(logits, emb, replace(cal, tau_ood=None))
    rules = {
        "A. standard 2-class argmax (no OOD handling)": (np.ones(len(y), bool), two.argmax(1)),
        "B. 2-class + softmax threshold": (two.max(1) >= cal.tau_accept, two.argmax(1)),
        "C. 3-class with dedicated OOD class": (top3 != OOD_ID, top3),
        "D. C + calibrated confidence gate": (conf_only["accepted"], conf_only["top"]),
        "E. D + Mahalanobis gate": (plus_maha["accepted"], plus_maha["top"]),
        "F. E + P(OOD) gate (full system)": (full["accepted"], full["top"]),
    }
    rows = []
    for name, (acc, pred) in rules.items():
        row = {"policy": name,
               "in_domain_coverage": float((acc & inn).sum() / inn.sum()),
               "in_domain_selective_acc": float(((pred == y) & acc & inn).sum() / max((acc & inn).sum(), 1))}
        for k in ("seen_ood", "unseen_ood"):
            r = _rate(acc, kind == k)
            row[f"{k}_false_accept"] = r["rate"]
        rows.append(row)
    return rows


def evaluate(engine: IntentEngine, sets, report_dir: str | Path, seed: int = 2024) -> dict:
    rd = Path(report_dir); rd.mkdir(parents=True, exist_ok=True)
    cal, model = engine.cal, engine.model
    df, variants = build_eval_variants(sets, seed)
    y, kind = df["label"].to_numpy(), df["kind"].to_numpy()
    results: dict = {"n": {k: int((kind == k).sum()) for k in ("in_domain", "seen_ood", "unseen_ood")},
                     "calibration": {**cal.to_json(), "ece_before_T": getattr(cal, "ece_before", None),
                                     "ece_after_T": getattr(cal, "ece_after", None)},
                     "variants": {}}
    cache = {}
    for vname, texts in variants.items():
        logits, emb = model.forward_batch(texts)
        d = decide(logits, emb, cal)
        cache[vname] = (logits, emb, d)
        inn = np.isin(y, IN_DOMAIN_IDS)
        V: dict = {}
        # --- raw 3-class model quality (argmax, before any gating), seen-template test split only
        m = kind != "unseen_ood"
        raw_pred = d["top"][m]
        V["raw_accuracy"] = float((raw_pred == y[m]).mean())
        V["raw_macro_f1"] = float(f1_score(y[m], raw_pred, average="macro"))
        V["raw_report"] = classification_report(y[m], raw_pred, target_names=LABELS, output_dict=True, zero_division=0)
        # --- production behaviour
        V["in_domain"] = {
            "coverage_auto_accept": _rate(d["accepted"], inn),
            "selective_accuracy": float(((d["top"] == y) & d["accepted"] & inn).sum() / max((d["accepted"] & inn).sum(), 1)),
            "fallback_rate": float(d["requires_fallback"][inn].mean()),
            "wrong_class_auto_accepted": _rate(d["accepted"] & (d["top"] != y), inn),
        }
        for k in ("seen_ood", "unseen_ood"):
            sel = kind == k
            V[k] = {"false_accept_(auto_accepted_as_aff_or_neg)": _rate(d["accepted"], sel),
                    "leak_incl_confirm_(final_class_not_OOD)": _rate(d["final"] != OOD_ID, sel),
                    "fallback_rate": float(d["requires_fallback"][sel].mean())}
        V["overall_selective_risk"] = float(((d["top"] != y) & d["accepted"]).sum() / max(d["accepted"].sum(), 1))
        # --- OOD detection (in-domain vs OOD) per scorer
        V["ood_detection"] = {}
        for oname in ("seen_ood", "unseen_ood"):
            o = kind == oname
            V["ood_detection"][oname] = {
                "1-MSP(2-class)": ood_detection_metrics(msp_score(logits, cal.temperature)[inn], msp_score(logits, cal.temperature)[o]),
                "energy": ood_detection_metrics(energy_score(logits, cal.temperature)[inn], energy_score(logits, cal.temperature)[o]),
                "P(OOD class)": ood_detection_metrics(p_ood_score(logits, cal.temperature)[inn], p_ood_score(logits, cal.temperature)[o]),
                "mahalanobis": ood_detection_metrics(d["maha"][inn], d["maha"][o]),
            }
        results["variants"][vname] = V

    # --- clean-variant artefacts -------------------------------------------------------
    logits, emb, d = cache["clean"]
    inn = np.isin(y, IN_DOMAIN_IDS)
    m = kind != "unseen_ood"
    _plot_cm(confusion_matrix(y[m], d["top"][m], labels=[0, 1, 2]), LABELS, LABELS,
             "Raw 3-class argmax (test, unseen templates)", rd / "confusion_raw.png")
    cols = ["auto: affirmative", "auto: negative", "confirm (uncertain)", "OOD / fallback"]
    action = np.where(d["accepted"], d["top"], np.where(d["final"] == OOD_ID, 3, 2))
    cm_g = confusion_matrix(y, action, labels=[0, 1, 2, 3])[:3]
    _plot_cm(cm_g, cols, LABELS, "End-to-end production decision (test + unseen OOD)", rd / "confusion_end_to_end.png")
    results["end_to_end_confusion"] = {"columns": cols, "rows": LABELS, "matrix": cm_g.tolist()}

    results["ablation_clean"] = policy_ablation(logits, emb, y, kind, cal)
    lh, eh, _ = cache["asr_heavy"]
    results["ablation_asr_heavy"] = policy_ablation(lh, eh, y, kind, cal)

    # reliability diagram (in-domain + OOD, raw vs temperature-scaled)
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    for T, lab in ((1.0, "raw softmax"), (cal.temperature, f"T={cal.temperature:.2f}")):
        p = softmax(logits / T, axis=1); conf, ok = p.max(1), (p.argmax(1) == y)
        bins = np.linspace(0.3, 1, 8); xs, ys = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (conf > lo) & (conf <= hi)
            if s.sum() >= 5: xs.append(conf[s].mean()); ys.append(ok[s].mean())
        ax.plot(xs, ys, "o-", label=f"{lab} (ECE {expected_calibration_error(p, y):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title("Reliability diagram"); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(rd / "reliability.png", dpi=140); plt.close(fig)

    # risk-coverage with OOD counted as errors
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for vname in ("clean", "asr_heavy"):
        lg, em, _ = cache[vname]
        cov, risk = [], []
        for tau in np.linspace(0.34, 0.999, 120):
            dd = decide(lg, em, replace(cal, tau_accept=float(tau), tau_reject=0.0))
            a = dd["accepted"]
            if a.sum() >= 5:
                cov.append(a[inn].mean()); risk.append((dd["top"][a] != y[a]).mean())
        ax.plot(cov, risk, label=vname)
    ax.axhline(0.01, color="gray", ls=":", lw=.8)
    ax.set_xlabel("in-domain coverage (auto-accepted)"); ax.set_ylabel("selective risk (errors incl. OOD accepted)")
    ax.set_title("Risk-coverage"); ax.legend(); fig.tight_layout(); fig.savefig(rd / "risk_coverage.png", dpi=140); plt.close(fig)

    # score distributions
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (nm, sc) in zip(axs, (("1 - P(in-domain top)", msp_score(logits, cal.temperature)), ("Mahalanobis (min d²/dim)", d["maha"]))):
        for k, c in (("in_domain", "tab:green"), ("seen_ood", "tab:orange"), ("unseen_ood", "tab:red")):
            ax.hist(sc[kind == k], bins=30, alpha=.55, label=k, color=c, density=True)
        ax.set_title(nm); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(rd / "ood_scores.png", dpi=140); plt.close(fig)

    # robustness bar chart
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    names = list(results["variants"]); w = .27
    xs = np.arange(len(names))
    ax.bar(xs - w, [results["variants"][n]["in_domain"]["coverage_auto_accept"]["rate"] for n in names], w, label="in-domain coverage")
    ax.bar(xs, [1 - results["variants"][n]["unseen_ood"]["false_accept_(auto_accepted_as_aff_or_neg)"]["rate"] for n in names], w, label="unseen OOD correctly rejected")
    ax.bar(xs + w, [results["variants"][n]["in_domain"]["selective_accuracy"] for n in names], w, label="accepted accuracy")
    ax.set_xticks(xs, names, rotation=15); ax.set_ylim(0, 1.05); ax.legend(fontsize=7, loc="lower left"); ax.set_title("Robustness to ASR noise")
    fig.tight_layout(); fig.savefig(rd / "robustness.png", dpi=140); plt.close(fig)

    # error analysis
    err = df.assign(clean=variants["clean"], pred=[ID2LABEL[i] for i in d["top"]], conf=d["conf"].round(3),
                    reason=d["reason"], accepted=d["accepted"], true=[ID2LABEL[i] for i in y])
    err = err[(err["accepted"] & (d["top"] != y)) | (~err["accepted"] & inn)]
    err[["clean", "true", "pred", "conf", "reason", "kind"]].to_csv(rd / "errors.csv", index=False)

    results["latency_ms"] = benchmark_latency(engine, variants["clean"])
    (rd / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    (rd / "report.md").write_text(render_report(results))
    return results


def benchmark_latency(engine: IntentEngine, texts: list[str], n: int = 300, warmup: int = 20) -> dict:
    """End-to-end single-utterance latency (preprocess + model + decision), batch size 1."""
    raw = [texts[i % len(texts)] for i in range(n + warmup)]
    for t in raw[:warmup]:
        engine.predict(t)
    ts = []
    for t in raw[warmup:]:
        t0 = time.perf_counter(); engine.predict(t); ts.append((time.perf_counter() - t0) * 1000)
    return {"backend": engine.model.backend, "p50": float(np.percentile(ts, 50)),
            "p95": float(np.percentile(ts, 95)), "p99": float(np.percentile(ts, 99)), "mean": float(np.mean(ts))}


def render_report(R: dict) -> str:
    pct = lambda x: f"{100 * x:.1f}%"
    c = R["variants"]["clean"]
    L = ["# Evaluation report", "",
         f"Eval sizes: {R['n']}.  Temperature T={R['calibration']['temperature']:.3f}, "
         f"tau_accept={R['calibration']['tau_accept']:.3f}, tau_reject={R['calibration']['tau_reject']:.3f}, "
         f"tau_maha={R['calibration']['tau_maha']} (distance gate enabled: {R['calibration']['maha_enabled']}, val AUROC {R['calibration']['maha_val_auroc']}).", "",
         f"ECE before/after temperature scaling: {R['calibration']['ece_before_T']:.4f} -> {R['calibration']['ece_after_T']:.4f}", "",
         "## Raw 3-class quality (argmax, unseen templates)", "",
         f"accuracy {pct(c['raw_accuracy'])}, macro-F1 {c['raw_macro_f1']:.3f}", "",
         "| class | precision | recall | F1 |", "|---|---|---|---|"]
    for l in LABELS:
        r = c["raw_report"][l]; L.append(f"| {l} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} |")
    L += ["", "## Production behaviour per input condition", "",
          "| condition | in-domain auto-accept | accepted acc. | unseen-OOD false-accept (95% CI) | seen-OOD false-accept |",
          "|---|---|---|---|---|"]
    for v, V in R["variants"].items():
        u = V["unseen_ood"]["false_accept_(auto_accepted_as_aff_or_neg)"]; s = V["seen_ood"]["false_accept_(auto_accepted_as_aff_or_neg)"]
        L.append(f"| {v} | {pct(V['in_domain']['coverage_auto_accept']['rate'])} | {pct(V['in_domain']['selective_accuracy'])} | "
                 f"{pct(u['rate'])} ({u['k']}/{u['n']}, CI {u['ci95'][0]:.3f}-{u['ci95'][1]:.3f}) | {pct(s['rate'])} ({s['k']}/{s['n']}) |")
    for key, title in (("ablation_clean", "clean input"), ("ablation_asr_heavy", "heavy ASR noise")):
        L += ["", f"## Ablation of OOD layers ({title})", "",
              "| policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |", "|---|---|---|---|---|"]
        for r in R[key]:
            L.append(f"| {r['policy']} | {pct(r['in_domain_coverage'])} | {pct(r['in_domain_selective_acc'])} | {pct(r['seen_ood_false_accept'])} | {pct(r['unseen_ood_false_accept'])} |")
    L += ["", "## OOD detection AUROC / FPR@95TPR (clean)", "", "| scorer | seen-OOD AUROC | seen FPR95 | unseen-OOD AUROC | unseen FPR95 |", "|---|---|---|---|---|"]
    for sc in c["ood_detection"]["seen_ood"]:
        a, b = c["ood_detection"]["seen_ood"][sc], c["ood_detection"]["unseen_ood"][sc]
        L.append(f"| {sc} | {a['auroc']:.3f} | {a['fpr_at_95_tpr']:.3f} | {b['auroc']:.3f} | {b['fpr_at_95_tpr']:.3f} |")
    lat = R["latency_ms"]
    L += ["", f"## Latency ({lat['backend']}, batch=1, 1 CPU thread in this run)", "",
          f"p50 {lat['p50']:.2f} ms, p95 {lat['p95']:.2f} ms, p99 {lat['p99']:.2f} ms", ""]
    return "\n".join(L)
