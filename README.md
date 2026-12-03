# Vehicle-Ownership Intent Classification with OOD Rejection (ASR text)

End-to-end pipeline that classifies answers to **"Do you own a vehicle?"** into
**affirmative / negative / out-of-domain (OOD)**, designed so that **an OOD utterance cannot silently become a "yes" or a "no"**.

`ASR cleaning → ASR-error augmentation → DistilBERT fine-tuning → layered OOD defence → calibrated thresholds → ONNX int8 serving → evaluation`

## Results at a glance

Shipped model: **DistilBERT-base-uncased, fine-tuned, exported to ONNX int8 (67 MB)**.
Evaluated on held-out templates (412 in-domain, 80 seen-type OOD) and 210 OOD utterances from families never used anywhere before the final evaluation.

| Metric (clean input) | TF-IDF + LR baseline | **DistilBERT (ONNX int8)** |
|---|---|---|
| Raw 3-class accuracy / macro-F1 | 89.6% / 0.870 | **94.9% / 0.953** |
| Unseen-OOD false-accept (OOD → yes/no) | 0.5% (1/210) | **0.0% (0/210)** |
| Seen-type OOD false-accept | 0.0% (0/80) | **0.0% (0/80)** |
| Accuracy of auto-accepted answers | 100% | **100%** |
| In-domain auto-accept rate | 66.5% | 33.7% |
| Unseen-OOD false-accept, heavy ASR noise | 1.9% (4/210) | **0.0% (0/210)** |
| Latency p50 / p99, batch 1, 1 CPU thread | ~8.5 / ~18 ms* | ~24-28 / ~49-56 ms* |

\*Measured on the same Windows laptop CPU. An earlier ONNX run on that machine gave p50 12-14 ms, so treat these as ranges; they vary with machine load.

**How to read this honestly.** The transformer is clearly better at understanding the answer (macro-F1 0.953 vs 0.870) and
leaks no OOD even under heavy ASR noise. It is also deliberately conservative: only 33.7% of valid answers are auto-accepted;
the rest go to a cheap "just to confirm…" re-prompt. The baseline auto-accepts more, but it is the weaker classifier and leaks a small
amount of OOD. The accept rate is a tunable operating point (§7), not a fixed property of the model.
**All numbers are from a synthetic dataset (see below) and will be optimistic relative to real call data.**

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: python -m venv venv ; venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
python -m pytest -q                                      # 45 tests
```
```bash
python -m vehicle_intent prepare-data                                                    # builds data/processed/*.csv
python -m vehicle_intent train --backend sklearn --out artifacts/sklearn                 # baseline, seconds
python -m vehicle_intent evaluate --artifact artifacts/sklearn --report-dir reports/sklearn
python -m vehicle_intent train --backend transformer --out artifacts/distilbert          # fine-tune DistilBERT
python -m vehicle_intent export-onnx --artifact artifacts/distilbert --out artifacts/distilbert_onnx
python -m vehicle_intent evaluate --artifact artifacts/distilbert_onnx --report-dir reports/distilbert_onnx
python -m vehicle_intent benchmark --artifact artifacts/distilbert_onnx
python -m vehicle_intent predict --artifact artifacts/distilbert_onnx "yes i own a honda" "what do you mean by vehicle"
```
`make data | baseline | transformer | onnx | test | demo` wrap the same commands on Linux/macOS.
`notebooks/walkthrough.ipynb` runs the flow step by step. If you have the real dataset: `python -m vehicle_intent prepare-data --csv data/raw/dataset.csv`
(columns `text,label`; labels affirmative/negative/out_of_domain).

## Dataset: assumption

The task refers to "the provided dataset", which I did not receive. I therefore built a **template-grammar dataset** and a loader for the real CSV.
The generator is designed to expose generalisation failures rather than hide them:

* **Template-level splits.** Val/test phrasings are never seen in training; leakage is unit-tested.
  Train / val / test hold 51+48 / 14+15 / 11+11 affirmative+negative templates (1628 / 700 / 492 rows).
* **OOD split into disjoint families.** *Train* families are seen by the model; *val* families (banking, food, small talk) are used only to
  calibrate thresholds; *test-unseen* families (medical, tech support, other languages incl. romanised Urdu/Hindi, unseen vehicle-adjacent and
  clarifying questions) are never used before the final evaluation.
* Hard cases are included: self-corrections ("no no sorry yes i do"), "car **and** a motorcycle", leases/rentals/borrowed cars, vehicle-themed OOD.

**Label policy:** owns a personal car/truck/SUV → affirmative (any one suffices); leases / borrows / rents / company car / only a bike or
motorcycle / no vehicle → negative; clarifying questions, unrelated or vehicle-adjacent statements, ASR gibberish → OOD. For self-corrections the last stated intent wins.

## 1. Data preparation

**ASR artefacts** (`preprocessing.py`, idempotent, unit-tested)

| Artefact | Handling | Rationale |
|---|---|---|
| Case / punctuation | lower-case, strip punctuation | ASR output is bare; normalise toward that distribution instead of restoring punctuation |
| Vocal fillers `uh um hmm er` | removed | non-semantic |
| Lexical fillers `like, you know, well, i mean` | kept | ambiguous; handled through augmentation |
| Stutters `i i have a a car` | collapsed | |
| Cut-off fragments, `[noise]`, `<unk>` | dropped | |
| Elongation `yesss` | collapsed | |
| Missing apostrophes `dont`, `ive` | restored | keeps polarity token canonical |
| Backchannels `uh-huh` / `uh-uh` | mapped to `yeah` / `nope` (whole utterance only) | they carry polarity |
| Polarity words `no / not / never / don't` | never touched | |

**ASR-error simulation** (`augmentation.py`): curated near-homophones (`car→card`, `truck→track`, `no→know`), data-driven phonetic neighbours
(Metaphone-style key over the vocabulary), orthographic-phonetic rewrites, and structural errors (word merge/split, stutter, filler insertion, truncation).
Polarity tokens are never deleted or truncated, only swapped for polarity-preserving variants, so augmentation does not inject label noise (tested).
Noise is applied freshly every epoch.

**OOD synthesis (outlier exposure):** 15% extra synthetic OOD per epoch: pseudo-word gibberish, word salad, function-word fragments, digit strings,
laughter, and "vehicle keyword + unrelated words" so the model cannot fire on vehicle vocabulary alone.

## 2. Model selection and training

| Candidate | Params | Verdict |
|---|---|---|
| TF-IDF + LR | ~0 | baseline; cannot generalise negation / lease / rent semantics to new phrasings |
| ELECTRA-small | 14 M | fastest transformer; fallback if the latency budget is very tight |
| MiniLM-L12 | 33 M | strong accuracy/latency; second choice |
| **DistilBERT-base-uncased** | 66 M | **chosen**: uncased matches ASR text, 6 layers, stable fine-tuning, simple ONNX export |
| BERT/RoBERTa-base, LLMs | 110 M+ | latency cost not justified for ≤15-token utterances |

* **Architecture:** encoder → masked mean-pool → dropout 0.1 → linear(3). The pooled vector is reused as the embedding for distance-based OOD scoring. `max_len=32`.
* **Loss:** cross-entropy with inverse-frequency class weights and **label smoothing 0.05** (curbs over-confident logits, which helps threshold-based rejection).
* **Training:** AdamW, lr 5e-5 (10× on the head), weight decay 0.01, 10% warm-up + linear decay, grad-clip 1.0, batch 32, ≤6 epochs, seeded.
* **Model selection:** best macro-F1 on a validation set of clean + noisy text including OOD families absent from training; early stopping (patience 2).
  In the shipped run validation macro-F1 peaked at epoch 1 (0.878) and training stopped after epoch 3, i.e. the model starts overfitting to training templates quickly.

## 3. OOD detection strategy

A plain softmax classifier is confidently wrong off-distribution, so no single mechanism is trusted. **Four layers; any one can block a false affirmative/negative:**

1. **Dedicated OOD class** trained on real + synthetic outliers: handles known kinds of OOD (clarifications, chit-chat, gibberish).
2. **Calibrated confidence gate:** temperature scaling on validation, then `confidence ≥ τ_accept`. τ_accept is the smallest threshold whose
   *selective risk* (errors among auto-accepted answers, **counting accepted OOD as errors**) is ≤ 1% on validation, which contains OOD families the model never trained on.
3. **Mahalanobis distance** of the sentence embedding to the in-domain class clusters (tied covariance, Ledoit-Wolf shrinkage). It catches novel OOD where the
   classifier head extrapolates confidently. It must earn its place: it is enabled only if its validation AUROC ≥ 0.65. For DistilBERT embeddings it passes (val AUROC 0.984);
   for the TF-IDF baseline it fails (0.31) and is switched off automatically.
4. **Structural guard:** empty or noise-only input after cleaning goes straight to OOD + fallback.

There is also a calibrated **P(OOD) gate** (`τ_ood`), which blocks inputs where the OOD class holds a non-trivial share of probability even when another class is the argmax.

**Why OOD cannot become affirmative/negative.** `requires_fallback = false` requires *all* of: top class ≠ OOD, P(OOD) below its gate, embedding within the in-domain
distance bound, and calibrated confidence ≥ τ_accept. Ablation on the shipped model (clean input):

| Policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |
|---|---|---|---|---|
| A. Standard 2-class classifier | 100% | 94.9% | 100% | 100% |
| B. A + softmax threshold | 50.2% | 100% | 0.0% | 0.5% |
| C. Dedicated OOD class only | 99.8% | 95.1% | 5.0% | 0.0% |
| **D-F. C + calibrated gate + Mahalanobis + P(OOD) (shipped)** | 33.7% | **100%** | **0.0%** | **0.0%** |

Under **heavy ASR noise** the layers matter more: the OOD class alone leaks 17.5% (seen) / 9.0% (unseen) of OOD and accepted accuracy drops to 92.3%;
the full system leaks 0% / 0% and keeps accepted accuracy at 100%.
OOD-detection AUROC (unseen families): plain 2-class MSP 0.916; energy 1.000; P(OOD) 1.000; Mahalanobis 0.998.
On this data the Mahalanobis and P(OOD) gates add no measurable gain on top of the confidence gate (rows D, E, F are identical); they are kept as defence in depth
for real data, where OOD is less cleanly separable.

## 4. Production inference

```python
from vehicle_intent.engine import IntentEngine
engine = IntentEngine.load("artifacts/distilbert_onnx")
engine.predict("yes i own a honda")        # raw ASR string -> dict; predict_json() -> str; predict_batch([...])
```
```json
{"predicted_class": "affirmative", "confidence_score": 0.9893, "requires_fallback": false,
 "reason": "accepted", "raw_top_class": "affirmative",
 "probabilities": {"affirmative": 0.9893, "negative": 0.0037, "out_of_domain": 0.0069},
 "mahalanobis": 0.4277, "cleaned_text": "yes i own a honda", "latency_ms": 26.7}
```

**Thresholding logic** (one code path shared with `evaluate.py`; thresholds are fitted on validation and stored in `engine.json`, never hand-set).
Shipped values: T = 1.039, τ_accept = 0.976, τ_reject = 0.640, τ_maha = 9.71.

| Condition | `predicted_class` | `requires_fallback` | `reason` |
|---|---|---|---|
| empty / noise-only | out_of_domain | **true** | empty_input |
| top class = OOD | out_of_domain | **true** | ood_class |
| embedding far from in-domain data | out_of_domain | **true** | far_from_training_data |
| P(OOD) ≥ τ_ood | out_of_domain | **true** | ood_probability |
| confidence < τ_reject | out_of_domain | **true** | low_confidence |
| τ_reject ≤ confidence < τ_accept | top class | **true** (re-prompt: "just to confirm, do you own a vehicle?") | uncertain_confirm |
| confidence ≥ τ_accept, all gates pass | affirmative / negative | **false** | accepted |

`confidence_score` is the temperature-scaled probability of the model's top class; `predicted_class` is the **gated** decision. Downstream systems should act on
`predicted_class` only when `requires_fallback` is false.

## 5. Evaluation and robustness

Reported for four input conditions (clean, light ASR noise, heavy ASR noise, and independent character noise from a family not used in training, to avoid circularity):

| Condition | In-domain auto-accept | Accepted accuracy | Unseen-OOD false-accept | Seen-OOD false-accept |
|---|---|---|---|---|
| clean | 33.7% | 100.0% | 0.0% (0/210) | 0.0% (0/80) |
| asr_light | 31.6% | 100.0% | 0.0% (0/210) | 0.0% (0/80) |
| asr_heavy | 26.7% | 100.0% | 0.0% (0/210) | 0.0% (0/80) |
| char_noise_indep | 24.5% | 100.0% | 0.0% (0/210) | 0.0% (0/80) |

Safety holds under noise; coverage degrades (more answers are routed to the confirm step). Raw per-class results (argmax, unseen templates):
affirmative P/R/F1 0.976 / 0.927 / 0.951; negative 0.908 / 0.974 / 0.940; OOD 0.987 / 0.950 / 0.968.
Calibration: ECE 0.0143 → 0.0199 after temperature scaling (T ≈ 1.04, the model was already well calibrated, so scaling did not help here).

Full outputs in `reports/distilbert_onnx/`: `report.md`, `metrics.json`, confusion matrices, reliability diagram, risk-coverage curve, OOD score histograms, robustness plot, `errors.csv`.

![](reports/distilbert_onnx/confusion_end_to_end.png)

## 6. Latency vs accuracy trade-offs

* **ONNX Runtime + int8 dynamic quantisation** (no torch at serving time): model size 266 MB → 67 MB; argmax agreement with fp32 is 98.4% (max logit drift ≈ 1.0).
  Because quantisation shifts logits, `export-onnx` **re-fits temperature and thresholds on the quantised model**, and the reported results are for the int8 model.
* Latency includes cleaning and tokenisation, batch size 1, one CPU thread: p50 ≈ 24-28 ms, p99 ≈ 49-56 ms in the final run (12-14 ms p50 in an earlier run on the same laptop). The TF-IDF baseline is faster (~8.5 ms p50 on the same laptop) but is the weaker classifier.
* A smaller encoder (ELECTRA-small / MiniLM) lowers latency at some cost in robustness to noisy phrasing; a larger one does the opposite.
* Because rejection is threshold-based, **accuracy loss appears as more fallbacks (lower coverage), not more wrong answers**. This is a deliberate, tunable trade.

## 7. Choosing the operating point

τ_accept targets ≤1% selective risk on validation (`--target-risk`). A higher risk target raises auto-accept and sends fewer calls to the confirm step; a lower one does the opposite.
`python -m vehicle_intent recalibrate --artifact <dir> --target-risk 0.03` refits only the thresholds in seconds, with no retraining. The operating point is a business
decision (cost of a re-prompt vs cost of a wrong answer) and should be chosen on validation data, never tuned against the test set.

## 8. Limitations and next steps

* **Synthetic, templated data.** Numbers are optimistic. Because test items cluster by template, the effective sample size is closer to the number of templates than the number of rows, so the confidence intervals in the reports are too narrow.
  First action on real data: `prepare-data --csv …`, then read `errors.csv`.
* **Affirmative recall is 92.7%.** Some affirmatives from unseen phrasings are classified as negative; thresholds route most of these to the confirm step, but
  the root fix is more diverse training data.
* **Low auto-accept (33.7%).** The system is safety-first; see §7 for the dial and `risk_coverage.png` for the trade-off curve.
* **Calibration was fitted on a modest validation set.** Earlier iterations with fewer validation templates produced unstable thresholds; expanding the template bank fixed this, which illustrates how sensitive threshold selection is to calibration-set diversity.
* Next: TTS→ASR round-trip data for real acoustic confusions; use ASR n-best lists / word confidences as features; conformal calibration for guarantees on selective risk;
  active learning on `uncertain_confirm` traffic; shadow-mode drift monitoring of the fallback rate and Mahalanobis distribution.

## Repository layout

```
src/vehicle_intent/   preprocessing · augmentation · data · models/{sklearn,transformer,onnx} · training · ood · engine · evaluate · export · cli
tests/                preprocessing, augmentation safety, no-leakage, decision policy, engine contract, transformer + ONNX smoke (45 tests)
notebooks/            walkthrough.ipynb
data/processed/       generated train / val / test / test_ood_unseen CSVs
reports/              evaluation reports and figures (baseline + DistilBERT ONNX)
artifacts/            trained engines (baseline shipped; DistilBERT ONNX provided separately, see below)
```
