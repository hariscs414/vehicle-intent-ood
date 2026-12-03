# Evaluation report

Eval sizes: {'in_domain': 412, 'seen_ood': 80, 'unseen_ood': 210}.  Temperature T=1.039, tau_accept=0.976, tau_reject=0.640, tau_maha=9.714642524719238 (distance gate enabled: True, val AUROC 0.9840263600873894).

ECE before/after temperature scaling: 0.0143 -> 0.0199

## Raw 3-class quality (argmax, unseen templates)

accuracy 94.9%, macro-F1 0.953

| class | precision | recall | F1 |
|---|---|---|---|
| affirmative | 0.976 | 0.927 | 0.951 |
| negative | 0.908 | 0.974 | 0.940 |
| out_of_domain | 0.987 | 0.950 | 0.968 |

## Production behaviour per input condition

| condition | in-domain auto-accept | accepted acc. | unseen-OOD false-accept (95% CI) | seen-OOD false-accept |
|---|---|---|---|---|
| clean | 33.7% | 100.0% | 0.0% (0/210, CI 0.000-0.018) | 0.0% (0/80) |
| asr_light | 31.6% | 100.0% | 0.0% (0/210, CI 0.000-0.018) | 0.0% (0/80) |
| asr_heavy | 26.7% | 100.0% | 0.0% (0/210, CI 0.000-0.018) | 0.0% (0/80) |
| char_noise_indep | 24.5% | 100.0% | 0.0% (0/210, CI 0.000-0.018) | 0.0% (0/80) |

## Ablation of OOD layers (clean input)

| policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |
|---|---|---|---|---|
| A. standard 2-class argmax (no OOD handling) | 100.0% | 94.9% | 100.0% | 100.0% |
| B. 2-class + softmax threshold | 50.2% | 100.0% | 0.0% | 0.5% |
| C. 3-class with dedicated OOD class | 99.8% | 95.1% | 5.0% | 0.0% |
| D. C + calibrated confidence gate | 33.7% | 100.0% | 0.0% | 0.0% |
| E. D + Mahalanobis gate | 33.7% | 100.0% | 0.0% | 0.0% |
| F. E + P(OOD) gate (full system) | 33.7% | 100.0% | 0.0% | 0.0% |

## Ablation of OOD layers (heavy ASR noise)

| policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |
|---|---|---|---|---|
| A. standard 2-class argmax (no OOD handling) | 100.0% | 89.8% | 100.0% | 100.0% |
| B. 2-class + softmax threshold | 47.3% | 100.0% | 0.0% | 3.3% |
| C. 3-class with dedicated OOD class | 94.2% | 92.3% | 17.5% | 9.0% |
| D. C + calibrated confidence gate | 26.7% | 100.0% | 0.0% | 0.0% |
| E. D + Mahalanobis gate | 26.7% | 100.0% | 0.0% | 0.0% |
| F. E + P(OOD) gate (full system) | 26.7% | 100.0% | 0.0% | 0.0% |

## OOD detection AUROC / FPR@95TPR (clean)

| scorer | seen-OOD AUROC | seen FPR95 | unseen-OOD AUROC | unseen FPR95 |
|---|---|---|---|---|
| 1-MSP(2-class) | 0.922 | 0.316 | 0.916 | 0.345 |
| energy | 0.997 | 0.000 | 1.000 | 0.000 |
| P(OOD class) | 0.998 | 0.002 | 1.000 | 0.000 |
| mahalanobis | 1.000 | 0.000 | 0.998 | 0.000 |

## Latency (onnx, batch=1, 1 CPU thread in this run)

p50 27.88 ms, p95 44.89 ms, p99 56.24 ms
