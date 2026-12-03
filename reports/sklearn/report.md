# Evaluation report

Eval sizes: {'in_domain': 412, 'seen_ood': 80, 'unseen_ood': 210}.  Temperature T=1.478, tau_accept=0.936, tau_reject=0.700, tau_maha=None (distance gate enabled: False, val AUROC 0.30894532788940227).

ECE before/after temperature scaling: 0.0625 -> 0.0297

## Raw 3-class quality (argmax, unseen templates)

accuracy 89.6%, macro-F1 0.870

| class | precision | recall | F1 |
|---|---|---|---|
| affirmative | 0.949 | 0.936 | 0.943 |
| negative | 0.914 | 0.885 | 0.899 |
| out_of_domain | 0.730 | 0.812 | 0.769 |

## Production behaviour per input condition

| condition | in-domain auto-accept | accepted acc. | unseen-OOD false-accept (95% CI) | seen-OOD false-accept |
|---|---|---|---|---|
| clean | 66.5% | 100.0% | 0.5% (1/210, CI 0.001-0.026) | 0.0% (0/80) |
| asr_light | 60.9% | 100.0% | 1.0% (2/210, CI 0.003-0.034) | 0.0% (0/80) |
| asr_heavy | 53.6% | 100.0% | 1.9% (4/210, CI 0.007-0.048) | 0.0% (0/80) |
| char_noise_indep | 54.9% | 100.0% | 1.0% (2/210, CI 0.003-0.034) | 0.0% (0/80) |

## Ablation of OOD layers (clean input)

| policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |
|---|---|---|---|---|
| A. standard 2-class argmax (no OOD handling) | 100.0% | 96.4% | 100.0% | 100.0% |
| B. 2-class + softmax threshold | 69.2% | 100.0% | 23.8% | 8.1% |
| C. 3-class with dedicated OOD class | 94.2% | 96.9% | 18.8% | 21.0% |
| D. C + calibrated confidence gate | 66.5% | 100.0% | 0.0% | 0.5% |
| E. D + Mahalanobis gate | 66.5% | 100.0% | 0.0% | 0.5% |
| F. E + P(OOD) gate (full system) | 66.5% | 100.0% | 0.0% | 0.5% |

## Ablation of OOD layers (heavy ASR noise)

| policy | in-domain coverage | accepted acc. | seen-OOD false-accept | unseen-OOD false-accept |
|---|---|---|---|---|
| A. standard 2-class argmax (no OOD handling) | 100.0% | 93.9% | 100.0% | 100.0% |
| B. 2-class + softmax threshold | 63.3% | 100.0% | 20.0% | 4.3% |
| C. 3-class with dedicated OOD class | 90.8% | 97.3% | 18.8% | 20.5% |
| D. C + calibrated confidence gate | 53.6% | 100.0% | 0.0% | 1.9% |
| E. D + Mahalanobis gate | 53.6% | 100.0% | 0.0% | 1.9% |
| F. E + P(OOD) gate (full system) | 53.6% | 100.0% | 0.0% | 1.9% |

## OOD detection AUROC / FPR@95TPR (clean)

| scorer | seen-OOD AUROC | seen FPR95 | unseen-OOD AUROC | unseen FPR95 |
|---|---|---|---|---|
| 1-MSP(2-class) | 0.778 | 0.432 | 0.844 | 0.357 |
| energy | 0.956 | 0.158 | 0.968 | 0.133 |
| P(OOD class) | 0.984 | 0.100 | 0.974 | 0.124 |
| mahalanobis | 0.612 | 0.942 | 0.304 | 1.000 |

## Latency (sklearn, batch=1, 1 CPU thread in this run)

p50 10.53 ms, p95 19.58 ms, p99 30.62 ms
