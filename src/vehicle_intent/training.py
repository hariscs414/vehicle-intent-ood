"""Fine-tuning loop for the transformer backend.

Training strategy
-----------------
* Loss: cross-entropy over {affirmative, negative, OOD} with
    - inverse-frequency class weights (OOD proportion is a deployment guess, not a constant),
    - label smoothing 0.05 -> less over-confident logits, which directly helps threshold-based OOD rejection.
* Online augmentation: EVERY epoch each sentence is re-noised with fresh ASR perturbations
  (p_aug of samples) and fresh synthetic OOD samples are drawn (outlier exposure) -> the model
  never sees the same corrupted string twice and cannot memorise a noise table.
* Optimiser: AdamW, lr 5e-5 encoder / 10x on the head, wd 0.01, 10% linear warm-up then linear decay,
  grad-clip 1.0, fp16 autocast on CUDA.
* Model selection: best macro-F1 on a validation set containing clean + noisy text AND OOD families
  that never occur in training; early stopping with patience.
"""
from __future__ import annotations

import copy
import math
import random
import contextlib

import numpy as np
from sklearn.metrics import f1_score

from .augmentation import OODSynthesizer
from .pipeline import _calibrate_and_save, clean_all, make_noiser, noisy_copy
from .preprocessing import clean_asr_text


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def train_transformer(sets, out, model_name="distilbert-base-uncased", epochs=6, batch_size=32, lr=5e-5,
                      max_len=32, seed=0, use_maha=True, ood_ratio=0.15, p_aug=0.6, patience=2,
                      label_smoothing=0.05):
    import torch
    from transformers import get_linear_schedule_with_warmup
    from .models.transformer import TransformerIntentModel

    set_seed(seed)
    rng = random.Random(seed)
    tr, va = sets["train"], sets["val"]
    tr_clean, y = clean_all(tr["text"]), tr["label"].to_numpy()
    noiser, synth = make_noiser(tr_clean, seed), OODSynthesizer(seed)
    va_clean = clean_all(va["text"]); y_va = va["label"].to_numpy()
    va_texts = va_clean + noisy_copy(va_clean, make_noiser(tr_clean, seed + 777), 0.2)
    y_va2 = np.r_[y_va, y_va]

    model = TransformerIntentModel(model_name, max_len).build()
    net, dev = model.net, model.device
    n_syn = int(ood_ratio * len(tr_clean))
    counts = np.bincount(np.r_[y, np.full(n_syn, 2)], minlength=3).astype(float)
    weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float, device=dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights, label_smoothing=label_smoothing)

    head = [p for n, p in net.named_parameters() if n.startswith("head")]
    body = [p for n, p in net.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": lr * 10}], weight_decay=0.01)
    steps = epochs * math.ceil((len(tr_clean) + n_syn) / batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    use_amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        texts, labels = [], []
        for t, lab in zip(tr_clean, y):                                   # fresh noise every epoch
            if rng.random() < p_aug:
                t = clean_asr_text(noiser(t)) or t
            texts.append(t); labels.append(int(lab))
        texts += [clean_asr_text(s) or s for s in synth.sample(n_syn)]    # fresh outliers every epoch
        labels += [2] * n_syn
        order = list(range(len(texts))); rng.shuffle(order)

        net.train(); tot = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = model.tokenize([texts[j] for j in idx]).to(dev)
            tgt = torch.tensor([labels[j] for j in idx], device=dev)
            ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if use_amp else contextlib.nullcontext()
            with ctx:
                logits, _ = net(enc["input_ids"], enc["attention_mask"])
                loss = loss_fn(logits.float(), tgt)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(idx)

        logits, _ = model.forward_batch(va_texts)
        f1 = f1_score(y_va2, logits.argmax(1), average="macro")
        print(f"epoch {ep + 1}/{epochs}  train_loss {tot / len(order):.4f}  val_macro_f1 {f1:.4f}", flush=True)
        if f1 > best_f1:
            best_f1, bad = f1, 0
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in net.state_dict().items()})
        else:
            bad += 1
            if bad >= patience:
                print("early stopping"); break

    net.load_state_dict(best_state)
    # Mahalanobis statistics are computed on clean + one noisy copy of the training set
    cal_texts = tr_clean + noisy_copy(tr_clean, noiser)
    cal_labels = np.r_[y, y]
    return _calibrate_and_save(model, sets, cal_texts, cal_labels, out, use_maha, seed)
