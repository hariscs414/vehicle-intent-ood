"""torch checkpoint -> ONNX fp32 -> int8 dynamic quantisation -> re-calibration -> parity check."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .engine import IntentEngine
from .models.onnx_model import ONNXIntentModel
from .pipeline import _calibrate_and_save, clean_all


def export_and_calibrate(artifact: str, out: str, sets) -> IntentEngine:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    eng = IntentEngine.load(artifact)
    if eng.model.backend != "transformer":
        raise ValueError("export-onnx needs a trained 'transformer' artifact")
    m = Path(out) / "model"
    m.mkdir(parents=True, exist_ok=True)
    fp32, int8 = m / "model.fp32.onnx", m / "model.int8.onnx"
    eng.model.export_onnx(fp32)
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    eng.model.tokenizer.save_pretrained(m)
    (m / "onnx_meta.json").write_text(json.dumps({"file": "model.int8.onnx", "max_len": eng.model.max_len}))

    qmodel = ONNXIntentModel.load(m)
    tr = sets["train"]
    new = _calibrate_and_save(qmodel, sets, clean_all(tr["text"]), tr["label"].to_numpy(), out,
                              use_maha=True)   # re-fit T / thresholds for the quantised model
    va = clean_all(sets["val"]["text"])
    l_ref, _ = eng.model.forward_batch(va)
    l_q, _ = qmodel.forward_batch(va)
    parity = {"argmax_agreement_fp32_vs_int8": float((l_ref.argmax(1) == l_q.argmax(1)).mean()),
              "max_abs_logit_diff": float(np.abs(l_ref - l_q).max()),
              "size_mb_fp32": fp32.stat().st_size / 1e6, "size_mb_int8": int8.stat().st_size / 1e6}
    Path(out, "parity.json").write_text(json.dumps(parity, indent=2))
    print(parity)
    return new
