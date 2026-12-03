"""Executes the REAL transformer code path (train -> calibrate -> save/load -> ONNX int8 -> serve)
with a tiny offline BERT. Skipped automatically if torch/transformers/onnx aren't installed."""
import numpy as np
import pytest

pytest.importorskip("torch"); pytest.importorskip("transformers")
pytest.importorskip("onnx"); pytest.importorskip("onnxruntime")

from vehicle_intent.data import build_synthetic_dataset  # noqa: E402
from vehicle_intent.engine import IntentEngine  # noqa: E402
from vehicle_intent.export import export_and_calibrate  # noqa: E402
from vehicle_intent.pipeline import clean_all  # noqa: E402
from vehicle_intent.tiny_bert import make_tiny_bert  # noqa: E402
from vehicle_intent.training import train_transformer  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("tf")
    sets = build_synthetic_dataset(seed=5, variants_per_template=4)
    bert = make_tiny_bert(root / "bert", [t for d in sets.values() for t in clean_all(d["text"])])
    train_transformer(sets, root / "art", model_name=str(bert), epochs=3, lr=1e-3, batch_size=32)
    return sets, root


def test_train_save_load_roundtrip(trained):
    sets, root = trained
    e = IntentEngine.load(root / "art")
    assert e.model.backend == "transformer" and e.cal.maha_val_auroc is not None
    r = e.predict("yes i do own a honda")
    assert {"predicted_class", "confidence_score", "requires_fallback"} <= set(r)
    assert e.predict("")["requires_fallback"]


def test_onnx_int8_matches_torch(trained):
    sets, root = trained
    export_and_calibrate(str(root / "art"), str(root / "onnx"), sets)
    e_t, e_o = IntentEngine.load(root / "art"), IntentEngine.load(root / "onnx")
    assert e_o.model.backend == "onnx"
    va = clean_all(sets["val"]["text"])[:80]
    lt, _ = e_t.model.forward_batch(va)
    lo, _ = e_o.model.forward_batch(va)
    assert (lt.argmax(1) == lo.argmax(1)).mean() >= 0.95
    assert np.abs(lt - lo).max() < 0.5
    batch = e_o.predict_batch(["yes", "no i only ride a bike to work every day", "", "what do you mean"])
    assert len(batch) == 4 and batch[2]["reason"] == "empty_input"
