import json
import numpy as np
import pytest
from vehicle_intent.engine import Calibration, IntentEngine, decide
from vehicle_intent.ood import Mahalanobis
from vehicle_intent.data import build_synthetic_dataset
from vehicle_intent.pipeline import train_sklearn

REQUIRED = {"predicted_class", "confidence_score", "requires_fallback"}


# ---- pure decision-policy tests (no model needed) --------------------------------------
def _logits(p):  # logits whose softmax == p at T=1
    return np.log(np.array([p], float))


CAL = Calibration(temperature=1.0, tau_accept=0.9, tau_reject=0.6)


def test_confident_in_domain_is_accepted():
    d = decide(_logits([0.95, 0.03, 0.02]), None, CAL)
    assert d["accepted"][0] and not d["requires_fallback"][0] and d["final"][0] == 0


def test_ood_class_always_falls_back_even_if_very_confident():
    d = decide(_logits([0.01, 0.01, 0.98]), None, CAL)
    assert d["final"][0] == 2 and d["requires_fallback"][0] and d["reason"][0] == "ood_class"


def test_uncertain_band_returns_top_class_but_requires_confirmation():
    d = decide(_logits([0.75, 0.2, 0.05]), None, CAL)
    assert d["final"][0] == 0 and d["requires_fallback"][0] and d["reason"][0] == "uncertain_confirm"


def test_low_confidence_is_treated_as_ood():
    d = decide(_logits([0.45, 0.35, 0.20]), None, CAL)
    assert d["final"][0] == 2 and d["requires_fallback"][0] and d["reason"][0] == "low_confidence"


def test_distance_gate_overrides_a_confident_prediction():
    rng = np.random.RandomState(0)
    emb = np.r_[rng.randn(50, 4) + 5, rng.randn(50, 4) - 5]
    y = np.r_[np.zeros(50, int), np.ones(50, int)]
    cal = Calibration(1.0, 0.9, 0.6, tau_maha=3.0, maha_enabled=True, maha=Mahalanobis.fit(emb, y))
    far = np.full((1, 4), 40.0)
    d = decide(_logits([0.99, 0.005, 0.005]), far, cal)         # model says "affirmative, 99%"
    assert d["requires_fallback"][0] and d["final"][0] == 2 and d["reason"][0] == "far_from_training_data"


def test_pood_gate_blocks_confident_class_with_hidden_ood_mass():
    cal = Calibration(1.0, 0.8, 0.5, tau_ood=0.15)
    d = decide(_logits([0.82, 0.01, 0.17]), None, cal)          # top=affirmative 82% but P(OOD)=17%
    assert d["requires_fallback"][0] and d["final"][0] == 2 and d["reason"][0] == "ood_probability"
    d2 = decide(_logits([0.90, 0.05, 0.05]), None, cal)         # P(OOD)=5% -> passes the gate
    assert d2["accepted"][0] and d2["final"][0] == 0


def test_pood_gate_off_by_default():
    d = decide(_logits([0.82, 0.01, 0.17]), None, Calibration(1.0, 0.8, 0.5))
    assert d["accepted"][0]


# ---- integration with a real (baseline) model ---------------------------------------------
@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    sets = build_synthetic_dataset(seed=3, variants_per_template=6)
    return train_sklearn(sets, tmp_path_factory.mktemp("art"))


def test_payload_schema_and_json_serialisable(engine):
    r = engine.predict("yes i own a honda civic")
    assert REQUIRED <= set(r)
    assert isinstance(r["requires_fallback"], bool) and 0.0 <= r["confidence_score"] <= 1.0
    json.dumps(r)
    assert json.loads(engine.predict_json("no"))["predicted_class"] in {"affirmative", "negative", "out_of_domain"}


@pytest.mark.parametrize("bad", ["", "   ", "uh um", "[noise]", None])
def test_empty_or_noise_only_input_falls_back(engine, bad):
    r = engine.predict(bad)
    assert r["predicted_class"] == "out_of_domain" and r["requires_fallback"] and r["reason"] == "empty_input"


def test_gibberish_never_auto_accepted(engine):
    for s in ["blah ka sho tun", "purple window seven", "the and of", "one two three four five"]:
        assert engine.predict(s)["requires_fallback"], s


def test_batch_matches_single(engine):
    texts = ["yes i do", "what do you mean", "", "no i take the bus"]
    batch = engine.predict_batch(texts)
    for t, b in zip(texts, batch):
        s = engine.predict(t)
        assert (s["predicted_class"], s["requires_fallback"]) == (b["predicted_class"], b["requires_fallback"])


def test_save_load_roundtrip(engine, tmp_path):
    engine.save(tmp_path)
    e2 = IntentEngine.load(tmp_path)
    for t in ["yes i do", "what is this about", "no i only ride a bike"]:
        a, b = engine.predict(t), e2.predict(t)
        assert a["predicted_class"] == b["predicted_class"] and abs(a["confidence_score"] - b["confidence_score"]) < 1e-6
