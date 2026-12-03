from vehicle_intent.augmentation import (ASRNoiser, OODSynthesizer, PROTECTED, build_vocab,
                                         independent_char_noise, phonetic_key)
from vehicle_intent.preprocessing import clean_asr_text


def test_phonetic_key_groups_homophones():
    assert phonetic_key("car") == phonetic_key("kar")
    assert phonetic_key("truck") == phonetic_key("track")
    assert phonetic_key("car") != phonetic_key("bike")


def test_noiser_never_deletes_or_flips_polarity_words():
    n = ASRNoiser(build_vocab(["no i don't own a car", "i own a bike only"]), seed=3)
    for _ in range(1000):
        out = set(n("no i don't own a car", level=0.9).split())
        assert out & {"no", "know", "now"}, out                   # polarity-preserving variants only
        assert out & {"don't", "dont", "don"}, out
        assert "only" in n("i own a bike only", level=0.9).split()


def test_noiser_changes_text_and_is_seeded():
    v = build_vocab(["i have a car", "i own a truck"])
    a = [ASRNoiser(v, seed=1)("i have a car and i own a truck", 0.5) for _ in range(5)]
    b = [ASRNoiser(v, seed=1)("i have a car and i own a truck", 0.5) for _ in range(5)]
    assert a == b
    assert any(x != "i have a car and i own a truck" for x in a)


def test_noiser_output_nonempty():
    n = ASRNoiser(build_vocab([]), seed=0)
    for _ in range(200):
        assert n("yes", 0.9).strip()


def test_ood_synth_never_contains_polarity_words():
    toks = {t for s in OODSynthesizer(0).sample(500) for t in clean_asr_text(s).split()}
    assert not (toks & PROTECTED)


def test_independent_noise_differs_from_input():
    assert independent_char_noise("i own a truck", 0.5, seed=1) != "i own a truck"
