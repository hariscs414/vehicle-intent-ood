from vehicle_intent.data import build_synthetic_dataset
from vehicle_intent.preprocessing import clean_asr_text


def test_no_leakage_across_splits_by_text_and_template():
    d = build_synthetic_dataset(seed=1)
    train_txt = {clean_asr_text(t) for t in d["train"]["text"]}
    train_grp = set(d["train"]["group"])
    for k in ("val", "test", "test_ood_unseen"):
        assert not ({clean_asr_text(t) for t in d[k]["text"]} & train_txt), k
        assert not (set(d[k]["group"]) & train_grp), k


def test_unseen_ood_families_are_disjoint_and_ood_only():
    d = build_synthetic_dataset(seed=1)
    assert set(d["test_ood_unseen"]["label"]) == {2}
    assert not ({g.split("::")[1] for g in d["test_ood_unseen"]["group"]} &
                {g.split("::")[1] for g in d["train"]["group"] if g.startswith("ood")})


def test_all_classes_in_every_main_split():
    d = build_synthetic_dataset(seed=1)
    for k in ("train", "val", "test"):
        assert set(d[k]["label"]) == {0, 1, 2}, k
