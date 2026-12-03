"""Dataset construction.

The task statement refers to "the provided dataset", which is not part of the PDF. This module
therefore does two things:

1. `load_csv()` – ingest the real dataset (columns: text,label) with a stratified split.
2. `build_synthetic_dataset()` – a *template-grammar* dataset used to develop/test the pipeline
   end-to-end. It is deliberately built to expose generalisation failures:
     * splits are made at TEMPLATE level (val/test phrasings are unseen in training),
     * OOD is split into three disjoint FAMILY groups:
           train families -> seen by the model
           val   families -> used only to calibrate thresholds
           test  families -> never seen anywhere ("unseen OOD")
     * hard cases are included: self-corrections, "car AND motorcycle", leases/rentals,
       vehicle-themed OOD ("what kind of car do you mean?").
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import pandas as pd

from .labels import AFFIRMATIVE, NEGATIVE, OOD, LABEL2ID, parse_label
from .preprocessing import clean_asr_text

VEH = ["honda civic", "toyota corolla", "ford f150", "pickup truck", "suv", "minivan", "sedan",
       "hatchback", "jeep", "toyota hilux", "suzuki alto", "bmw", "tesla", "nissan sunny",
       "chevy silverado", "kia sportage", "hyundai elantra", "volkswagen golf", "camry", "mazda",
       "small car", "old truck", "family car", "SUV", "van", "station wagon"]
BIKE = ["bike", "bicycle", "motorcycle", "scooter", "moped", "dirt bike", "e-bike", "motorbike",
        "electric scooter", "vespa", "harley"]
REL = ["brother", "sister", "dad", "mom", "wife", "husband", "friend", "uncle", "roommate",
       "cousin", "father", "mother", "boss", "neighbor"]
YEAR = ["2015", "2018", "2020", "2012", "2022", "2009", "2019"]

# ----------------------------------------------------------------------------- templates
AFF = [
    "yes", "yeah", "yep", "yup", "sure", "absolutely", "definitely", "of course", "correct",
    "i do", "yes i do", "yeah i do", "yes i own one", "sure do", "i certainly do", "yep got one",
    "yes i own a {veh}", "i own a {veh}", "i have a {veh}", "yeah i got a {veh}",
    "yes i drive a {veh}", "i drive my own {veh}", "yes it's a {veh}", "yeah a {veh}",
    "yes i have two cars", "we have two cars in our family", "yes my wife and i own a {veh}",
    "i bought a {veh} last year", "yeah i've got a {veh} parked outside",
    "yes i own a car and a {bike}", "i own a car and a {bike} too", "my {veh} is in the garage",
    "yes i paid off my {veh}", "yes it's registered in my name", "i do own a {veh} it's pretty old",
    "yes a {year} {veh}", "that's right i have a {veh}", "yes sir i own a {veh}",
    "i own a {veh} and i drive it every day to work", "yes i have my own {veh}",
    "yeah i have a {veh} but it's in the shop", "yes i bought it outright", "i have a car yes",
    "yes i have a car and i use it daily", "yes we own a {veh} for the kids",
    "yeah i own a {bike} and a {veh}", "i've owned my {veh} for five years",
    "yes i do own a {veh}", "yeah my {veh} is {year} model",
    "no no sorry yes i do own a {veh}", "no wait actually yes i do have one",
    "i thought about selling it but yes i still own my {veh}", "yes i own it outright a {veh}",
    "mhm i own a {veh}", "of course i drive a {veh}", "definitely a {veh} is mine",
    "yep that is my {veh} in the driveway", "i do have a {veh} at home",
    "i own a {veh} what about it", "yeah i have my own car",
    # --- extra templates: more paraphrase diversity => more templates per split => stabler calibration
    "yes i drive my {veh} to work every day", "yeah i have a {veh} at home", "i do own a {veh}",
    "the {veh} in my driveway is mine", "yes i purchased a {veh} a while ago",
    "yeah i got a {year} {veh} last summer", "yes my {veh} is parked downstairs",
    "i own a {veh} and it runs great", "yes i have a {veh} registered under my name",
    "yeah i own my {veh} outright", "i just bought myself a {veh}", "yes i'm the owner of a {veh}",
    "yes we have a {veh} at home", "yeah i own a {veh} i use it for errands",
    "i own a {veh} i've had it for years", "my {veh} is mine i paid for it",
]
NEG = [
    "no", "nope", "nah", "negative", "not really", "no i don't", "no i do not", "i don't",
    "no i don't own a car", "i don't have a car", "i don't own a vehicle", "no vehicle", "no car",
    "i do not own any vehicle", "never owned a car", "i sold my car last month",
    "no i lease my {veh}", "i lease my {veh}", "it's a leased {veh}", "i'm leasing a {veh}",
    "i borrow my {rel}'s {veh}", "i use my {rel}'s car", "my {rel} lets me drive their {veh} but i don't own one",
    "the car belongs to my {rel}", "it's a company car", "only a {bike}", "i only have a {bike}",
    "i just have a {bike}", "i own a {bike}", "i ride a {bike} to work", "no just a {bike}",
    "no i only own a {bike}", "i don't drive i take the bus", "i use uber", "i take public transport",
    "i don't have a car i walk everywhere", "no sorry i rely on the metro",
    "my car was totaled and i haven't replaced it", "no i don't have one", "not at the moment",
    "no i'm renting a {veh}", "i rent a {veh} when i need one", "no my {veh} is a rental",
    "i don't have a license so no", "i don't own a car but my {rel} does",
    "no i never learned to drive", "yes i mean no i don't have one",
    "i thought about buying one but no i don't own a car", "not yet i'm saving up for a {veh}",
    "no the {veh} is my {rel}'s", "nope i sold the {veh} last year", "we got rid of our car",
    "i gave my car back to the dealership at the end of the lease", "no i just have a {bike} for commuting",
    "yeah no i don't own a car", "no i don't even have a {bike}", "i've never had a car",
    "i just use a {bike}", "negative i do not own a {veh}",
    # --- extra templates (see AFF)
    "no i don't have a {veh}", "i don't own a {veh} i take the bus", "no i lease a {veh} from the dealer",
    "no the {veh} is leased", "i'm renting a {veh} right now", "no i only ride a {bike}",
    "no i borrow a {veh} from my {rel}", "i don't own anything with four wheels",
    "no i get around by {bike} only", "no i sold my {veh} a while ago", "no i never bought a {veh}",
    "i don't own a car i use a {bike}", "no that {veh} belongs to my {rel}",
    "no we don't have a car in our family", "no i'm still paying a lease on a {veh}",
]
# OOD families. TRAIN_FAMILIES are seen by the model; VAL_FAMILIES only calibrate thresholds;
# TEST_FAMILIES are never used anywhere before the final evaluation.
OOD_TRAIN = {
    "clarify": [
        "what do you mean by vehicle", "does a {bike} count", "do you mean a car", "sorry what was the question",
        "can you repeat that", "could you say that again", "which vehicle are you asking about",
        "why are you asking", "why do you need to know that", "is this about insurance",
        "what is this call about", "who is calling", "how did you get my number", "is this a sales call",
        "do you mean personally owned or a company {veh}", "what kind of vehicle do you mean",
        "does a leased car count", "what counts as a vehicle", "is a {bike} a vehicle",
        "sorry i didn't catch that", "pardon", "what", "huh what did you say",
    ],
    "unrelated": [
        "what's the weather like today", "i'm at work right now", "i'm busy can you call back later",
        "i need to speak to a manager", "hello", "hello who is this", "hold on a second", "wrong number",
        "stop calling me", "remove me from your list", "my kids are screaming", "i'd like to talk to a human",
        "i'm hungry", "what time is it", "how much does it cost", "tell me a joke", "i already told you",
        "thank you", "bye", "i didn't hear you", "the line is bad", "i'm not interested",
        "give me a second", "can you speak louder", "i'm driving right now can i call you back",
        "i'm in a meeting", "who gave you this number", "call me tomorrow", "my phone is dying",
    ],
    "vehicle_adjacent": [
        "my neighbor has a nice {veh}", "cars are so expensive these days", "gas prices are crazy",
        "i love old cars", "what's the best car to buy", "where is the nearest car wash",
        "the traffic is terrible today", "do you sell cars", "is this the dealership",
        "i saw a car accident yesterday", "{veh} are very popular here", "my {rel} works at a car dealership",
        "parking is a nightmare downtown", "the road outside is closed", "i like {bike} races",
        "traffic was awful this morning", "that {veh} on tv looks great", "fuel is getting expensive",
    ],
}
OOD_VAL = {
    "banking": ["i want to check my account balance", "when is my payment due", "i lost my debit card",
                "what is my credit limit", "can i get a loan", "i need to update my address",
                "i want to close my account"],
    "food": ["do you have vegetarian options", "i'd like to order a pizza", "what's for dinner",
             "is the restaurant open", "i am allergic to nuts", "can i get a table for four"],
    "smalltalk": ["how are you doing today", "nice talking to you", "have a great day",
                  "it's a lovely day", "good morning", "good evening to you too"],
}
OOD_TEST = {
    "medical": ["my back hurts since yesterday", "i need to book a doctor appointment",
                "i have a terrible headache", "where can i get a flu shot", "i ran out of my medication",
                "the pharmacy is closed"],
    "tech_support": ["my internet is not working", "the wifi keeps disconnecting", "i forgot my password",
                     "the app keeps crashing", "my screen is broken", "how do i reset my router"],
    "other_language": ["bonjour comment allez vous", "gracias por llamar", "aap kaun bol rahe hain",
                       "kya haal hai", "danke schon", "mujhe samajh nahi aaya", "ciao come stai",
                       "kitne baje hain"],
    "vehicle_adjacent_unseen": ["how do i renew my driving license", "what's the mileage on electric cars",
                                "is it safe to ride on the motorway", "where can i get my tire fixed",
                                "how much is a taxi to the airport", "when does the next train leave",
                                "my flight was delayed again", "which airline do you recommend"],
    "clarify_unseen": ["sorry could you rephrase the question", "i'm not sure what you're asking",
                       "are you a robot", "is this being recorded", "can you explain what you need",
                       "i don't understand the question", "what is this for exactly"],
}

_PRE = ["", "", "", "", "", "well ", "um ", "uh ", "so ", "actually ", "i mean ", "hmm ", "okay ", "oh ",
        "let me think ", "yeah so "]
_PRE_OOD = [p for p in _PRE if p != "yeah so "]
_PRE_NEG = [p for p in _PRE if p not in ("yeah so ",)] + ["yeah so ", "yeah "]  # "yeah no" is natural
_SUF = ["", "", "", "", "", " thanks", " sorry", " you know", " to be honest", " i guess",
        " as of now", " right now", " please"]


@dataclass(frozen=True)
class Tpl:
    text: str
    label: str
    group: str            # grouping key for leakage-free splitting
    split_hint: str       # "any" or a forced split ("train" for tiny closed-class utterances / "val"/"test" for families)


def _fill(t: str, rng: random.Random) -> str:
    return (t.replace("{veh}", rng.choice(VEH)).replace("{bike}", rng.choice(BIKE))
             .replace("{rel}", rng.choice(REL)).replace("{year}", rng.choice(YEAR)))


def _style(s: str, rng: random.Random) -> str:
    """Randomly present as textual (punctuated, capitalised) or raw ASR (lower, bare)."""
    if rng.random() < 0.3:
        s = s[:1].upper() + s[1:]
        s += rng.choice([".", ".", "!", "?", ""])
        s = re.sub(r" (well|so|um|uh)", r", \1", s, count=1) if rng.random() < 0.3 else s
    return s


def _all_templates() -> list[Tpl]:
    out: list[Tpl] = []
    for t in AFF:
        out.append(Tpl(t, AFFIRMATIVE, "aff::" + t, "train" if len(t.split()) <= 3 else "any"))
    for t in NEG:
        out.append(Tpl(t, NEGATIVE, "neg::" + t, "train" if len(t.split()) <= 3 else "any"))
    for fam, lst in OOD_TRAIN.items():
        for t in lst:
            out.append(Tpl(t, OOD, f"ood-train::{fam}::{t}", "train" if len(t.split()) <= 2 else "any"))
    for fam, lst in OOD_VAL.items():
        for t in lst:
            out.append(Tpl(t, OOD, f"ood-val::{fam}::{t}", "val"))
    for fam, lst in OOD_TEST.items():
        for t in lst:
            out.append(Tpl(t, OOD, f"ood-test::{fam}::{t}", "test_unseen"))
    return out


def _assign_group_splits(tpls: list[Tpl], rng: random.Random, frac=(0.58, 0.24, 0.18)) -> dict[str, str]:
    """Stratified (per class/family) template-level split."""
    assign: dict[str, str] = {}
    pools: dict[str, list[Tpl]] = {}
    for t in tpls:
        if t.split_hint in ("val", "test_unseen", "train"):
            assign[t.group] = t.split_hint
        else:
            key = t.label if not t.group.startswith("ood-train::") else "ood::" + t.group.split("::")[1]
            pools.setdefault(key, []).append(t)
    for key, pool in pools.items():
        rng.shuffle(pool)
        n = len(pool)
        n_val, n_test = max(1, round(n * frac[1])), max(1, round(n * frac[2]))
        for i, t in enumerate(pool):
            assign[t.group] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return assign


def build_synthetic_dataset(seed: int = 13, variants_per_template: int = 20) -> dict[str, pd.DataFrame]:
    rng = random.Random(seed)
    tpls = _all_templates()
    assign = _assign_group_splits(tpls, rng)
    rows = []
    for t in tpls:
        has_slot = "{" in t.text
        n = variants_per_template if has_slot else 6
        seen = set()
        for _ in range(n * 3):
            if len(seen) >= n:
                break
            pre = rng.choice(_PRE_NEG if t.label == NEGATIVE else _PRE_OOD if t.label == OOD else _PRE)
            raw = _style(pre + _fill(t.text, rng) + rng.choice(_SUF), rng)
            cleaned = clean_asr_text(raw)
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                rows.append(dict(text=raw, label=LABEL2ID[t.label], group=t.group, split=assign[t.group]))
    df = pd.DataFrame(rows)
    # leakage guard: drop any val/test text whose cleaned form also occurs in train
    df["clean"] = df["text"].map(clean_asr_text)
    train_clean = set(df.loc[df.split == "train", "clean"])
    df = df[(df.split == "train") | (~df["clean"].isin(train_clean))].drop(columns="clean")
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    return {
        "train": df[df.split == "train"].reset_index(drop=True),
        "val": df[df.split == "val"].reset_index(drop=True),
        "test": df[df.split == "test"].reset_index(drop=True),
        "test_ood_unseen": df[df.split == "test_unseen"].reset_index(drop=True),
    }


# ---------------------------------------------------------------------------- real dataset
def load_csv(path: str, seed: int = 13, text_col: str = "text", label_col: str = "label",
             unseen_ood_csv: str | None = None) -> dict[str, pd.DataFrame]:
    """Stratified 70/15/15 split of an external dataset (columns: text,label)."""
    from sklearn.model_selection import train_test_split
    df = pd.read_csv(path).rename(columns={text_col: "text", label_col: "label"})
    df = df.dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].map(parse_label)
    df["clean"] = df["text"].map(clean_asr_text)
    df = df[df["clean"] != ""].drop_duplicates(subset="clean").drop(columns="clean")
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["label"], random_state=seed)
    out = {k: v.reset_index(drop=True) for k, v in dict(train=train, val=val, test=test).items()}
    if unseen_ood_csv:
        u = pd.read_csv(unseen_ood_csv).rename(columns={text_col: "text"})
        u["label"] = 2
        out["test_ood_unseen"] = u[["text", "label"]].reset_index(drop=True)
    else:
        out["test_ood_unseen"] = df.iloc[0:0].copy()
    return out
