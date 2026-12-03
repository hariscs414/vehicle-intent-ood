"""Label space. OOD is a first-class (dedicated) class, not an afterthought."""
from __future__ import annotations

AFFIRMATIVE = "affirmative"
NEGATIVE = "negative"
OOD = "out_of_domain"

LABELS = [AFFIRMATIVE, NEGATIVE, OOD]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
IN_DOMAIN_IDS = (LABEL2ID[AFFIRMATIVE], LABEL2ID[NEGATIVE])
OOD_ID = LABEL2ID[OOD]

_ALIASES = {
    "affirmative": 0, "aff": 0, "yes": 0, "positive": 0, "0": 0,
    "negative": 1, "neg": 1, "no": 1, "1": 1,
    "out_of_domain": 2, "out-of-domain": 2, "out of domain": 2, "ood": 2,
    "oov": 2, "other": 2, "unknown": 2, "2": 2,
}


def parse_label(x) -> int:
    """Map a label from an external CSV (string or int) onto our 3-class id space."""
    key = str(x).strip().lower()
    if key not in _ALIASES:
        raise ValueError(f"Unrecognised label {x!r}; expected one of {sorted(_ALIASES)}")
    return _ALIASES[key]
