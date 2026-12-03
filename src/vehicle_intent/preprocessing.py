"""ASR-aware text normalisation.

Design principles
-----------------
* ASR output is typically lower-cased, un-punctuated and noisy, so we *normalise towards that
  distribution* (rather than trying to restore punctuation, which is itself error-prone).
* Only strip tokens that are *unambiguously* non-semantic (vocalised fillers such as "uh", "um").
  Lexical fillers ("like", "you know", "well") are ambiguous ("do you know what vehicle?",
  "I like my car") so they are KEPT and the model is made robust to them through augmentation.
* Never touch polarity words (no / not / don't / never ...).
* Backchannels like "uh-huh" (yes) / "uh-uh" (no) carry polarity and are mapped, not deleted.
"""
from __future__ import annotations

import re
import unicodedata

VOCAL_FILLERS = frozenset(
    {"uh", "um", "uhm", "umm", "uhh", "uhhh", "er", "err", "erm", "ah", "ahh", "eh", "hmm", "hm",
     "hmmm", "mm", "mmm", "huh", "ugh", "oh", "ooh", "aah"}
)

_CONTRACTIONS = {
    "dont": "don't", "doesnt": "doesn't", "didnt": "didn't", "cant": "can't", "wont": "won't",
    "isnt": "isn't", "arent": "aren't", "wasnt": "wasn't", "havent": "haven't", "hasnt": "hasn't",
    "ive": "i've", "im": "i'm", "youre": "you're", "theyre": "they're", "thats": "that's",
    "couldnt": "couldn't", "shouldnt": "shouldn't", "wouldnt": "wouldn't", "aint": "ain't",
}

_BRACKETS = re.compile(r"\[[^\]]*\]|<[^>]*>|\{[^}]*\}|\([^)]*\)")  # [noise] <unk> (laughter)
_STUTTER_FRAGMENT = re.compile(r"\b[a-z]+-(?=\s|$)")                # "ha- i have" -> "i have"
_NON_TEXT = re.compile(r"[^a-z0-9'\s-]")
_YES_BACKCHANNEL = re.compile(r"(?:uh|um|mm+)[\s-]*h?m+|mhm+|uh[\s-]*huh|mm+[\s-]*hm+")
_NO_BACKCHANNEL = re.compile(r"(?:uh|nuh|huh|mm+)[\s-]*uh|mm[\s-]*mm|nuh[\s-]*uh")
_ELONGATION = re.compile(r"([a-z])\1{2,}")


def _collapse_repeats(tokens: list[str]) -> list[str]:
    """Collapse stutters: 'i i have' -> 'i have'; 'i have i have a car' -> 'i have a car'."""
    changed = True
    while changed:
        changed = False
        out: list[str] = []
        i = 0
        while i < len(tokens):
            if out and tokens[i] == out[-1]:
                changed = True
                i += 1
                continue
            if i + 3 < len(tokens) and tokens[i:i + 2] == tokens[i + 2:i + 4]:
                changed = True
                out.extend(tokens[i:i + 2])
                i += 4
                continue
            out.append(tokens[i])
            i += 1
        tokens = out
    return tokens


def clean_asr_text(text: str | None, strip_fillers: bool = True) -> str:
    """Normalise a raw ASR hypothesis. Idempotent: clean(clean(x)) == clean(x)."""
    if text is None:
        return ""
    t = unicodedata.normalize("NFKC", str(text)).lower()
    t = t.replace("\u2019", "'").replace("`", "'").replace("\u2018", "'")
    t = _BRACKETS.sub(" ", t)
    t = _STUTTER_FRAGMENT.sub(" ", t)
    t = _NON_TEXT.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Whole-utterance backchannels carry polarity.
    if _YES_BACKCHANNEL.fullmatch(t):
        return "yeah"
    if _NO_BACKCHANNEL.fullmatch(t):
        return "nope"

    t = t.replace("-", " ")
    tokens = [w.strip("'") for w in t.split()]
    tokens = [_CONTRACTIONS.get(w, w) for w in tokens if w]
    tokens = [_ELONGATION.sub(r"\1", w) for w in tokens]   # "yesss" -> "yes", "noooo" -> "no"
    if strip_fillers:
        tokens = [w for w in tokens if w not in VOCAL_FILLERS]
    tokens = _collapse_repeats(tokens)
    return " ".join(tokens)
