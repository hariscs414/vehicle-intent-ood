"""Augmentation: (1) phonetic ASR-error simulation, (2) synthetic OOD generation.

ASR-error simulation mixes three mechanisms so that the model cannot just memorise a fixed
confusion table:
  a. curated homophone / near-homophone confusions   ("car"->"card", "truck"->"track", "no"->"know")
  b. data-driven phonetic neighbours from a lightweight phonetic key (Soundex/Metaphone-like)
  c. orthographic-phonetic char rewrites + structural ASR errors (word merge/split, stutter,
     lexical-filler insertion, tail truncation from end-pointing).

SAFETY: polarity-bearing tokens (no/not/don't/yes/never...) are never *deleted* and are only
swapped for polarity-preserving variants, so augmentation does not inject label noise.
"""
from __future__ import annotations

import random
import re
from typing import Iterable, Sequence

PROTECTED = frozenset({
    "no", "not", "nope", "nah", "yes", "yeah", "yep", "yup", "never", "none", "neither", "nothing",
    "don't", "doesn't", "didn't", "haven't", "can't", "won't", "isn't", "negative", "affirmative",
    "only", "just",
})

# Polarity-preserving confusions for protected tokens; free confusions for everything else.
CONFUSIONS: dict[str, list[str]] = {
    "no": ["know", "now"], "not": ["knot", "note"], "don't": ["dont", "don"],
    "yes": ["yeah", "yep", "yass"], "yeah": ["yes", "yay"], "nope": ["no", "nop"],
    "car": ["card", "cart", "care", "far", "core", "cars", "cur"],
    "cars": ["card's", "cause", "cards"],
    "truck": ["track", "trunk", "trick", "trucks", "druck"],
    "bike": ["bite", "like", "bake", "bikes", "buy"],
    "bicycle": ["by cycle", "bicycles", "bi cycle"],
    "own": ["on", "owned", "phone", "known"], "owned": ["own", "old", "owed"],
    "have": ["half", "halve", "has", "of", "ave"],
    "i": ["eye", "aye", "hi", "a"], "do": ["due", "dew", "to", "who"],
    "a": ["uh", "the", "eh", "of"], "my": ["me", "might", "by"],
    "drive": ["dive", "drove", "driven", "drives"],
    "vehicle": ["vehicles", "behicle", "he hickle", "vehicle's"],
    "motorcycle": ["motor cycle", "motorcycles", "motor psycho", "motorbike"],
    "lease": ["these", "least", "leased", "leaps", "lees"], "leased": ["least", "lease", "list"],
    "leasing": ["leasing", "leaving", "lazing"],
    "borrow": ["barrow", "borough", "burrow", "borrowed"], "borrowed": ["barrowed", "borrow"],
    "suv": ["s u v", "es you vee", "suv's"], "sold": ["sole", "soul", "old", "sold"],
    "bought": ["bot", "boat", "brought"], "sure": ["shore", "share", "sir"],
    "garage": ["garbage", "guarantee"], "scooter": ["scooters", "scoot her"],
    "truck's": ["trucks", "track's"], "minivan": ["mini van", "mini bin"],
    "sedan": ["said and", "sedan's", "satan"], "toyota": ["toyoda", "to yota"],
    "honda": ["hunda", "on the", "honda's"], "ford": ["for", "fort", "forward"],
    "rent": ["rant", "rented", "wrench"], "rental": ["rentals", "rent all"],
    "bus": ["buzz", "bass", "boss"], "train": ["drain", "trains"], "walk": ["work", "wok"],
    "what": ["watt", "what's", "wut"], "mean": ["mean", "means", "mien"],
    "why": ["y", "wipe", "wine"], "who": ["hoo", "how", "whom"],
    "repeat": ["repeated", "re peat"], "question": ["questions", "quest ion"],
    "insurance": ["in sure ants", "insurance's"], "weather": ["whether", "wether"],
}

LEXICAL_FILLERS = ["well", "so", "like", "actually", "um", "uh", "you know", "i mean",
                   "basically", "hmm", "okay", "right"]

_CHAR_RULES: list[tuple[str, str]] = [
    (r"ph", "f"), (r"f", "ph"), (r"ck", "k"), (r"k", "c"), (r"c(?=[eiy])", "s"), (r"s(?=[ei])", "c"),
    (r"ee", "ea"), (r"ea", "ee"), (r"ou", "ow"), (r"ai", "ay"), (r"er\b", "a"), (r"ing\b", "in"),
    (r"th", "d"), (r"th", "f"), (r"v", "b"), (r"w", "v"), (r"tion", "shun"), (r"^h", ""),
    (r"[td]$", ""), (r"oo", "u"), (r"ar", "a"), (r"ight", "ite"), (r"y$", "ie"),
]


# ----------------------------------------------------------------------- phonetic machinery
def phonetic_key(word: str) -> str:
    """Tiny Metaphone-like key: collapses spellings that sound alike."""
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return ""
    for pat, rep in [("ph", "f"), ("ck", "k"), ("ght", "t"), ("kn", "n"), ("wr", "r"), ("wh", "w"),
                     ("c(?=[eiy])", "s"), ("c", "k"), ("q", "k"), ("x", "ks"), ("z", "s"),
                     ("dg", "j"), ("th", "t"), ("sh", "x"), ("ch", "x"), ("v", "f"), ("b", "p"),
                     ("d", "t"), ("g", "k")]:
        w = re.sub(pat, rep, w)
    w = re.sub(r"(.)\1+", r"\1", w)
    return (w[0] + re.sub(r"[aeiouyhw]", "", w[1:]))[:6]


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class PhoneticLexicon:
    """Data-driven confusion sets: words from the vocabulary that sound like each other."""

    def __init__(self, vocab: Iterable[str]):
        self.buckets: dict[str, list[str]] = {}
        for w in sorted(set(vocab)):
            if len(w) >= 2 and w not in PROTECTED:
                self.buckets.setdefault(phonetic_key(w), []).append(w)

    def neighbours(self, word: str, max_edit: int = 3) -> list[str]:
        if word in PROTECTED:
            return []
        cands = self.buckets.get(phonetic_key(word), [])
        return [c for c in cands if c != word and _lev(c, word) <= max_edit]


# ----------------------------------------------------------------------------- ASR noiser
class ASRNoiser:
    """Callable that perturbs a (cleaned) transcript the way an ASR system might."""

    def __init__(self, vocab: Iterable[str] = (), seed: int = 0, level_range=(0.05, 0.35)):
        self.rng = random.Random(seed)
        self.lex = PhoneticLexicon(vocab)
        self.level_range = level_range

    def _char_mutate(self, w: str) -> str:
        rules = [(p, r) for p, r in _CHAR_RULES if re.search(p, w)]
        if not rules or len(w) < 3:
            return w
        p, r = self.rng.choice(rules)
        out = re.sub(p, r, w, count=1)
        return out or w

    def __call__(self, text: str, level: float | None = None) -> str:
        rng = self.rng
        level = rng.uniform(*self.level_range) if level is None else level
        toks = text.split()
        if not toks:
            return text
        out: list[str] = []
        i = 0
        while i < len(toks):
            tok = toks[i]
            prot = tok in PROTECTED
            damp = 0.3 if prot else 1.0                       # touch polarity words rarely
            r = rng.random()
            c = 0.0

            def hit(p: float) -> bool:
                nonlocal c
                c += p * level * damp
                return r < c

            if hit(0.45) and tok in CONFUSIONS:                # a. curated homophone
                out.append(rng.choice(CONFUSIONS[tok]))
            elif hit(0.20) and self.lex.neighbours(tok):       # b. data-driven phonetic neighbour
                out.append(rng.choice(self.lex.neighbours(tok)))
            elif hit(0.30):                                    # c. orthographic-phonetic rewrite
                out.append(tok if prot else self._char_mutate(tok))
            elif hit(0.18) and not prot:                       # deletion (never polarity words)
                pass
            elif hit(0.18):                                    # stutter / repetition
                out.extend([tok, tok])
            elif hit(0.15) and not prot:                       # lexical filler insertion
                out.extend([rng.choice(LEXICAL_FILLERS), tok])
            elif hit(0.10) and i + 1 < len(toks) and not prot and toks[i + 1] not in PROTECTED:
                out.append(tok + toks[i + 1])                  # word merge
                i += 1
            elif hit(0.10) and len(tok) >= 6 and not prot:     # word split
                k = rng.randint(2, len(tok) - 2)
                out.extend([tok[:k], tok[k:]])
            else:
                out.append(tok)
            i += 1
        if len(out) > 3 and rng.random() < level * 0.4:        # end-pointing truncation
            k = rng.randint(1, min(2, len(out) // 3))
            if not any(t in PROTECTED for t in out[-k:]):      # never truncate away polarity words
                out = out[:-k]
        return " ".join(out) if out else text


# ------------------------------------------------------------------------ OOD synthesiser
_SYLLABLES = ["ka", "ba", "sha", "to", "ri", "mu", "len", "dor", "pi", "zan", "fel", "gra", "lo",
              "vi", "tek", "mon", "sur", "pa", "gi", "dre", "wu", "he", "jo", "tra", "ne", "xi",
              "ku", "flo", "sne", "qua", "bro", "cli", "mez"]
GENERIC_WORDS = (
    "table purple seventeen quickly window banana mountain tomorrow yesterday coffee guitar river "
    "cloud paper orange doctor hospital keyboard garden pillow cheese ocean thunder mirror pencil "
    "button carpet lemon bridge candle forest rabbit silver winter summer window ticket letter "
    "dinner lunch breakfast music movie phone laptop screen password email invoice balance account "
    "payment bank loan salary meeting office school teacher homework exam holiday flight hotel "
    "beach pizza burger salad sugar bottle blanket shoes jacket umbrella birthday wedding cousin "
    "neighbour football cricket match score goal player ticket concert festival weather rain snow "
    "sunny cold hot tired hungry sleepy angry happy sad".split()
)
FUNCTION_WORDS = ["the", "and", "of", "to", "in", "that", "it", "is", "for", "on", "with", "as",
                  "at", "by", "this", "from", "or", "an", "be", "are", "so", "but", "if", "when"]
_NUMS = "zero one two three four five six seven eight nine ten eleven twelve twenty hundred".split()
_VEH_WORDS = ["car", "truck", "bike", "vehicle", "van", "suv", "drive", "own"]


class OODSynthesizer:
    """Outlier-exposure generator: cheap, label-free negatives for the OOD class."""

    KINDS = ("gibberish", "salad", "fragment", "digits", "mixed", "laugh")

    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def _pseudo_word(self) -> str:
        return "".join(self.rng.choice(_SYLLABLES) for _ in range(self.rng.randint(1, 3)))

    def one(self) -> str:
        r = self.rng
        kind = r.choice(self.KINDS)
        if kind == "gibberish":
            return " ".join(self._pseudo_word() for _ in range(r.randint(1, 6)))
        if kind == "salad":
            return " ".join(r.choice(GENERIC_WORDS) for _ in range(r.randint(2, 7)))
        if kind == "fragment":
            return " ".join(r.choice(FUNCTION_WORDS) for _ in range(r.randint(1, 3)))
        if kind == "digits":
            return " ".join(r.choice(_NUMS) for _ in range(r.randint(3, 9)))
        if kind == "laugh":
            return r.choice(["ha ha ha", "la la la", "shh shh", "tsk tsk", "pfft", "psst", "blah blah"])
        words = [r.choice(GENERIC_WORDS) for _ in range(r.randint(2, 4))] + [r.choice(_VEH_WORDS)]
        r.shuffle(words)                                     # vehicle keyword w/o intent => OOD
        return " ".join(words)

    def sample(self, n: int) -> list[str]:
        return [self.one() for _ in range(n)]


def build_vocab(texts: Sequence[str]) -> list[str]:
    vocab = set(GENERIC_WORDS) | set(CONFUSIONS)
    for t in texts:
        vocab.update(t.split())
    return sorted(vocab)


def independent_char_noise(text: str, p: float, seed: int = 0) -> str:
    """EVALUATION-ONLY perturbation from a *different* family than the training augmentation
    (random char deletion / swap / substitution), so robustness numbers are not circular."""
    rng = random.Random(seed)
    chars, out, i = list(text), [], 0
    while i < len(chars):
        c, r = chars[i], rng.random()
        if c == " " or r > p:
            out.append(c)
        elif r < p / 3:
            pass                                                       # deletion
        elif r < 2 * p / 3 and i + 1 < len(chars) and chars[i + 1] != " ":
            out.extend([chars[i + 1], c]); i += 1                      # transposition
        else:
            out.append(rng.choice("aeiou" if c in "aeiou" else "bcdfghklmnprstvw"))  # substitution
        i += 1
    return "".join(out) or text
