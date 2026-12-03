import pytest
from vehicle_intent.preprocessing import clean_asr_text as c


@pytest.mark.parametrize("raw,expected", [
    ("Uh, um, I I have a a car.", "i have a car"),
    ("yesss", "yes"), ("noooo", "no"),
    ("uh-huh", "yeah"), ("uh-uh", "nope"),
    ("I ha- I have a [noise] truck", "i have a truck"),
    ("Dont have one", "don't have one"),
    ("Hmm... no, I DON'T own a vehicle!", "no i don't own a vehicle"),
    ("uh um", ""), (None, ""), ("   ", ""),
    ("I\u2019ve got a car", "i've got a car"),
])
def test_clean(raw, expected):
    assert c(raw) == expected


@pytest.mark.parametrize("raw", ["Uh, I I have a car", "no i don't", "(laughter) yes yes yes", "uh-huh"])
def test_idempotent(raw):
    assert c(c(raw)) == c(raw)


@pytest.mark.parametrize("raw", ["i do not own a car", "no", "never owned one", "i don't"])
def test_polarity_words_survive(raw):
    out = c(raw)
    assert any(w in out.split() for w in ("no", "not", "never", "don't"))
