import pytest

from speech_recognition.metrics import char_counts, corpus, word_counts
from speech_recognition.normalize import count_disfluencies, normalize


def test_wer_substitution_deletion_insertion():
    c = word_counts("the cat sat on the mat", "the bat sat on mat")
    assert (c.sub, c.dele, c.ins, c.ref) == (1, 1, 0, 6)
    c = word_counts("a b c", "a x b c y")
    assert (c.sub, c.dele, c.ins) == (0, 0, 2)
    assert c.rate == pytest.approx(2 / 3)
    assert word_counts("a b", "a b").rate == 0


def test_corpus_level_not_mean_of_utterances():
    c = corpus(["a", "a b c d"], ["b", "a b c d"])
    assert c.rate == pytest.approx(1 / 5)  # mean-of-utterances would give 0.5


def test_cer_kazakh():
    c = char_counts("қала", "кала")
    assert (c.sub, c.ref) == (1, 4)


def test_normalize_preserves_kazakh_and_removes_tags():
    raw = "[hes] Мен Қазақ тілін үйре- үйреніп жүрмін, Әке! ңғүұһі"
    assert normalize(raw, "kk") == "мен қазақ тілін үйреніп жүрмін әке ңғүұһі"
    assert normalize("I don't know.", "en") == "i don't know"
    assert normalize("7 o'clock", "en") == "7 o'clock"  # numbers not verbalized in v1
    assert count_disfluencies(raw) == {"hesitations": 1, "partial_words": 1}
