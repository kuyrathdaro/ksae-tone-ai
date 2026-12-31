import pytest

from pleng_chords.chords import IGNORE, LABELS, label_to_id, transpose_id


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("N", "N"), ("C", "C"), ("C/3", "C"), ("Bb:maj", "A#"), ("Cb", "B"), ("G:7", "G"),
        ("A:min7", "Am"), ("F#:min/b3", "F#m"), ("D:maj(9)", "D"),
    ],
)
def test_label_to_id(label, expected):
    assert LABELS[label_to_id(label)] == expected


@pytest.mark.parametrize("label", ["X", "C:sus4", "B:dim", "C:(1,5)", "G:5"])
def test_chords_outside_the_vocabulary_are_ignored(label):
    assert label_to_id(label) == IGNORE


@pytest.mark.parametrize("label", ["Am", "H", "C:foo", ""])
def test_malformed_labels_are_rejected(label):
    with pytest.raises(ValueError):
        label_to_id(label)


def test_transpose():
    assert LABELS[transpose_id(LABELS.index("B"), 1)] == "C"
    assert LABELS[transpose_id(LABELS.index("Cm"), -1)] == "Bm"
    assert transpose_id(0, 3) == 0
    assert transpose_id(IGNORE, 3) == IGNORE
