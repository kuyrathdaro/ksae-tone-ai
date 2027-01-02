import pytest

from ksae_tone.chords import (
    IGNORE,
    LABELS,
    NO_CHORD,
    format_chord,
    label_to_id,
    parse_chord,
    transpose_chord,
    transpose_id,
)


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
def test_chords_outside_the_basic_vocabulary_are_ignored(label):
    assert label_to_id(label) == IGNORE


@pytest.mark.parametrize(
    ("label", "expected_basic", "expected_rich"),
    [
        ("N", "N", "N"),
        ("C", "C", "C"),
        ("C/3", "C", "C/E"),
        ("G/3", "G", "G/B"),
        ("D/3", "D", "D/F#"),
        ("Bb:maj", "A#", "A#"),
        ("Cb", "B", "B"),
        ("G:7", "G", "G7"),
        ("G:13", "G", "G7"),
        ("F:maj7", "F", "Fmaj7"),
        ("A:min7", "Am", "Am7"),
        ("A:min9/b7", "Am", "Am7/G"),
        ("F#:min/b3", "F#m", "F#m/A"),
        ("G:sus4", "G", "Gsus4"),
        ("D:sus2", "D", "Dsus2"),
        ("B:dim", "Bm", "Bdim"),
        ("B:dim7", "Bm", "Bdim7"),
        ("G:hdim7", "Gm", "Gm7b5"),
        ("C:aug", "C", "Caug"),
        ("C:maj6", "C", "C6"),
        ("A:min6", "Am", "Am6"),
        ("D:maj(9)/1", "D", "D"),
    ],
)
def test_parse_and_format_structured_chords(label, expected_basic, expected_rich):
    chord = parse_chord(label)
    assert format_chord(*chord, mode="basic") == expected_basic
    assert format_chord(*chord, mode="rich") == expected_rich


@pytest.mark.parametrize("label", ["X", "C:(1,5)", "G:5", "C:1"])
def test_unusable_chords_are_ignored_in_structured_vocab(label):
    assert parse_chord(label) == (IGNORE, IGNORE, IGNORE)


@pytest.mark.parametrize("label", ["Am", "H", "C:foo", "", "C/0"])
def test_malformed_labels_are_rejected(label):
    with pytest.raises(ValueError):
        parse_chord(label)


def test_transpose():
    assert LABELS[transpose_id(LABELS.index("B"), 1)] == "C"
    assert LABELS[transpose_id(LABELS.index("Cm"), -1)] == "Bm"
    assert transpose_id(0, 3) == 0
    assert transpose_id(IGNORE, 3) == IGNORE

    slash = parse_chord("G:maj/3")  # G/B
    assert format_chord(*transpose_chord(slash, 2), mode="rich") == "A/C#"
    assert format_chord(*slash, mode="rich", semitones=-2) == "F/A"
    assert format_chord(*slash, mode="basic", semitones=-2) == "F"
    assert transpose_chord((NO_CHORD, NO_CHORD, NO_CHORD), 5) == (NO_CHORD, NO_CHORD, NO_CHORD)
    assert transpose_chord((IGNORE, IGNORE, IGNORE), 5) == (IGNORE, IGNORE, IGNORE)
