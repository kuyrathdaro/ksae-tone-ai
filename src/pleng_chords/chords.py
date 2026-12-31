"""Chord vocabulary: no-chord plus 12 major and 12 minor triads (25 classes)."""

import re

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NO_CHORD = 0
IGNORE = -100  # frames excluded from both loss and accuracy
LABELS = ("N", *NOTES, *(f"{note}m" for note in NOTES))

_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_HARTE = re.compile(
    r"(?P<note>[A-G])(?P<accidentals>[#b]*)"
    r"(?::(?P<quality>[a-z0-9]*)(?P<extras>\([^)]*\))?)?"
    r"(?:/[#b]*\d+)?"
)
_MAJOR = {"maj", "maj6", "maj7", "maj9", "maj11", "maj13", "6", "7", "9", "11", "13"}
_MINOR = {"min", "min6", "min7", "min9", "min11", "min13", "minmaj7"}
_OTHER = {"", "1", "5", "aug", "dim", "dim7", "hdim7", "sus2", "sus4"}


def label_to_id(label: str) -> int:
    """Map a Harte label (``A:min7``, ``C/3``, ``N``) to a class id.

    Extended chords reduce to their triad. Chords that are neither major nor minor
    (sus, dim, aug, ...) and ``X`` map to IGNORE rather than to a wrong class.
    """
    if label == "N":
        return NO_CHORD
    if label == "X":
        return IGNORE
    match = _HARTE.fullmatch(label)
    if match is None:
        raise ValueError(f"Not a Harte chord label: {label!r} (write A minor as 'A:min')")
    accidentals = match["accidentals"]
    root = (_PITCH[match["note"]] + accidentals.count("#") - accidentals.count("b")) % 12
    quality = match["quality"]
    if quality is None or quality in _MAJOR:
        return 1 + root
    if quality in _MINOR:
        return 13 + root
    if quality in _OTHER:
        return IGNORE
    raise ValueError(f"Unknown chord quality in {label!r}")


def transpose_id(chord_id: int, semitones: int) -> int:
    """Transpose a class id; N and IGNORE are unchanged."""
    if chord_id <= NO_CHORD:
        return chord_id
    quality, root = divmod(chord_id - 1, 12)
    return 1 + quality * 12 + (root + semitones) % 12
