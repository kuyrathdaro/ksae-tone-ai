"""Chord vocabularies: 25-class basic triads and structured (root, quality, bass) chords."""

import re

NOTES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
NO_CHORD = 0
IGNORE = -100  # frames excluded from both loss and accuracy

# Legacy 25-class basic vocabulary (N + 12 major + 12 minor).
LABELS = ("N", *NOTES, *(f"{note}m" for note in NOTES))

# Structured chord vocabulary. Class order is fixed once checkpoints exist.
ROOTS = ("N", *NOTES)
QUALITIES = (
    "N",
    "maj",
    "min",
    "7",
    "maj7",
    "min7",
    "sus2",
    "sus4",
    "dim",
    "dim7",
    "hdim7",
    "aug",
    "6",
    "min6",
)
BASSES = ("N", *NOTES)

_QUALITY_ID = {name: i for i, name in enumerate(QUALITIES)}
BASIC_MAJOR_QUALITIES = frozenset(
    _QUALITY_ID[q] for q in ("maj", "7", "maj7", "sus2", "sus4", "aug", "6")
)
BASIC_MINOR_QUALITIES = frozenset(
    _QUALITY_ID[q] for q in ("min", "min7", "dim", "dim7", "hdim7", "min6")
)
QUALITY_SUFFIX = {
    "N": "",
    "maj": "",
    "min": "m",
    "7": "7",
    "maj7": "maj7",
    "min7": "m7",
    "sus2": "sus2",
    "sus4": "sus4",
    "dim": "dim",
    "dim7": "dim7",
    "hdim7": "m7b5",
    "aug": "aug",
    "6": "6",
    "min6": "m6",
}

_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_DEGREE_SEMITONES = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}
_HARTE = re.compile(
    r"(?P<note>[A-G])(?P<accidentals>[#b]*)"
    r"(?::(?P<quality>[a-z0-9]*)(?P<extras>\([^)]*\))?)?"
    r"(?:/(?P<bass_acc>[#b]*)(?P<bass_deg>\d+))?"
)
_MAJOR = {"maj", "maj6", "maj7", "maj9", "maj11", "maj13", "6", "7", "9", "11", "13"}
_MINOR = {"min", "min6", "min7", "min9", "min11", "min13", "minmaj7"}
_OTHER = {"", "1", "5", "aug", "dim", "dim7", "hdim7", "sus2", "sus4"}

_HARTE_QUALITY = {
    "maj": "maj",
    "min": "min",
    "7": "7",
    "9": "7",
    "11": "7",
    "13": "7",
    "maj7": "maj7",
    "maj9": "maj7",
    "maj11": "maj7",
    "maj13": "maj7",
    "min7": "min7",
    "min9": "min7",
    "min11": "min7",
    "min13": "min7",
    "minmaj7": "min7",
    "sus2": "sus2",
    "sus4": "sus4",
    "dim": "dim",
    "dim7": "dim7",
    "hdim7": "hdim7",
    "aug": "aug",
    "6": "6",
    "maj6": "6",
    "min6": "min6",
}
_IGNORED_QUALITIES = {"", "1", "5"}


def parse_chord(label: str) -> tuple[int, int, int]:
    """Parse a Harte chord label into structured ``(root_id, quality_id, bass_id)``.

    Extended chords reduce to their base quality (``A:min9`` -> ``min7``, ``G:13`` -> ``7``).
    Slash degrees (``G/3`` -> bass ``B``, ``F#:min/b3`` -> bass ``A``) resolve to a bass note.
    Non-chord ``X`` and bare intervals/power chords (``G:5``, ``C:(1,5)``) map to IGNORE.
    """
    if label == "N":
        return (NO_CHORD, NO_CHORD, NO_CHORD)
    if label == "X":
        return (IGNORE, IGNORE, IGNORE)
    match = _HARTE.fullmatch(label)
    if match is None:
        raise ValueError(f"Not a Harte chord label: {label!r} (write A minor as 'A:min')")
    accidentals = match["accidentals"]
    root = (_PITCH[match["note"]] + accidentals.count("#") - accidentals.count("b")) % 12
    quality = match["quality"]
    if quality is None:
        quality_name = "maj"
    elif quality in _HARTE_QUALITY:
        quality_name = _HARTE_QUALITY[quality]
    elif quality in _IGNORED_QUALITIES:
        return (IGNORE, IGNORE, IGNORE)
    else:
        raise ValueError(f"Unknown chord quality in {label!r}")

    bass_deg = match["bass_deg"]
    if bass_deg is None:
        bass = root
    else:
        degree = int(bass_deg)
        if degree < 1:
            raise ValueError(f"Invalid bass degree in {label!r}")
        bass_acc = match["bass_acc"]
        offset = _DEGREE_SEMITONES[((degree - 1) % 7) + 1]
        offset += bass_acc.count("#") - bass_acc.count("b")
        bass = (root + offset) % 12
    return (1 + root, _QUALITY_ID[quality_name], 1 + bass)


def label_to_id(label: str) -> int:
    """Map a Harte label (``A:min7``, ``C/3``, ``N``) to a 25-class basic id.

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
    """Transpose a 25-class basic id; N and IGNORE are unchanged."""
    if chord_id <= NO_CHORD:
        return chord_id
    quality, root = divmod(chord_id - 1, 12)
    return 1 + quality * 12 + (root + semitones) % 12


def transpose_chord(chord: tuple[int, int, int], semitones: int) -> tuple[int, int, int]:
    """Transpose a structured ``(root_id, quality_id, bass_id)``; N and IGNORE are unchanged."""
    root_id, quality_id, bass_id = chord
    if root_id > NO_CHORD:
        root_id = 1 + (root_id - 1 + semitones) % 12
    if bass_id > NO_CHORD:
        bass_id = 1 + (bass_id - 1 + semitones) % 12
    return (root_id, quality_id, bass_id)


def quality_to_basic(quality_id: int) -> int:
    """Map a quality id to 0 (N), 1 (major family), or 2 (minor family); IGNORE stays IGNORE."""
    if quality_id <= NO_CHORD:
        return quality_id
    return 2 if quality_id in BASIC_MINOR_QUALITIES else 1


def format_chord(
    root_id: int,
    quality_id: int,
    bass_id: int = NO_CHORD,
    *,
    mode: str = "rich",
    semitones: int = 0,
) -> str:
    """Format structured ids as a musician-friendly chord symbol in ``basic`` or ``rich`` mode."""
    if mode not in ("basic", "rich"):
        raise ValueError(f"mode must be 'basic' or 'rich', got {mode!r}")
    if root_id <= NO_CHORD or quality_id <= NO_CHORD:
        return "N"
    root = (root_id - 1 + semitones) % 12
    if mode == "basic":
        suffix = "m" if quality_id in BASIC_MINOR_QUALITIES else ""
        return f"{NOTES[root]}{suffix}"
    suffix = QUALITY_SUFFIX[QUALITIES[quality_id]]
    symbol = f"{NOTES[root]}{suffix}"
    if bass_id > NO_CHORD:
        bass = (bass_id - 1 + semitones) % 12
        if bass != root:
            symbol = f"{symbol}/{NOTES[bass]}"
    return symbol
