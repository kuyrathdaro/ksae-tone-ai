"""AAM (Artificial Audio Multitracks) .arff annotations to .lab files for ``prepare``."""

import csv
import re
from pathlib import Path

from .chords import parse_chord

_NO_CHORD_TOKENS = frozenset(
    {"", "?", "n", "nc", "n.c.", "none", "no_chord", "nochord", "bass note exception"}
)
_PITCH = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_SEMITONE_TO_DEGREE = {
    0: "1",
    1: "b2",
    2: "2",
    3: "b3",
    4: "3",
    5: "4",
    6: "b5",
    7: "5",
    8: "b6",
    9: "6",
    10: "b7",
    11: "7",
}
_SHORTHAND = re.compile(
    r"^(?P<note>[A-G])(?P<acc>[#b]*)"
    r"(?P<qual>maj13|maj11|maj9|maj7|maj6|maj|minmaj7|min13|min11|min9|min7|min6|min"
    r"|m7b5|hdim7|dim7|dim|aug|sus2|sus4|m13|m11|m9|m7|m6|m|13|11|9|7|6|5|)?"
    r"(?:/(?P<bass>[A-G][#b]*|[#b]*\d+))?$"
)
_SHORTHAND_QUALITY = {
    "": "maj",
    "maj": "maj",
    "m": "min",
    "min": "min",
    "m6": "min6",
    "min6": "min6",
    "m7": "min7",
    "min7": "min7",
    "m9": "min9",
    "min9": "min9",
    "m11": "min11",
    "min11": "min11",
    "m13": "min13",
    "min13": "min13",
    "minmaj7": "minmaj7",
    "m7b5": "hdim7",
    "hdim7": "hdim7",
    "dim": "dim",
    "dim7": "dim7",
    "aug": "aug",
    "sus2": "sus2",
    "sus4": "sus4",
    "6": "6",
    "maj6": "maj6",
    "7": "7",
    "9": "9",
    "11": "11",
    "13": "13",
    "maj7": "maj7",
    "maj9": "maj9",
    "maj11": "maj11",
    "maj13": "maj13",
    "5": "5",
}


def normalize_chord_label(raw: str) -> str:
    """Normalize an AAM chord value (Harte, shorthand, or AAM sentinel) into valid Harte syntax."""
    text = raw.strip().strip("'\"")
    if text.lower() in _NO_CHORD_TOKENS:
        return "N"
    if text == "X":
        return "X"
    # Already valid Harte notation? Keep as-is.
    try:
        parse_chord(text)
        return text
    except ValueError:
        pass

    # Support Harte quality with a note-name slash bass (e.g. "G:maj/B" -> "G:maj/3").
    if ":" in text and "/" in text:
        head, bass_part = text.rsplit("/", 1)
        note_match = re.fullmatch(r"([A-G])([#b]*)", bass_part)
        root_match = re.match(r"([A-G])([#b]*)", head)
        if note_match and root_match:
            root_pc = (
                _PITCH[root_match.group(1)]
                + root_match.group(2).count("#")
                - root_match.group(2).count("b")
            ) % 12
            bass_pc = (
                _PITCH[note_match.group(1)]
                + note_match.group(2).count("#")
                - note_match.group(2).count("b")
            ) % 12
            candidate = f"{head}/{_SEMITONE_TO_DEGREE[(bass_pc - root_pc) % 12]}"
            parse_chord(candidate)
            return candidate

    match = _SHORTHAND.fullmatch(text)
    if match is None:
        raise ValueError(f"Unsupported AAM chord label: {raw!r}")
    root_str = f"{match['note']}{match['acc']}"
    root_pc = (_PITCH[match["note"]] + match["acc"].count("#") - match["acc"].count("b")) % 12
    qual = _SHORTHAND_QUALITY[match["qual"] or ""]
    harte = f"{root_str}:{qual}"
    bass_raw = match["bass"]
    if bass_raw:
        note_match = re.fullmatch(r"([A-G])([#b]*)", bass_raw)
        if note_match:
            bass_pc = (
                _PITCH[note_match.group(1)]
                + note_match.group(2).count("#")
                - note_match.group(2).count("b")
            ) % 12
            harte = f"{harte}/{_SEMITONE_TO_DEGREE[(bass_pc - root_pc) % 12]}"
        else:
            harte = f"{harte}/{bass_raw}"
    parse_chord(harte)
    return harte


def _find_column(names: list[str], candidates: set[str]) -> int | None:
    for idx, name in enumerate(names):
        if name.lower() in candidates:
            return idx
    return None


def read_arff_chords(path: Path) -> list[tuple[float, float, str]]:
    """Read one AAM ``.arff`` annotation file into merged ``(start, end, harte_label)`` rows."""
    attributes: list[str] = []
    data_lines: list[str] = []
    in_data = False

    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("%"):
            continue
        lower = line.lower()
        if not in_data:
            if lower.startswith("@attribute"):
                parts = line.split(None, 2)
                if len(parts) >= 2:
                    attributes.append(parts[1].strip("'\""))
            elif lower == "@data":
                in_data = True
        else:
            data_lines.append(line)

    if not attributes or not data_lines:
        raise ValueError(f"{path}: missing @attribute or @data section")

    time_idx = _find_column(attributes, {"time", "onset", "start", "timestamp", "seconds"})
    chord_idx = _find_column(attributes, {"chord", "chords", "chord_label", "label"})
    end_idx = _find_column(attributes, {"end", "offset", "stop"})
    dur_idx = _find_column(attributes, {"duration", "dur"})
    if time_idx is None or chord_idx is None:
        raise ValueError(
            f"{path}: expected time and chord attributes, found {attributes}"
        )

    events: list[tuple[float, float | None, str]] = []
    for row_num, row in enumerate(csv.reader(data_lines, skipinitialspace=True), 1):
        if not row:
            continue
        if max(time_idx, chord_idx) >= len(row):
            raise ValueError(f"{path}: data row {row_num} has too few columns")
        try:
            start = float(row[time_idx])
            end: float | None = None
            if end_idx is not None and end_idx < len(row):
                end = float(row[end_idx])
            elif dur_idx is not None and dur_idx < len(row):
                end = start + float(row[dur_idx])
            label = normalize_chord_label(row[chord_idx])
        except ValueError as error:
            raise ValueError(f"{path}: row {row_num}: {error}") from error
        events.append((start, end, label))

    if not events:
        raise ValueError(f"{path}: no chord rows in @data")

    # Infer missing end times from the next event timestamp (and median beat step for the tail).
    steps = [
        events[i + 1][0] - events[i][0]
        for i in range(len(events) - 1)
        if events[i + 1][0] > events[i][0]
    ]
    default_step = sorted(steps)[len(steps) // 2] if steps else 0.5

    raw_segments: list[tuple[float, float, str]] = []
    if events[0][0] > 0.05:
        raw_segments.append((0.0, events[0][0], "N"))

    for i, (start, end, label) in enumerate(events):
        if end is None:
            end = events[i + 1][0] if i + 1 < len(events) else start + default_step
        if end <= start:
            continue
        raw_segments.append((start, end, label))

    # Merge consecutive segments sharing the same chord label.
    merged: list[tuple[float, float, str]] = []
    for start, end, label in raw_segments:
        if merged and merged[-1][2] == label and abs(merged[-1][1] - start) < 1e-4:
            merged[-1] = (merged[-1][0], end, label)
        else:
            merged.append((start, end, label))
    return merged


def _output_stem(source: Path, audio_suffix: str) -> str:
    stem = source.stem
    for tag in ("_beatinfo", "_chords", "_chord"):
        if stem.endswith(tag):
            stem = stem[: -len(tag)]
            break
    return f"{stem}_{audio_suffix}" if audio_suffix else stem


def convert(
    annotation_dir: str | Path,
    labels_dir: str | Path,
    audio_suffix: str = "mix",
) -> list[Path]:
    """Convert AAM ``.arff`` annotations into ``.lab`` files named after the audio mixes.

    Matches ``*_beatinfo.arff`` (or ``*_chords.arff`` / ``*.arff`` if none are present).
    For example, ``0001_beatinfo.arff`` becomes ``0001_mix.lab`` to pair with ``0001_mix.mp3``.
    """
    root = Path(annotation_dir)
    sources = sorted(root.rglob("*_beatinfo.arff"))
    if not sources:
        sources = sorted(root.rglob("*_chords.arff"))
    if not sources:
        sources = sorted(root.rglob("*.arff"))
    if not sources:
        raise ValueError(f"No AAM .arff annotation files in {annotation_dir}")

    # Validate every annotation before writing anything.
    parsed = [(source, read_arff_chords(source)) for source in sources]
    out_root = Path(labels_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for source, segments in parsed:
        rel_parent = source.relative_to(root).parent
        target = out_root / rel_parent / f"{_output_stem(source, audio_suffix)}.lab"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            "".join(f"{start:.6f} {end:.6f} {label}\n" for start, end, label in segments),
            encoding="utf-8",
        )
        written.append(target)
    return written
