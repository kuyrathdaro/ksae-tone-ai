"""GuitarSet chord annotations (.jams) to the .lab files that ``prepare`` reads."""

import json
from pathlib import Path

from .chords import parse_chord


def read_chords(path: Path) -> list[tuple[float, float, str]]:
    """Read the lead-sheet chords of one .jams file as (start, end, label).

    GuitarSet stores two chord annotations: first the lead sheet given to the player, then
    chords inferred from the played notes. The lead sheet names the intended harmony.
    """
    annotations = json.loads(path.read_text(encoding="utf-8"))["annotations"]
    chords = [a["data"] for a in annotations if a["namespace"] == "chord"]
    if not chords or not chords[0]:
        raise ValueError(f"{path}: no chord annotation")
    segments = []
    for item in chords[0]:
        label = item["value"]
        try:
            parse_chord(label)
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        segments.append((item["time"], item["time"] + item["duration"], label))
    return segments


def convert(annotation_dir: str | Path, labels_dir: str | Path, audio: str = "mic") -> list[Path]:
    """Write one .lab file per comping excerpt, named after its audio file.

    ``audio`` is the recording to pair with: ``mic`` (audio_mono-mic.zip) or ``mix``
    (audio_mono-pickup_mix.zip). Solo excerpts are skipped: they are single-note melodies that
    carry the chords of the matching comping excerpt, which are not what the audio plays.
    """
    sources = sorted(Path(annotation_dir).rglob("*_comp.jams"))
    if not sources:
        raise ValueError(f"No GuitarSet *_comp.jams files in {annotation_dir}")
    # Read every file first, so a bad one fails before anything is written.
    songs = {source.stem: read_chords(source) for source in sources}
    labels_dir = Path(labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, segments in songs.items():
        target = labels_dir / f"{name}_{audio}.lab"
        target.write_text(
            "".join(f"{start:.6f} {end:.6f} {label}\n" for start, end, label in segments),
            encoding="utf-8",
        )
        written.append(target)
    return written
