"""Data preparation (audio + .lab files to .npz) and the training dataset."""

import json
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .chords import IGNORE, NO_CHORD, parse_chord
from .features import FeatureConfig, extract_file

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}
MANIFEST = "manifest.json"


def read_lab(path: Path) -> list[tuple[float, float, tuple[int, int, int]]]:
    """Read ``start end label`` lines (seconds, Harte labels) as structured chord tuples."""
    segments = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            start, end, label = line.split()
            segments.append((float(start), float(end), parse_chord(label)))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return segments


def frame_labels(segments, n_frames: int, frame_seconds: float) -> np.ndarray:
    """Label each frame with ``(root, quality, bass)``; uncovered frames are IGNORE."""
    times = np.arange(n_frames) * frame_seconds
    labels = np.full((n_frames, 3), IGNORE, dtype=np.int64)
    for start, end, chord in segments:
        labels[(times >= start) & (times < end)] = chord
    return labels


def _index(root: Path, suffixes: set[str]) -> dict[str, Path]:
    files = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in suffixes:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in files:
                raise ValueError(f"Two files for the same song: {files[key]} and {path}")
            files[key] = path
    return files


def prepare(
    audio_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    val_fraction: float = 0.15,
    seed: int = 0,
    config: FeatureConfig | None = None,
) -> dict:
    """Pair audio with .lab files by relative path, extract features, split by song."""
    config = config or FeatureConfig()
    out_dir = Path(out_dir)
    audio = _index(Path(audio_dir), AUDIO_SUFFIXES)
    labels = _index(Path(labels_dir), {".lab"})
    songs = sorted(audio.keys() & labels.keys())
    unpaired = sorted(audio.keys() ^ labels.keys())
    if unpaired:
        print(f"Skipping {len(unpaired)} files without a partner, e.g. {unpaired[:5]}")
    if len(songs) < 2:
        raise ValueError(f"Need at least 2 audio/.lab pairs to split, found {len(songs)}")

    # Read every label file first, so a bad one fails before the slow feature extraction.
    segments = {song: read_lab(labels[song]) for song in songs}
    for number, song in enumerate(songs, 1):
        features = extract_file(audio[song], config)
        target = out_dir / f"{song}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            features=features,
            labels=frame_labels(segments[song], len(features), config.frame_seconds),
        )
        print(f"[{number}/{len(songs)}] {song}: {len(features)} frames")

    shuffled = songs.copy()
    random.Random(seed).shuffle(shuffled)
    n_val = min(max(1, round(len(songs) * val_fraction)), len(songs) - 1)
    manifest = {
        "features": asdict(config),
        "train": sorted(shuffled[n_val:]),
        "val": sorted(shuffled[:n_val]),
    }
    (out_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def load_manifest(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / MANIFEST).read_text(encoding="utf-8"))


def pitch_shift(features: np.ndarray, labels: np.ndarray, semitones: int, bins_per_octave: int):
    """Transpose by moving CQT bins and rotating root and bass labels (quality is unchanged)."""
    bins = semitones * bins_per_octave // 12
    shifted = np.zeros_like(features)
    if bins > 0:
        shifted[:, bins:] = features[:, :-bins]
    elif bins < 0:
        shifted[:, :bins] = features[:, -bins:]
    else:
        shifted[:] = features

    transposed = np.array(labels, dtype=np.int64, copy=True)
    for col in (0, 2):  # root and bass rotate by semitones; quality (col 1) stays unchanged
        pitched = transposed[:, col] > NO_CHORD
        transposed[pitched, col] = 1 + (transposed[pitched, col] - 1 + semitones) % 12
    return shifted, transposed


class ChordDataset(Dataset):
    """Whole songs, or random fixed-length windows with pitch shift when ``window`` is set."""

    def __init__(self, data_dir, songs, bins_per_octave: int, window: int | None = None,
                 windows_per_song: int = 8, max_shift: int = 5):
        self.items = []
        for song in songs:
            with np.load(Path(data_dir) / f"{song}.npz") as item:
                self.items.append((item["features"], item["labels"]))
        self.bins_per_octave = bins_per_octave
        self.window = window
        self.windows_per_song = windows_per_song if window else 1
        self.max_shift = max_shift

    def __len__(self) -> int:
        return len(self.items) * self.windows_per_song

    def __getitem__(self, index: int):
        features, labels = self.items[index % len(self.items)]
        if self.window:
            # torch's RNG, because each DataLoader worker gets its own torch seed.
            start = int(torch.randint(max(1, len(features) - self.window + 1), ()))
            features = features[start : start + self.window]
            labels = labels[start : start + self.window]
            semitones = int(torch.randint(-self.max_shift, self.max_shift + 1, ()))
            features, labels = pitch_shift(features, labels, semitones, self.bins_per_octave)
            missing = self.window - len(features)
            if missing:
                features = np.pad(features, ((0, missing), (0, 0)))
                labels = np.pad(labels, ((0, missing), (0, 0)), constant_values=IGNORE)
        return torch.from_numpy(features), torch.from_numpy(labels)
