"""Data preparation (multi-dataset audio + .lab to .npz), grouped splits, and augmentations."""

import json
import random
import re
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import librosa
import numpy as np
import torch
from torch.utils.data import Dataset

from .chords import IGNORE, NO_CHORD, parse_chord
from .features import FeatureConfig, extract, extract_file

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}
MANIFEST = "manifest.json"
VALID_GROUP_BY = frozenset({"auto", "song", "parent", "guitarset"})

# GuitarSet filenames look like "00_BN1-129-Eb_comp_mic" (player_progression-tempo-key_type).
_GUITARSET_PATTERN = re.compile(r"^\d{2}_(?P<prog>[A-Za-z]+\d+-\d+-[A-G][#b]?)(?:_|$)")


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


def song_group(song: str, strategy: str = "auto") -> str:
    """Map a song key to a split group so related recordings stay on the same side of train/val."""
    if strategy not in VALID_GROUP_BY:
        raise ValueError(f"group_by must be one of {sorted(VALID_GROUP_BY)}, got {strategy!r}")
    if strategy == "song":
        return song
    if strategy == "parent":
        parent = Path(song).parent.as_posix()
        return song if parent in ("", ".") else parent
    match = _GUITARSET_PATTERN.match(Path(song).name)
    if match:
        return f"guitarset:{match['prog']}"
    return song


def split_songs(
    songs: list[str],
    val_fraction: float = 0.15,
    seed: int = 0,
    group_by: str = "auto",
) -> tuple[list[str], list[str]]:
    """Split song keys into ``(train, val)`` keeping every group intact."""
    if len(songs) < 2:
        raise ValueError(f"Need at least 2 songs to split, found {len(songs)}")

    grouped: dict[str, list[str]] = defaultdict(list)
    for song in songs:
        grouped[song_group(song, group_by)].append(song)

    group_keys = sorted(grouped)
    if len(group_keys) < 2:
        # Fallback when every song belongs to one group (e.g. a tiny synthetic subset).
        shuffled = songs.copy()
        random.Random(seed).shuffle(shuffled)
        n_val = min(max(1, round(len(songs) * val_fraction)), len(songs) - 1)
        return sorted(shuffled[n_val:]), sorted(shuffled[:n_val])

    random.Random(seed).shuffle(group_keys)
    n_val_groups = min(max(1, round(len(group_keys) * val_fraction)), len(group_keys) - 1)
    val_groups = set(group_keys[:n_val_groups])
    train = sorted(song for key in group_keys if key not in val_groups for song in grouped[key])
    val = sorted(song for key in group_keys if key in val_groups for song in grouped[key])
    return train, val


def _mix_vocal(
    song_audio: np.ndarray,
    vocal_audio: np.ndarray,
    rng: random.Random,
    snr_db_range: tuple[float, float],
) -> np.ndarray:
    """Overlay a singing vocal clip onto an instrumental song at a random RMS SNR."""
    n = len(song_audio)
    if len(vocal_audio) == 0 or n == 0:
        return song_audio
    if len(vocal_audio) >= n:
        start = rng.randint(0, len(vocal_audio) - n)
        vocal = vocal_audio[start : start + n]
    else:
        repeats = (n + len(vocal_audio) - 1) // len(vocal_audio)
        vocal = np.tile(vocal_audio, repeats)[:n]

    song_rms = float(np.sqrt(np.mean(song_audio * song_audio))) + 1e-6
    vocal_rms = float(np.sqrt(np.mean(vocal * vocal))) + 1e-6
    snr_db = rng.uniform(snr_db_range[0], snr_db_range[1])
    # Positive SNR = music louder than vocal; negative = vocal louder than music (ballads).
    vocal_scale = (song_rms / vocal_rms) * (10.0 ** (-snr_db / 20.0))
    return (song_audio + vocal * vocal_scale).astype(np.float32)


def prepare_many(
    sources: list[tuple[str, str | Path, str | Path]],
    out_dir: str | Path,
    *,
    val_fraction: float = 0.15,
    seed: int = 0,
    group_by: str = "auto",
    non_music_dir: str | Path | None = None,
    vocals_dir: str | Path | None = None,
    vocal_copies: int = 1,
    vocal_snr_db: tuple[float, float] = (-4.0, 8.0),
    config: FeatureConfig | None = None,
) -> dict:
    """Prepare one or more ``(name, audio_dir, labels_dir)`` datasets into one manifest.

    Optional ``non_music_dir`` adds speech/ambient/silence clips labeled ``N`` (for MV intros).
    Optional ``vocals_dir`` overlays singing vocals onto training songs only (zero val leakage).
    """
    if not sources:
        raise ValueError("At least one (name, audio_dir, labels_dir) source is required")
    config = config or FeatureConfig()
    out_dir = Path(out_dir)

    paired: dict[str, tuple[Path, Path]] = {}
    source_counts: dict[str, int] = {}
    for name, audio_dir, labels_dir in sources:
        audio = _index(Path(audio_dir), AUDIO_SUFFIXES)
        labels = _index(Path(labels_dir), {".lab"})
        common = sorted(audio.keys() & labels.keys())
        unpaired = sorted(audio.keys() ^ labels.keys())
        if unpaired:
            prefix = f"[{name}] " if name else ""
            print(f"{prefix}Skipping {len(unpaired)} files without a partner, e.g. {unpaired[:5]}")
        for rel in common:
            key = f"{name}/{rel}" if name else rel
            if key in paired:
                raise ValueError(f"Duplicate song key across datasets: {key}")
            paired[key] = (audio[rel], labels[rel])
        source_counts[name or "default"] = len(common)

    songs = sorted(paired)
    if len(songs) < 2:
        raise ValueError(f"Need at least 2 audio/.lab pairs to split, found {len(songs)}")

    # Validate every label file before slow feature extraction.
    segments = {song: read_lab(paired[song][1]) for song in songs}
    train_songs, val_songs = split_songs(
        songs, val_fraction=val_fraction, seed=seed, group_by=group_by
    )
    train_set = set(train_songs)

    vocal_clips: list[np.ndarray] = []
    if vocals_dir is not None:
        vocal_paths = list(_index(Path(vocals_dir), AUDIO_SUFFIXES).values())
        if not vocal_paths:
            raise ValueError(f"No audio files found in vocals_dir: {vocals_dir}")
        for vpath in vocal_paths:
            vaudio, _ = librosa.load(vpath, sr=config.sample_rate, mono=True)
            if vaudio.size > 0:
                vocal_clips.append(np.asarray(vaudio, dtype=np.float32))

    rng = random.Random(seed)
    augmented_train: list[str] = []
    for number, song in enumerate(songs, 1):
        audio_path = paired[song][0]
        if vocal_clips and song in train_set and vocal_copies > 0:
            raw_audio, _ = librosa.load(audio_path, sr=config.sample_rate, mono=True)
            raw_audio = np.asarray(raw_audio, dtype=np.float32)
            features = extract(raw_audio, config)
        else:
            raw_audio = None
            features = extract_file(audio_path, config)

        lbls = frame_labels(segments[song], len(features), config.frame_seconds)
        target = out_dir / f"{song}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(target, features=features, labels=lbls)
        print(f"[{number}/{len(songs)}] {song}: {len(features)} frames")

        if raw_audio is not None and vocal_clips and song in train_set:
            for copy_idx in range(1, vocal_copies + 1):
                mixed = _mix_vocal(raw_audio, rng.choice(vocal_clips), rng, vocal_snr_db)
                aug_key = f"{song}__vocal{copy_idx}"
                aug_target = out_dir / f"{aug_key}.npz"
                aug_target.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(aug_target, features=extract(mixed, config), labels=lbls)
                augmented_train.append(aug_key)

    train_songs = sorted(train_songs + augmented_train)

    # Optional non-music clips (speech, silence, SFX) labeled N=(0,0,0) for MV intro robustness.
    if non_music_dir is not None:
        non_music = _index(Path(non_music_dir), AUDIO_SUFFIXES)
        if not non_music:
            raise ValueError(f"No audio files found in non_music_dir: {non_music_dir}")
        nm_keys: list[str] = []
        for rel, path in non_music.items():
            key = f"non_music/{rel}"
            features = extract_file(path, config)
            lbls = np.full((len(features), 3), NO_CHORD, dtype=np.int64)
            target = out_dir / f"{key}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, features=features, labels=lbls)
            nm_keys.append(key)
        if len(nm_keys) == 1:
            train_songs = sorted(train_songs + nm_keys)
        else:
            nm_train, nm_val = split_songs(
                nm_keys, val_fraction=val_fraction, seed=seed, group_by="song"
            )
            train_songs = sorted(train_songs + nm_train)
            val_songs = sorted(val_songs + nm_val)
        source_counts["non_music"] = len(nm_keys)

    manifest = {
        "features": asdict(config),
        "group_by": group_by,
        "sources": source_counts,
        "train": train_songs,
        "val": val_songs,
    }
    (out_dir / MANIFEST).write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def prepare(
    audio_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    val_fraction: float = 0.15,
    seed: int = 0,
    config: FeatureConfig | None = None,
    *,
    group_by: str = "auto",
    non_music_dir: str | Path | None = None,
    vocals_dir: str | Path | None = None,
    vocal_copies: int = 1,
) -> dict:
    """Pair audio with .lab files by relative path, extract features, split by song/group."""
    return prepare_many(
        [("", audio_dir, labels_dir)],
        out_dir,
        val_fraction=val_fraction,
        seed=seed,
        group_by=group_by,
        non_music_dir=non_music_dir,
        vocals_dir=vocals_dir,
        vocal_copies=vocal_copies,
        config=config,
    )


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


def tuning_jitter(features: np.ndarray, bin_shift: float) -> np.ndarray:
    """Shift CQT bins by a fractional offset (e.g. +-0.6 bins ~= +-30 cents)."""
    if abs(bin_shift) < 1e-4 or features.size == 0:
        return features
    n_bins = features.shape[1]
    src = np.arange(n_bins, dtype=np.float32) - float(bin_shift)
    lo = np.floor(src).astype(np.int64)
    hi = lo + 1
    alpha = (src - lo)[None, :]
    lo_valid = (lo >= 0) & (lo < n_bins)
    hi_valid = (hi >= 0) & (hi < n_bins)
    lo_vals = np.where(lo_valid[None, :], features[:, np.clip(lo, 0, n_bins - 1)], 0.0)
    hi_vals = np.where(hi_valid[None, :], features[:, np.clip(hi, 0, n_bins - 1)], 0.0)
    return ((1.0 - alpha) * lo_vals + alpha * hi_vals).astype(np.float32)


class ChordDataset(Dataset):
    """Whole songs, or random fixed-length windows with pitch, tuning, and noise augmentations."""

    def __init__(
        self,
        data_dir,
        songs,
        bins_per_octave: int,
        window: int | None = None,
        windows_per_song: int = 8,
        max_shift: int = 5,
        tuning_jitter_bins: float = 0.0,
        feature_noise: float = 0.0,
        silence_prob: float = 0.0,
    ):
        self.items = []
        for song in songs:
            with np.load(Path(data_dir) / f"{song}.npz") as item:
                self.items.append((item["features"], item["labels"]))
        self.bins_per_octave = bins_per_octave
        self.window = window
        self.windows_per_song = windows_per_song if window else 1
        self.max_shift = max_shift
        self.tuning_jitter_bins = tuning_jitter_bins
        self.feature_noise = feature_noise
        self.silence_prob = silence_prob

    def __len__(self) -> int:
        return len(self.items) * self.windows_per_song

    def __getitem__(self, index: int):
        features, labels = self.items[index % len(self.items)]
        if self.window:
            # Optional synthetic silence/ambient N window so quiet/unpitched audio maps to N.
            if self.silence_prob > 0 and float(torch.rand(())) < self.silence_prob:
                n_bins = features.shape[1]
                noise = (torch.rand((self.window, n_bins)) * 0.02).numpy().astype(np.float32)
                return torch.from_numpy(noise), torch.zeros((self.window, 3), dtype=torch.long)

            # torch's RNG, because each DataLoader worker gets its own torch seed.
            start = int(torch.randint(max(1, len(features) - self.window + 1), ()))
            features = features[start : start + self.window]
            labels = labels[start : start + self.window]
            semitones = int(torch.randint(-self.max_shift, self.max_shift + 1, ()))
            features, labels = pitch_shift(features, labels, semitones, self.bins_per_octave)
            if self.tuning_jitter_bins > 0:
                delta = (float(torch.rand(())) * 2.0 - 1.0) * self.tuning_jitter_bins
                features = tuning_jitter(features, delta)
            if self.feature_noise > 0:
                noise = (
                    (torch.randn(features.shape) * self.feature_noise).numpy().astype(np.float32)
                )
                features = np.maximum(0.0, features + noise)
            missing = self.window - len(features)
            if missing:
                features = np.pad(features, ((0, missing), (0, 0)))
                labels = np.pad(labels, ((0, missing), (0, 0)), constant_values=IGNORE)
        return torch.from_numpy(features), torch.from_numpy(labels)
