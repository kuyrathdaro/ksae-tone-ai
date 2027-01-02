"""Decode structured model logits into smoothed Basic & Rich chord segments."""

import json
import shutil
import subprocess
from pathlib import Path

import librosa
import numpy as np
import onnxruntime

from .chords import (
    BASIC_MAJOR_QUALITIES,
    BASIC_MINOR_QUALITIES,
    NO_CHORD,
    QUALITIES,
    format_chord,
)

OUTPUT_NAMES = ("root_logits", "quality_logits", "bass_logits")
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".m4a"}

_MAJOR_INDICES = np.array(sorted(BASIC_MAJOR_QUALITIES), dtype=np.int64)
_MINOR_INDICES = np.array(sorted(BASIC_MINOR_QUALITIES), dtype=np.int64)
_MAJ_ID = QUALITIES.index("maj")
_MIN_ID = QUALITIES.index("min")


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _smooth_probs(probs: np.ndarray, window: int) -> np.ndarray:
    """Center-weighted triangular moving average over time frames."""
    if window <= 1 or len(probs) <= 1:
        return probs
    radius = window // 2
    if radius == 0:
        return probs
    kernel = np.concatenate([np.arange(1, radius + 2), np.arange(radius, 0, -1)]).astype(np.float32)
    kernel /= kernel.sum()
    padded = np.pad(probs, ((radius, radius), (0, 0)), mode="edge")
    out = np.empty_like(probs)
    for col in range(probs.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode="valid")
    return out


def decode_frames(
    root_logits: np.ndarray,
    quality_logits: np.ndarray,
    bass_logits: np.ndarray,
    *,
    smooth_frames: int = 5,
    bass_threshold: float = 0.5,
    transpose: int = 0,
) -> tuple[list[str], list[str]]:
    """Decode frame-level logits ``(frames, C)`` into aligned ``(basic, rich)`` chord lists.

    Basic mode merges probabilities across each major/minor family before choosing, which is
    more stable than simply stripping suffixes from the top rich prediction.
    """
    root_probs = _smooth_probs(_softmax(np.asarray(root_logits, dtype=np.float32)), smooth_frames)
    qual_probs = _smooth_probs(
        _softmax(np.asarray(quality_logits, dtype=np.float32)), smooth_frames
    )
    bass_probs = _smooth_probs(_softmax(np.asarray(bass_logits, dtype=np.float32)), smooth_frames)

    basic_labels: list[str] = []
    rich_labels: list[str] = []
    for i in range(len(root_probs)):
        root_id = int(root_probs[i].argmax())

        # Basic mode: sum probabilities across major-family vs minor-family qualities.
        p_n = float(qual_probs[i, NO_CHORD])
        p_maj = float(qual_probs[i, _MAJOR_INDICES].sum())
        p_min = float(qual_probs[i, _MINOR_INDICES].sum())
        if root_id == NO_CHORD or p_n >= max(p_maj, p_min):
            basic = "N"
        else:
            basic = format_chord(
                root_id, _MIN_ID if p_min > p_maj else _MAJ_ID, mode="basic", semitones=transpose
            )

        # Rich mode: full root + quality + confident slash bass.
        qual_id = int(qual_probs[i].argmax())
        if root_id == NO_CHORD or qual_id == NO_CHORD:
            rich = "N"
        else:
            best_bass = 1 + int(bass_probs[i, 1:].argmax())
            bass_id = best_bass if bass_probs[i, best_bass] >= bass_threshold else root_id
            rich = format_chord(root_id, qual_id, bass_id, mode="rich", semitones=transpose)

        basic_labels.append(basic)
        rich_labels.append(rich)
    return basic_labels, rich_labels


def _coalesce(segments: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for seg in segments:
        if merged and merged[-1]["basic"] == seg["basic"] and merged[-1]["rich"] == seg["rich"]:
            merged[-1]["end"] = seg["end"]
        else:
            merged.append(dict(seg))
    return merged


def merge_segments(
    basic_labels: list[str],
    rich_labels: list[str],
    frame_seconds: float,
    duration: float,
    *,
    min_duration: float = 0.35,
) -> list[dict]:
    """Group frame labels into gapless ``{start, end, basic, rich}`` chord segments."""
    n = len(basic_labels)
    if n == 0 or duration <= 0:
        return []

    segments: list[dict] = []
    run_start = 0
    for i in range(1, n + 1):
        if (
            i == n
            or basic_labels[i] != basic_labels[run_start]
            or rich_labels[i] != rich_labels[run_start]
        ):
            start_s = 0.0 if run_start == 0 else min(duration, (run_start - 0.5) * frame_seconds)
            end_s = duration if i == n else min(duration, (i - 0.5) * frame_seconds)
            segments.append(
                {
                    "start": start_s,
                    "end": end_s,
                    "basic": basic_labels[run_start],
                    "rich": rich_labels[run_start],
                }
            )
            run_start = i

    # Absorb transient segments shorter than min_duration into their longer neighbor.
    if min_duration > 0:
        while len(segments) > 1:
            shortest = min(
                range(len(segments)),
                key=lambda idx: segments[idx]["end"] - segments[idx]["start"],
            )
            if segments[shortest]["end"] - segments[shortest]["start"] >= min_duration:
                break
            seg = segments.pop(shortest)
            left_len = (
                segments[shortest - 1]["end"] - segments[shortest - 1]["start"]
                if shortest > 0
                else -1.0
            )
            right_len = (
                segments[shortest]["end"] - segments[shortest]["start"]
                if shortest < len(segments)
                else -1.0
            )
            if left_len >= right_len:
                segments[shortest - 1]["end"] = seg["end"]
            else:
                segments[shortest]["start"] = seg["start"]
            segments = _coalesce(segments)

    return [
        {
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "basic": seg["basic"],
            "rich": seg["rich"],
        }
        for seg in segments
    ]


def _load_with_ffmpeg(path: Path, sample_rate: int) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to extract audio from this file")
    result = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg could not decode {path.name}: {detail or 'unknown error'}")
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def load_audio(path: str | Path, sample_rate: int = 22050) -> np.ndarray:
    """Load mono float32 audio from an audio file or MV video file."""
    path = Path(path)
    if path.suffix.lower() in VIDEO_SUFFIXES and shutil.which("ffmpeg"):
        return _load_with_ffmpeg(path, sample_rate)
    try:
        audio, _ = librosa.load(path, sr=sample_rate, mono=True)
        return np.asarray(audio, dtype=np.float32)
    except Exception as error:
        if shutil.which("ffmpeg"):
            return _load_with_ffmpeg(path, sample_rate)
        if path.suffix.lower() in VIDEO_SUFFIXES:
            raise RuntimeError("ffmpeg is required to extract audio from video files") from error
        raise ValueError(f"Could not read audio from {path.name}: {error}") from error


class ChordPredictor:
    """Load ``model.onnx`` + ``config.json`` once and predict Basic & Rich chord timelines."""

    def __init__(self, model_dir: str | Path, providers: list[str] | None = None):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        model_path = self.model_dir / "model.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        features = self.config["features"]
        self.sample_rate = int(features["sample_rate"])
        self.hop_length = int(features["hop_length"])
        self.frame_seconds = self.hop_length / self.sample_rate
        self.session = onnxruntime.InferenceSession(
            model_path, providers=providers or ["CPUExecutionProvider"]
        )
        names = [output.name for output in self.session.get_outputs()]
        if tuple(names) != OUTPUT_NAMES:
            raise ValueError(f"Expected ONNX outputs {OUTPUT_NAMES}, got {tuple(names)}")

    def predict_audio(
        self,
        audio: np.ndarray,
        *,
        transpose: int = 0,
        smooth_frames: int = 5,
        min_duration: float = 0.35,
        bass_threshold: float = 0.5,
    ) -> dict:
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("Audio must be a non-empty 1D mono array")
        duration = samples.size / self.sample_rate
        root_logits, quality_logits, bass_logits = self.session.run(
            list(OUTPUT_NAMES), {"audio": samples[None]}
        )
        basic, rich = decode_frames(
            root_logits[0],
            quality_logits[0],
            bass_logits[0],
            smooth_frames=smooth_frames,
            bass_threshold=bass_threshold,
            transpose=transpose,
        )
        chords = merge_segments(
            basic, rich, self.frame_seconds, duration, min_duration=min_duration
        )
        return {"duration": round(duration, 3), "chords": chords}

    def predict_file(self, path: str | Path, **kwargs) -> dict:
        audio = load_audio(path, sample_rate=self.sample_rate)
        return self.predict_audio(audio, **kwargs)
