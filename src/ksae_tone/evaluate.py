"""Benchmark an exported ONNX chord model against ground-truth Harte ``.lab`` files."""

from pathlib import Path

import numpy as np

from .chords import BASSES, IGNORE, NO_CHORD, QUALITIES, ROOTS, parse_chord, quality_to_basic
from .decode import VIDEO_SUFFIXES, ChordPredictor

EVAL_MEDIA_SUFFIXES = (
    {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a", ".aac", ".aif", ".aiff"} | VIDEO_SUFFIXES
)


def read_lab_segments(path: Path) -> list[tuple[float, float, tuple[int, int, int]]]:
    """Read ``start end label`` Harte chord lines without importing PyTorch."""
    segments: list[tuple[float, float, tuple[int, int, int]]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            start, end, label = line.split()
            segments.append((float(start), float(end), parse_chord(label)))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: {error}") from error
    return segments


def _pred_segment_tuple(seg: dict) -> tuple[int, int, int]:
    root = seg.get("root")
    quality = seg.get("quality")
    bass = seg.get("bass")
    if not root or not quality or seg.get("basic") == "N" or root == "N" or quality == "N":
        return (NO_CHORD, NO_CHORD, NO_CHORD)
    root_id = ROOTS.index(root) if root in ROOTS else NO_CHORD
    qual_id = QUALITIES.index(quality) if quality in QUALITIES else NO_CHORD
    if root_id == NO_CHORD or qual_id == NO_CHORD:
        return (NO_CHORD, NO_CHORD, NO_CHORD)
    bass_id = BASSES.index(bass) if bass in BASSES and bass != "N" else root_id
    return (root_id, qual_id, bass_id)


def evaluate_segments(
    pred_chords: list[dict],
    ref_segments: list[tuple[float, float, tuple[int, int, int]]],
    duration: float,
    *,
    step_seconds: float = 0.05,
) -> dict:
    """Compare predicted chord segments against reference ``.lab`` tuples on a uniform time grid."""
    if duration <= 0 or step_seconds <= 0:
        raise ValueError("duration and step_seconds must be positive")
    n_steps = max(1, int(round(duration / step_seconds)))
    times = (np.arange(n_steps, dtype=np.float64) + 0.5) * step_seconds

    ref = np.full((n_steps, 3), IGNORE, dtype=np.int64)
    for start, end, chord in ref_segments:
        ref[(times >= start) & (times < end)] = chord

    pred = np.full((n_steps, 3), NO_CHORD, dtype=np.int64)
    for seg in pred_chords:
        start = float(seg["start"])
        end = float(seg["end"])
        pred[(times >= start) & (times < end)] = _pred_segment_tuple(seg)

    valid = ref[:, 0] != IGNORE
    total = int(valid.sum())
    if total == 0:
        return {
            "evaluated_seconds": 0.0,
            "root_accuracy": 0.0,
            "basic_accuracy": 0.0,
            "rich_accuracy": 0.0,
            "bass_accuracy": 0.0,
            "n_accuracy": None,
            "pred_segments": len(pred_chords),
            "ref_segments": len(ref_segments),
            "_counts": {
                "total": 0,
                "root": 0,
                "basic": 0,
                "rich": 0,
                "bass": 0,
                "n_total": 0,
                "n_correct": 0,
            },
        }

    ref_v = ref[valid]
    pred_v = pred[valid]

    root_ok = pred_v[:, 0] == ref_v[:, 0]
    ref_basic_q = np.array([quality_to_basic(int(q)) for q in ref_v[:, 1]], dtype=np.int64)
    pred_basic_q = np.array([quality_to_basic(int(q)) for q in pred_v[:, 1]], dtype=np.int64)
    basic_ok = root_ok & (pred_basic_q == ref_basic_q)
    rich_ok = root_ok & (pred_v[:, 1] == ref_v[:, 1]) & (pred_v[:, 2] == ref_v[:, 2])
    bass_ok = pred_v[:, 2] == ref_v[:, 2]

    n_mask = ref_v[:, 0] == NO_CHORD
    n_total = int(n_mask.sum())
    n_correct = int((pred_v[n_mask, 0] == NO_CHORD).sum()) if n_total > 0 else 0

    return {
        "evaluated_seconds": round(total * step_seconds, 2),
        "root_accuracy": round(float(root_ok.mean()), 4),
        "basic_accuracy": round(float(basic_ok.mean()), 4),
        "rich_accuracy": round(float(rich_ok.mean()), 4),
        "bass_accuracy": round(float(bass_ok.mean()), 4),
        "n_accuracy": round(n_correct / n_total, 4) if n_total > 0 else None,
        "pred_segments": len(pred_chords),
        "ref_segments": len(ref_segments),
        "_counts": {
            "total": total,
            "root": int(root_ok.sum()),
            "basic": int(basic_ok.sum()),
            "rich": int(rich_ok.sum()),
            "bass": int(bass_ok.sum()),
            "n_total": n_total,
            "n_correct": n_correct,
        },
    }


def _index_files(root: Path, suffixes: set[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in suffixes:
            key = path.relative_to(root).with_suffix("").as_posix()
            if key in files:
                raise ValueError(f"Duplicate files for {key!r}: {files[key]} and {path}")
            files[key] = path
    return files


def evaluate_directory(
    audio_dir: str | Path,
    labels_dir: str | Path,
    model_dir: str | Path,
    *,
    smooth_frames: int = 5,
    min_duration: float = 0.35,
    bass_threshold: float = 0.5,
    hmm_penalty: float = 2.0,
    beat_sync: bool = True,
    separate: bool = False,
    step_seconds: float = 0.05,
) -> dict:
    """Evaluate ``model_dir`` across every paired audio/video + ``.lab`` song."""
    audio_root = Path(audio_dir)
    labels_root = Path(labels_dir)
    audio_files = _index_files(audio_root, EVAL_MEDIA_SUFFIXES)
    label_files = _index_files(labels_root, {".lab"})
    paired = sorted(set(audio_files) & set(label_files))
    if not paired:
        raise ValueError(
            f"No matching audio/video + .lab pairs found in {audio_root} and {labels_root}"
        )

    predictor = ChordPredictor(model_dir)
    totals = {
        "total": 0,
        "root": 0,
        "basic": 0,
        "rich": 0,
        "bass": 0,
        "n_total": 0,
        "n_correct": 0,
        "pred_segments": 0,
        "ref_segments": 0,
    }
    songs: list[dict] = []

    for song in paired:
        ref_segments = read_lab_segments(label_files[song])
        result = predictor.predict_file(
            audio_files[song],
            smooth_frames=smooth_frames,
            min_duration=min_duration,
            bass_threshold=bass_threshold,
            hmm_penalty=hmm_penalty,
            beat_sync=beat_sync,
            separate=separate,
        )
        metrics = evaluate_segments(
            result["chords"],
            ref_segments,
            float(result["duration"]),
            step_seconds=step_seconds,
        )
        counts = metrics.pop("_counts")
        for key in ("total", "root", "basic", "rich", "bass", "n_total", "n_correct"):
            totals[key] += counts[key]
        totals["pred_segments"] += metrics["pred_segments"]
        totals["ref_segments"] += metrics["ref_segments"]
        songs.append({"song": song, "duration": result["duration"], **metrics})

    denom = max(1, totals["total"])
    overall = {
        "songs": len(songs),
        "evaluated_seconds": round(totals["total"] * step_seconds, 2),
        "root_accuracy": round(totals["root"] / denom, 4),
        "basic_accuracy": round(totals["basic"] / denom, 4),
        "rich_accuracy": round(totals["rich"] / denom, 4),
        "bass_accuracy": round(totals["bass"] / denom, 4),
        "n_accuracy": (
            round(totals["n_correct"] / totals["n_total"], 4) if totals["n_total"] > 0 else None
        ),
        "pred_segments": totals["pred_segments"],
        "ref_segments": totals["ref_segments"],
    }
    return {
        "model_version": predictor.version,
        "settings": {
            "smooth_frames": smooth_frames,
            "min_duration": min_duration,
            "bass_threshold": bass_threshold,
            "hmm_penalty": hmm_penalty,
            "beat_sync": beat_sync,
            "separate": separate,
        },
        "overall": overall,
        "songs": songs,
    }
