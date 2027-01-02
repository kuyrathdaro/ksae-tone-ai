"""Decode structured model logits into Chord AI-style timelines, beats, key, and capo hints."""

import json
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import onnxruntime

from .chords import (
    BASIC_MAJOR_QUALITIES,
    BASIC_MINOR_QUALITIES,
    NO_CHORD,
    NOTES,
    QUALITIES,
    format_chord,
)

SCHEMA_VERSION = "1.0"
OUTPUT_NAMES = ("root_logits", "quality_logits", "bass_logits")
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".m4a"}

_MAJOR_INDICES = np.array(sorted(BASIC_MAJOR_QUALITIES), dtype=np.int64)
_MINOR_INDICES = np.array(sorted(BASIC_MINOR_QUALITIES), dtype=np.int64)
_MAJ_ID = QUALITIES.index("maj")
_MIN_ID = QUALITIES.index("min")
_NOTE_TO_SEMITONE = {note: idx for idx, note in enumerate(NOTES)}
_SEMITONE_TO_HARTE_DEGREE = {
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
_OPEN_GUITAR_CHORDS = frozenset({"C", "G", "D", "A", "E", "Am", "Em", "Dm"})

# Diatonic triad sets (semitone offset from tonic, basic family: 1=major, 2=minor).
_MAJOR_KEY_DIATONIC = {(0, 1): 2.0, (2, 2): 1.0, (4, 2): 1.0, (5, 1): 1.5, (7, 1): 1.5, (9, 2): 1.2}
_MINOR_KEY_DIATONIC = {
    (0, 2): 2.0, (3, 1): 1.2, (5, 2): 1.4, (7, 2): 1.2, (7, 1): 1.3, (8, 1): 1.3, (10, 1): 1.2
}


_EPS = 1e-7
_NUM_NON_N_ROOTS = len(NOTES)
_NUM_NON_N_QUALITIES = len(QUALITIES) - 1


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


def viterbi_decode(
    log_probs: np.ndarray,
    transition_penalty: float = 2.0,
    step_penalties: np.ndarray | None = None,
) -> np.ndarray:
    """Find the highest-scoring state path with a uniform change penalty per step in O(T * C)."""
    scores = np.asarray(log_probs, dtype=np.float64)
    n_steps, n_states = scores.shape
    if n_steps == 0:
        return np.empty(0, dtype=np.int64)
    if n_steps == 1 or (transition_penalty <= 0.0 and step_penalties is None):
        return scores.argmax(axis=1).astype(np.int64)

    dp = np.empty((n_steps, n_states), dtype=np.float64)
    back = np.empty((n_steps, n_states), dtype=np.int64)
    state_ids = np.arange(n_states, dtype=np.int64)
    dp[0] = scores[0]
    back[0] = state_ids

    for t in range(1, n_steps):
        penalty = (
            max(0.0, float(step_penalties[t]))
            if step_penalties is not None
            else max(0.0, float(transition_penalty))
        )
        prev = dp[t - 1]
        best_prev_idx = int(prev.argmax())
        switch_val = prev[best_prev_idx] - penalty
        stay_wins = prev >= switch_val
        dp[t] = np.where(stay_wins, prev, switch_val) + scores[t]
        back[t] = np.where(stay_wins, state_ids, best_prev_idx)

    path = np.empty(n_steps, dtype=np.int64)
    path[-1] = int(dp[-1].argmax())
    for t in range(n_steps - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]
    return path


def _build_decode_units(
    n_frames: int,
    *,
    beats: list[dict] | None,
    frame_seconds: float | None,
    beat_sync: bool,
    max_beat_span_seconds: float = 2.0,
) -> list[tuple[int, int, bool]]:
    """Partition ``0..n_frames`` into beat spans (or single frames outside beat-tracked music)."""
    if (
        not beat_sync
        or not beats
        or len(beats) < 2
        or frame_seconds is None
        or frame_seconds <= 0
    ):
        return [(i, i + 1, False) for i in range(n_frames)]

    boundaries = [0]
    for beat in beats:
        idx = int(round(float(beat["time"]) / frame_seconds))
        if 0 < idx < n_frames and idx > boundaries[-1]:
            boundaries.append(idx)
    if boundaries[-1] < n_frames:
        boundaries.append(n_frames)

    if len(boundaries) <= 2:
        return [(i, i + 1, False) for i in range(n_frames)]

    units: list[tuple[int, int, bool]] = []
    for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
        if (end - start) * frame_seconds > max_beat_span_seconds:
            # Keep long non-beat spans (e.g. MV dialogue intros) at frame resolution.
            for idx in range(start, end):
                units.append((idx, idx + 1, False))
        else:
            units.append((start, end, True))
    return units


def _basic_log_probs(root_probs: np.ndarray, qual_probs: np.ndarray) -> np.ndarray:
    """Build 25-class Basic log-probabilities: ``[N, C..B maj, Cm..Bm min]``."""
    p_root_n = root_probs[:, NO_CHORD]
    p_qual_n = qual_probs[:, NO_CHORD]
    p_n = np.clip(p_root_n + p_qual_n - p_root_n * p_qual_n, _EPS, 1.0)
    p_maj = np.clip(qual_probs[:, _MAJOR_INDICES].sum(axis=1), _EPS, 1.0)
    p_min = np.clip(qual_probs[:, _MINOR_INDICES].sum(axis=1), _EPS, 1.0)

    probs = np.empty((len(root_probs), 1 + 2 * _NUM_NON_N_ROOTS), dtype=np.float64)
    probs[:, 0] = p_n
    probs[:, 1 : 1 + _NUM_NON_N_ROOTS] = root_probs[:, 1:] * p_maj[:, None]
    probs[:, 1 + _NUM_NON_N_ROOTS :] = root_probs[:, 1:] * p_min[:, None]
    probs = np.clip(probs, _EPS, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.log(probs)


def _joint_rich_log_probs(root_probs: np.ndarray, qual_probs: np.ndarray) -> np.ndarray:
    """Build 157-class joint ``(root, quality)`` log-probabilities (``0 = N``)."""
    log_r = np.log(np.clip(root_probs, _EPS, 1.0))
    log_q = np.log(np.clip(qual_probs, _EPS, 1.0))
    n_steps = len(root_probs)
    scores = np.empty((n_steps, 1 + _NUM_NON_N_ROOTS * _NUM_NON_N_QUALITIES), dtype=np.float64)
    scores[:, 0] = log_r[:, NO_CHORD] + log_q[:, NO_CHORD]
    joint = log_r[:, 1:, None] + log_q[:, None, 1:]
    scores[:, 1:] = joint.reshape(n_steps, _NUM_NON_N_ROOTS * _NUM_NON_N_QUALITIES)
    return scores


def decode_frames_detailed(
    root_logits: np.ndarray,
    quality_logits: np.ndarray,
    bass_logits: np.ndarray,
    *,
    smooth_frames: int = 5,
    bass_threshold: float = 0.5,
    transpose: int = 0,
    hmm_penalty: float = 0.0,
    beat_sync: bool = False,
    beats: list[dict] | None = None,
    frame_seconds: float | None = None,
) -> list[dict]:
    """Decode frame-level logits ``(frames, C)`` into detailed per-frame chord dictionaries."""
    root_probs = _smooth_probs(_softmax(np.asarray(root_logits, dtype=np.float32)), smooth_frames)
    qual_probs = _smooth_probs(
        _softmax(np.asarray(quality_logits, dtype=np.float32)), smooth_frames
    )
    bass_probs = _smooth_probs(_softmax(np.asarray(bass_logits, dtype=np.float32)), smooth_frames)

    n_frames = len(root_probs)
    if n_frames == 0:
        return []

    use_sequence_decoder = hmm_penalty > 0.0 or (beat_sync and bool(beats))
    if not use_sequence_decoder:
        frames: list[dict] = []
        for i in range(n_frames):
            root_id = int(root_probs[i].argmax())

            # Basic mode: sum probabilities across major-family vs minor-family qualities.
            p_n = float(qual_probs[i, NO_CHORD])
            p_maj = float(qual_probs[i, _MAJOR_INDICES].sum())
            p_min = float(qual_probs[i, _MINOR_INDICES].sum())
            if root_id == NO_CHORD or p_n >= max(p_maj, p_min):
                basic = "N"
            else:
                basic = format_chord(
                    root_id,
                    _MIN_ID if p_min > p_maj else _MAJ_ID,
                    mode="basic",
                    semitones=transpose,
                )

            # Rich mode: full root + quality + confident slash bass.
            qual_id = int(qual_probs[i].argmax())
            if root_id == NO_CHORD or qual_id == NO_CHORD:
                rich = "N"
                root_name = quality_name = bass_name = None
                confidence = float(max(root_probs[i, NO_CHORD], qual_probs[i, NO_CHORD]))
            else:
                best_bass = 1 + int(bass_probs[i, 1:].argmax())
                bass_id = best_bass if bass_probs[i, best_bass] >= bass_threshold else root_id
                rich = format_chord(root_id, qual_id, bass_id, mode="rich", semitones=transpose)
                root_name = NOTES[(root_id - 1 + transpose) % 12]
                quality_name = QUALITIES[qual_id]
                bass_name = NOTES[(bass_id - 1 + transpose) % 12]
                confidence = float(0.5 * (root_probs[i, root_id] + qual_probs[i, qual_id]))

            frames.append(
                {
                    "basic": basic,
                    "rich": rich,
                    "root": root_name,
                    "quality": quality_name,
                    "bass": bass_name,
                    "confidence": confidence,
                }
            )
        return frames

    units = _build_decode_units(
        n_frames, beats=beats, frame_seconds=frame_seconds, beat_sync=beat_sync
    )
    n_units = len(units)
    u_root = np.empty((n_units, root_probs.shape[1]), dtype=np.float32)
    u_qual = np.empty((n_units, qual_probs.shape[1]), dtype=np.float32)
    u_bass = np.empty((n_units, bass_probs.shape[1]), dtype=np.float32)
    penalties = np.empty(n_units, dtype=np.float64)
    for idx, (start, end, is_beat) in enumerate(units):
        u_root[idx] = root_probs[start:end].mean(axis=0)
        u_qual[idx] = qual_probs[start:end].mean(axis=0)
        u_bass[idx] = bass_probs[start:end].mean(axis=0)
        # Allow chord changes more naturally at beat boundaries than mid-beat frames.
        penalties[idx] = (hmm_penalty * 0.5) if is_beat else hmm_penalty

    basic_path = viterbi_decode(_basic_log_probs(u_root, u_qual), step_penalties=penalties)
    rich_path = viterbi_decode(_joint_rich_log_probs(u_root, u_qual), step_penalties=penalties)

    frames = []
    for idx, (start, end, _is_beat) in enumerate(units):
        b_state = int(basic_path[idx])
        if b_state == 0:
            basic = "N"
        elif b_state <= _NUM_NON_N_ROOTS:
            basic = format_chord(b_state, _MAJ_ID, mode="basic", semitones=transpose)
        else:
            basic = format_chord(
                b_state - _NUM_NON_N_ROOTS, _MIN_ID, mode="basic", semitones=transpose
            )

        r_state = int(rich_path[idx])
        if r_state == 0:
            rich = "N"
            root_name = quality_name = bass_name = None
            confidence = float(max(u_root[idx, NO_CHORD], u_qual[idx, NO_CHORD]))
        else:
            zero_based = r_state - 1
            root_id = 1 + zero_based // _NUM_NON_N_QUALITIES
            qual_id = 1 + zero_based % _NUM_NON_N_QUALITIES
            best_bass = 1 + int(u_bass[idx, 1:].argmax())
            bass_id = best_bass if u_bass[idx, best_bass] >= bass_threshold else root_id
            rich = format_chord(root_id, qual_id, bass_id, mode="rich", semitones=transpose)
            root_name = NOTES[(root_id - 1 + transpose) % 12]
            quality_name = QUALITIES[qual_id]
            bass_name = NOTES[(bass_id - 1 + transpose) % 12]
            confidence = float(0.5 * (u_root[idx, root_id] + u_qual[idx, qual_id]))

        unit_detail = {
            "basic": basic,
            "rich": rich,
            "root": root_name,
            "quality": quality_name,
            "bass": bass_name,
            "confidence": confidence,
        }
        for _ in range(end - start):
            frames.append(dict(unit_detail))
    return frames


def decode_frames(
    root_logits: np.ndarray,
    quality_logits: np.ndarray,
    bass_logits: np.ndarray,
    *,
    smooth_frames: int = 5,
    bass_threshold: float = 0.5,
    transpose: int = 0,
    hmm_penalty: float = 0.0,
    beat_sync: bool = False,
    beats: list[dict] | None = None,
    frame_seconds: float | None = None,
) -> tuple[list[str], list[str]]:
    """Decode frame-level logits ``(frames, C)`` into aligned ``(basic, rich)`` chord lists."""
    detailed = decode_frames_detailed(
        root_logits,
        quality_logits,
        bass_logits,
        smooth_frames=smooth_frames,
        bass_threshold=bass_threshold,
        transpose=transpose,
        hmm_penalty=hmm_penalty,
        beat_sync=beat_sync,
        beats=beats,
        frame_seconds=frame_seconds,
    )
    return [f["basic"] for f in detailed], [f["rich"] for f in detailed]


def _coalesce(segments: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for seg in segments:
        if merged and merged[-1]["basic"] == seg["basic"] and merged[-1]["rich"] == seg["rich"]:
            prev = merged[-1]
            if "confidence" in prev and "confidence" in seg:
                prev_dur = max(1e-6, prev["end"] - prev["start"])
                seg_dur = max(1e-6, seg["end"] - seg["start"])
                prev["confidence"] = (
                    prev["confidence"] * prev_dur + seg["confidence"] * seg_dur
                ) / (prev_dur + seg_dur)
            prev["end"] = seg["end"]
        else:
            merged.append(dict(seg))
    return merged


def _bar_at_time(t: float, beats: list[dict]) -> int:
    if not beats:
        return 0
    bar = 0
    for beat in beats:
        if beat["time"] <= t + 0.05:
            bar = beat["bar"]
        else:
            break
    return bar


def merge_segments(
    basic_labels: list[str],
    rich_labels: list[str],
    frame_seconds: float,
    duration: float,
    *,
    min_duration: float = 0.35,
    frame_details: list[dict] | None = None,
    beats: list[dict] | None = None,
) -> list[dict]:
    """Group frame labels into gapless chord segments with optional structured metadata."""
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
            seg = {
                "start": start_s,
                "end": end_s,
                "basic": basic_labels[run_start],
                "rich": rich_labels[run_start],
            }
            if frame_details is not None:
                ref = frame_details[run_start]
                confs = [frame_details[k]["confidence"] for k in range(run_start, i)]
                seg.update(
                    {
                        "root": ref["root"],
                        "quality": ref["quality"],
                        "bass": ref["bass"],
                        "confidence": float(sum(confs) / len(confs)),
                    }
                )
            segments.append(seg)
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

    output = []
    for seg in segments:
        item = {
            "start": round(seg["start"], 3),
            "end": round(seg["end"], 3),
            "basic": seg["basic"],
            "rich": seg["rich"],
        }
        if "root" in seg:
            item["root"] = seg["root"]
            item["quality"] = seg["quality"]
            item["bass"] = seg["bass"]
            item["confidence"] = round(seg["confidence"], 3)
            item["bar"] = _bar_at_time(seg["start"], beats or [])
        output.append(item)
    return output


def extract_waveform(audio: np.ndarray, bins: int = 160) -> list[float]:
    """Return normalized peak amplitudes (0..1) for drawing a compact seekbar waveform."""
    samples = np.abs(np.asarray(audio, dtype=np.float32))
    if samples.size == 0 or bins <= 0:
        return []
    peak = float(samples.max())
    if peak < 1e-6:
        return [0.0] * min(bins, samples.size)
    chunks = np.array_split(samples, min(bins, samples.size))
    return [round(float(chunk.max()) / peak, 3) for chunk in chunks if chunk.size > 0]


def detect_beats(
    audio: np.ndarray, sample_rate: int, time_signature: int = 4
) -> tuple[float | None, list[dict]]:
    """Estimate BPM and beat/bar timestamps using librosa."""
    if audio.size < sample_rate or float(np.abs(audio).max()) < 1e-5:
        return None, []
    try:
        tempo, beat_times = librosa.beat.beat_track(y=audio, sr=sample_rate, units="time")
        bpm_val = float(np.asarray(tempo).reshape(-1)[0]) if np.size(tempo) else 0.0
        bpm = round(bpm_val, 1) if bpm_val > 0 else None
        beats = [
            {
                "time": round(float(t), 3),
                "bar": idx // time_signature + 1,
                "beat": idx % time_signature + 1,
            }
            for idx, t in enumerate(beat_times)
        ]
        return bpm, beats
    except Exception:
        return None, []


def estimate_tuning_cents(audio: np.ndarray, sample_rate: int) -> float:
    """Estimate pitch offset from A=440 Hz in cents."""
    if audio.size < sample_rate // 2 or float(np.abs(audio).max()) < 1e-5:
        return 0.0
    try:
        # librosa.estimate_tuning returns fractions of a bin (100 cents = 1 semitone).
        return round(float(librosa.estimate_tuning(y=audio, sr=sample_rate)) * 100.0, 1)
    except Exception:
        return 0.0


def estimate_key(chords: list[dict]) -> dict | None:
    """Estimate tonic and mode (major/minor) from duration-weighted chord histogram."""
    durations: dict[tuple[int, int], float] = defaultdict(float)
    total = 0.0
    for seg in chords:
        basic = seg.get("basic", "N")
        if basic == "N":
            continue
        dur = max(0.0, seg["end"] - seg["start"])
        if dur <= 0:
            continue
        if basic.endswith("m"):
            note, family = basic[:-1], 2
        else:
            note, family = basic, 1
        if note in _NOTE_TO_SEMITONE:
            durations[(_NOTE_TO_SEMITONE[note], family)] += dur
            total += dur
    if total <= 0:
        return None

    best_score = -1.0
    best_key = None
    for tonic in range(12):
        for mode, weights in (("major", _MAJOR_KEY_DIATONIC), ("minor", _MINOR_KEY_DIATONIC)):
            score = sum(
                dur * weights.get(((root - tonic) % 12, family), 0.0)
                for (root, family), dur in durations.items()
            )
            if score > best_score:
                best_score = score
                tonic_name = NOTES[tonic]
                best_key = {
                    "tonic": tonic_name,
                    "mode": mode,
                    "label": tonic_name if mode == "major" else f"{tonic_name}m",
                }
    return best_key


def _transpose_basic_symbol(symbol: str, semitones: int) -> str:
    if symbol == "N":
        return "N"
    is_minor = symbol.endswith("m")
    note = symbol[:-1] if is_minor else symbol
    if note not in _NOTE_TO_SEMITONE:
        return symbol
    shifted = NOTES[(_NOTE_TO_SEMITONE[note] + semitones) % 12]
    return f"{shifted}m" if is_minor else shifted


def suggest_capos(
    chords: list[dict], key_info: dict | None, max_capo: int = 7, top_k: int = 3
) -> list[dict]:
    """Suggest guitar-friendly capo frets ranked by open-chord coverage."""
    weighted = [
        (seg["basic"], max(0.0, seg["end"] - seg["start"]))
        for seg in chords
        if seg.get("basic", "N") != "N" and seg["end"] > seg["start"]
    ]
    total = sum(dur for _, dur in weighted)
    if total <= 0:
        return []

    key_label = key_info["label"] if key_info else "N"
    candidates = []
    for capo in range(max_capo + 1):
        open_dur = sum(
            dur
            for sym, dur in weighted
            if _transpose_basic_symbol(sym, -capo) in _OPEN_GUITAR_CHORDS
        )
        ratio = open_dur / total
        difficulty = "easy" if ratio >= 0.75 else ("medium" if ratio >= 0.45 else "hard")
        candidates.append(
            {
                "capo": capo,
                "play_key": _transpose_basic_symbol(key_label, -capo) if key_info else None,
                "open_chord_ratio": round(ratio, 3),
                "difficulty": difficulty,
            }
        )
    # Prefer higher open-chord ratio, breaking ties in favor of lower capo fret.
    candidates.sort(key=lambda item: (-item["open_chord_ratio"], item["capo"]))
    return candidates[:top_k]


def unique_chords_summary(chords: list[dict]) -> dict[str, list[str]]:
    """Return unique non-N Basic and Rich chords ordered by total duration."""
    basic_dur: dict[str, float] = defaultdict(float)
    rich_dur: dict[str, float] = defaultdict(float)
    for seg in chords:
        dur = max(0.0, seg["end"] - seg["start"])
        if seg.get("basic", "N") != "N":
            basic_dur[seg["basic"]] += dur
        if seg.get("rich", "N") != "N":
            rich_dur[seg["rich"]] += dur
    return {
        "basic": [k for k, _ in sorted(basic_dur.items(), key=lambda item: -item[1])],
        "rich": [k for k, _ in sorted(rich_dur.items(), key=lambda item: -item[1])],
    }


def segments_to_lab(chords: list[dict]) -> str:
    """Export chord segments into Harte ``.lab`` format suitable for retraining."""
    lines = []
    for seg in chords:
        start = float(seg["start"])
        end = float(seg["end"])
        root = seg.get("root")
        quality = seg.get("quality")
        bass = seg.get("bass")
        if not root or not quality or seg.get("basic") == "N":
            label = "N"
        else:
            label = f"{root}:{quality}"
            if bass and bass != root and root in _NOTE_TO_SEMITONE and bass in _NOTE_TO_SEMITONE:
                interval = (_NOTE_TO_SEMITONE[bass] - _NOTE_TO_SEMITONE[root]) % 12
                label = f"{label}/{_SEMITONE_TO_HARTE_DEGREE[interval]}"
        lines.append(f"{start:.3f} {end:.3f} {label}\n")
    return "".join(lines)


def _load_with_ffmpeg(
    path: Path,
    sample_rate: int,
    *,
    max_duration: float | None = None,
    timeout: float | None = 60.0,
) -> np.ndarray:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to extract audio from this file")
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-vn"]
    if max_duration is not None and max_duration > 0:
        cmd.extend(["-t", f"{max_duration + 1.0:.3f}"])
    cmd.extend(["-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "-"])
    try:
        result = subprocess.run(cmd, capture_output=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as error:
        raise ValueError("Audio decoding timed out") from error
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(f"ffmpeg could not decode {path.name}: {detail or 'unknown error'}")
    audio = np.frombuffer(result.stdout, dtype=np.float32).copy()
    if (
        max_duration is not None
        and max_duration > 0
        and audio.size > int(max_duration * sample_rate)
    ):
        raise ValueError(f"Audio exceeds the maximum duration of {int(max_duration)} seconds")
    return audio


def load_audio(
    path: str | Path,
    sample_rate: int = 22050,
    *,
    max_duration: float | None = None,
    timeout: float | None = 60.0,
) -> np.ndarray:
    """Load mono float32 audio from an audio file or MV video file."""
    path = Path(path)
    if path.suffix.lower() in VIDEO_SUFFIXES and shutil.which("ffmpeg"):
        return _load_with_ffmpeg(path, sample_rate, max_duration=max_duration, timeout=timeout)
    try:
        load_limit = (
            (max_duration + 1.0) if (max_duration is not None and max_duration > 0) else None
        )
        audio, _ = librosa.load(path, sr=sample_rate, mono=True, duration=load_limit)
        samples = np.asarray(audio, dtype=np.float32)
        if (
            max_duration is not None
            and max_duration > 0
            and samples.size > int(max_duration * sample_rate)
        ):
            raise ValueError(f"Audio exceeds the maximum duration of {int(max_duration)} seconds")
        return samples
    except ValueError:
        raise
    except Exception as error:
        if shutil.which("ffmpeg"):
            return _load_with_ffmpeg(path, sample_rate, max_duration=max_duration, timeout=timeout)
        if path.suffix.lower() in VIDEO_SUFFIXES:
            raise RuntimeError("ffmpeg is required to extract audio from video files") from error
        raise ValueError(f"Could not read audio from {path.name}: {error}") from error


class ChordPredictor:
    """Load ``model.onnx`` + ``config.json`` once and predict Chord AI-style analysis JSON."""

    def __init__(
        self,
        model_dir: str | Path,
        providers: list[str] | None = None,
        version: str | None = None,
    ):
        self.model_dir = Path(model_dir)
        config_path = self.model_dir / "config.json"
        model_path = self.model_dir / "model.onnx"
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        self.version = version or self.config.get("version") or self.model_dir.name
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
        harmonic_audio: np.ndarray | None = None,
        transpose: int = 0,
        smooth_frames: int = 5,
        min_duration: float = 0.35,
        bass_threshold: float = 0.5,
        hmm_penalty: float = 2.0,
        beat_sync: bool = True,
        include_beats: bool = True,
        waveform_bins: int = 160,
    ) -> dict:
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("Audio must be a non-empty 1D mono array")
        chord_samples = (
            np.asarray(harmonic_audio, dtype=np.float32)
            if harmonic_audio is not None
            else samples
        )
        if chord_samples.ndim != 1 or chord_samples.size == 0:
            raise ValueError("Harmonic audio must be a non-empty 1D mono array")
        duration = round(samples.size / self.sample_rate, 3)

        # Detect beats on the full mix (drums improve beat tracking), then decode chords.
        bpm, beats = detect_beats(samples, self.sample_rate) if include_beats else (None, [])
        tuning_cents = (
            estimate_tuning_cents(chord_samples, self.sample_rate) if include_beats else 0.0
        )

        root_logits, quality_logits, bass_logits = self.session.run(
            list(OUTPUT_NAMES), {"audio": chord_samples[None]}
        )
        frame_details = decode_frames_detailed(
            root_logits[0],
            quality_logits[0],
            bass_logits[0],
            smooth_frames=smooth_frames,
            bass_threshold=bass_threshold,
            transpose=transpose,
            hmm_penalty=hmm_penalty,
            beat_sync=beat_sync and include_beats,
            beats=beats,
            frame_seconds=self.frame_seconds,
        )
        chords = merge_segments(
            [f["basic"] for f in frame_details],
            [f["rich"] for f in frame_details],
            self.frame_seconds,
            duration,
            min_duration=min_duration,
            frame_details=frame_details,
            beats=beats,
        )
        music_segments = [seg for seg in chords if seg["basic"] != "N"]
        music_start = music_segments[0]["start"] if music_segments else None
        music_end = music_segments[-1]["end"] if music_segments else None
        key_info = estimate_key(chords)
        return {
            "schema_version": SCHEMA_VERSION,
            "engine": {"name": "ksae-tone", "version": self.version},
            "duration": duration,
            "audio": {
                "duration": duration,
                "music_start": music_start,
                "music_end": music_end,
                "bpm": bpm,
                "time_signature": 4,
                "key": key_info,
                "tuning_cents": tuning_cents,
                "separated": harmonic_audio is not None,
            },
            "capo_suggestions": suggest_capos(chords, key_info),
            "unique_chords": unique_chords_summary(chords),
            "beats": beats,
            "waveform": extract_waveform(samples, bins=waveform_bins),
            "chords": chords,
        }

    def predict_file(
        self,
        path: str | Path,
        *,
        max_duration: float | None = None,
        timeout: float | None = 60.0,
        separate: bool = False,
        **kwargs,
    ) -> dict:
        audio = load_audio(
            path, sample_rate=self.sample_rate, max_duration=max_duration, timeout=timeout
        )
        harmonic = None
        if separate:
            from .separate import separate_harmonic_audio

            harmonic = separate_harmonic_audio(audio, self.sample_rate)
        return self.predict_audio(audio, harmonic_audio=harmonic, **kwargs)
