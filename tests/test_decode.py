import numpy as np

from ksae_tone.chords import BASSES, QUALITIES, ROOTS
from ksae_tone.decode import decode_frames, merge_segments


def _one_hot(index: int, size: int, high: float = 10.0) -> np.ndarray:
    vec = np.zeros(size, dtype=np.float32)
    vec[index] = high
    return vec


def test_basic_mode_merges_quality_family_probabilities():
    # Single frame with root C: P(min) = 0.40 is the highest single quality,
    # but P(maj) = 0.30 + P(maj7) = 0.30 gives 0.60 total major probability.
    root_logits = _one_hot(ROOTS.index("C"), len(ROOTS))[None]
    probs = np.full(len(QUALITIES), 1e-6, dtype=np.float32)
    probs[QUALITIES.index("min")] = 0.40
    probs[QUALITIES.index("maj")] = 0.30
    probs[QUALITIES.index("maj7")] = 0.30
    qual_logits = np.log(probs)[None]
    bass_logits = _one_hot(BASSES.index("C"), len(BASSES))[None]

    basic, rich = decode_frames(root_logits, qual_logits, bass_logits, smooth_frames=1)
    assert basic == ["C"]
    assert rich == ["Cm"]


def test_rich_mode_respects_bass_threshold_and_transpose():
    root_logits = _one_hot(ROOTS.index("G"), len(ROOTS))[None]
    qual_logits = _one_hot(QUALITIES.index("maj"), len(QUALITIES))[None]
    # Strong B bass -> G/B (and transposed +2 -> A/C#).
    strong_bass = _one_hot(BASSES.index("B"), len(BASSES))[None]
    basic, rich = decode_frames(
        root_logits, qual_logits, strong_bass, smooth_frames=1, bass_threshold=0.5, transpose=2
    )
    assert basic == ["A"]
    assert rich == ["A/C#"]

    # Weak/uncertain bass below threshold -> drops slash note.
    weak_bass = np.zeros((1, len(BASSES)), dtype=np.float32)
    weak_bass[0, BASSES.index("B")] = 0.2
    basic, rich = decode_frames(
        root_logits, qual_logits, weak_bass, smooth_frames=1, bass_threshold=0.5
    )
    assert basic == ["G"]
    assert rich == ["G"]


def test_smoothing_removes_single_frame_glitch():
    c_root = _one_hot(ROOTS.index("C"), len(ROOTS))
    g_root = _one_hot(ROOTS.index("G"), len(ROOTS))
    maj_q = _one_hot(QUALITIES.index("maj"), len(QUALITIES))
    c_bass = _one_hot(BASSES.index("C"), len(BASSES))

    roots = np.stack([c_root, c_root, g_root, c_root, c_root])
    quals = np.stack([maj_q] * 5)
    basses = np.stack([c_bass] * 5)

    basic, rich = decode_frames(roots, quals, basses, smooth_frames=5)
    assert basic == ["C"] * 5
    assert rich == ["C"] * 5


def test_merge_segments_absorbs_short_glitches_and_covers_full_duration():
    basic = ["C"] * 10 + ["G"] * 2 + ["Am"] * 10
    rich = ["C"] * 10 + ["G/B"] * 2 + ["Am7"] * 10
    segments = merge_segments(basic, rich, frame_seconds=0.1, duration=2.2, min_duration=0.35)
    assert len(segments) == 2
    assert segments[0]["start"] == 0.0
    assert segments[-1]["end"] == 2.2
    assert segments[0]["end"] == segments[1]["start"]
    assert (segments[0]["basic"], segments[0]["rich"]) == ("C", "C")
    assert (segments[1]["basic"], segments[1]["rich"]) == ("Am", "Am7")
