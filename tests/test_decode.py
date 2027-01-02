import numpy as np

from ksae_tone.chords import BASSES, QUALITIES, ROOTS, format_chord, parse_chord
from ksae_tone.decode import (
    decode_frames,
    estimate_key,
    extract_waveform,
    merge_segments,
    segments_to_lab,
    suggest_capos,
    unique_chords_summary,
)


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


def test_key_capo_unique_waveform_and_lab_export():
    def seg(start, end, basic, rich, root, quality, bass):
        return {
            "start": start, "end": end, "basic": basic, "rich": rich,
            "root": root, "quality": quality, "bass": bass,
        }

    chords = [
        seg(0.0, 2.0, "N", "N", None, None, None),
        seg(2.0, 6.0, "C#", "C#", "C#", "maj", "C#"),
        seg(6.0, 10.0, "G#", "G#/C", "G#", "maj", "C"),
        seg(10.0, 14.0, "A#m", "A#m7", "A#", "min7", "A#"),
        seg(14.0, 18.0, "F#", "F#maj7", "F#", "maj7", "F#"),
    ]
    key = estimate_key(chords)
    assert key == {"tonic": "C#", "mode": "major", "label": "C#"}

    capos = suggest_capos(chords, key)
    # Capo 6 -> G-D-Em-C (100% open chords); Capo 1 -> C-G-Am-F (75% open).
    assert capos[0]["capo"] == 6
    assert capos[0]["play_key"] == "G"
    assert capos[0]["open_chord_ratio"] == 1.0
    assert any(c["capo"] == 1 and c["play_key"] == "C" for c in capos)

    uniques = unique_chords_summary(chords)
    assert set(uniques["basic"]) == {"C#", "G#", "A#m", "F#"}
    assert "G#/C" in uniques["rich"]

    wf = extract_waveform(np.linspace(-1, 1, 1000, dtype=np.float32), bins=20)
    assert len(wf) == 20 and max(wf) == 1.0

    lab = segments_to_lab(chords)
    lines = [line.split() for line in lab.strip().splitlines()]
    assert lines[0][2] == "N"
    assert format_chord(*parse_chord(lines[2][2]), mode="rich") == "G#/C"
    assert format_chord(*parse_chord(lines[3][2]), mode="rich") == "A#m7"


def test_viterbi_hmm_eliminates_flicker_while_preserving_real_changes():
    # 10 frames of C:maj with a 1-frame noisy G:7 glitch in the middle, then 10 frames of A:min7.
    c_r = _one_hot(ROOTS.index("C"), len(ROOTS), high=4.0)
    g_r = _one_hot(ROOTS.index("G"), len(ROOTS), high=2.5)
    a_r = _one_hot(ROOTS.index("A"), len(ROOTS), high=4.0)

    maj_q = _one_hot(QUALITIES.index("maj"), len(QUALITIES), high=4.0)
    dom_q = _one_hot(QUALITIES.index("7"), len(QUALITIES), high=2.5)
    min7_q = _one_hot(QUALITIES.index("min7"), len(QUALITIES), high=4.0)

    c_b = _one_hot(BASSES.index("C"), len(BASSES), high=4.0)
    a_b = _one_hot(BASSES.index("A"), len(BASSES), high=4.0)

    roots = np.stack([c_r] * 4 + [g_r] + [c_r] * 5 + [a_r] * 10)
    quals = np.stack([maj_q] * 4 + [dom_q] + [maj_q] * 5 + [min7_q] * 10)
    basses = np.stack([c_b] * 10 + [a_b] * 10)

    # Without smoothing or HMM, the single noisy frame leaks through.
    raw_basic, raw_rich = decode_frames(roots, quals, basses, smooth_frames=1, hmm_penalty=0.0)
    assert raw_basic[4] == "G"
    assert raw_rich[4] == "G7/C"

    # With HMM stability enabled (still smooth_frames=1), glitch disappears & real C -> Am7 stays.
    hmm_basic, hmm_rich = decode_frames(roots, quals, basses, smooth_frames=1, hmm_penalty=3.0)
    assert hmm_basic == ["C"] * 10 + ["Am"] * 10
    assert hmm_rich == ["C"] * 10 + ["Am7"] * 10


def test_beat_sync_snaps_boundaries_and_preserves_long_mv_intro():
    # 50 frames at 0.1s/frame (5.0s total):
    # - 0.0..3.0s (frames 0..29): 3.0s MV talking intro (> 2s, stays frame-level!).
    #   Frames 0..24 are N, frames 25..29 start C early before first beat at 3.0s.
    # - Beat 1: 3.0..4.0s (frames 30..39): 8 frames C + 2 glitch frames G -> pooled to C.
    # - Beat 2: 4.0..5.0s (frames 40..49): 10 frames G -> pooled to G.
    n_r = _one_hot(ROOTS.index("N"), len(ROOTS), high=5.0)
    c_r = _one_hot(ROOTS.index("C"), len(ROOTS), high=5.0)
    g_r = _one_hot(ROOTS.index("G"), len(ROOTS), high=5.0)

    n_q = _one_hot(QUALITIES.index("N"), len(QUALITIES), high=5.0)
    maj_q = _one_hot(QUALITIES.index("maj"), len(QUALITIES), high=5.0)

    n_b = _one_hot(BASSES.index("N"), len(BASSES), high=5.0)
    c_b = _one_hot(BASSES.index("C"), len(BASSES), high=5.0)
    g_b = _one_hot(BASSES.index("G"), len(BASSES), high=5.0)

    roots = np.stack([n_r] * 25 + [c_r] * 5 + [c_r] * 8 + [g_r] * 2 + [g_r] * 10)
    quals = np.stack([n_q] * 25 + [maj_q] * 25)
    basses = np.stack([n_b] * 25 + [c_b] * 13 + [g_b] * 12)
    beats = [
        {"time": 3.0, "bar": 1, "beat": 1},
        {"time": 4.0, "bar": 1, "beat": 2},
        {"time": 5.0, "bar": 1, "beat": 3},
    ]

    basic, rich = decode_frames(
        roots,
        quals,
        basses,
        smooth_frames=1,
        hmm_penalty=1.0,
        beat_sync=True,
        beats=beats,
        frame_seconds=0.1,
    )
    # Long MV intro preserves exact N -> C onset at frame 25.
    assert basic[:25] == ["N"] * 25
    assert basic[25:30] == ["C"] * 5
    # Beat 1 (frames 30..39) is unified as C (late 2-frame G bleed snapped to Beat 2).
    assert basic[30:40] == ["C"] * 10
    assert basic[40:50] == ["G"] * 10
    assert rich[30:40] == ["C"] * 10
    assert rich[40:50] == ["G"] * 10
