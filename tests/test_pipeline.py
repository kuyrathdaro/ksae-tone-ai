"""Prepare, train, export and predict on synthetic basic & rich chords."""

import json

import numpy as np
import onnxruntime
import pytest
import soundfile
import torch

from ksae_tone.chords import IGNORE, format_chord, parse_chord
from ksae_tone.data import frame_labels, pitch_shift, prepare
from ksae_tone.decode import ChordPredictor
from ksae_tone.export import OUTPUT_NAMES, export_onnx, load_model
from ksae_tone.features import FeatureConfig, extract
from ksae_tone.train import train

CONFIG = FeatureConfig()
# Semitones relative to C4 (negative = bass octave below C4 so slash chords have distinct bass).
CHORDS = {
    "C": (-12, 0, 4, 7),
    "G/3": (-13, 7, 11, 14),      # G/B (B2 in bass)
    "A:min7": (-3, 9, 12, 16, 19),
    "F:maj7": (-7, 5, 9, 12, 16),
}


def synth(name: str, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * CONFIG.sample_rate)) / CONFIG.sample_rate
    notes = CHORDS[name]
    return sum(np.sin(2 * np.pi * 261.6256 * 2 ** (n / 12) * t) for n in notes) / len(notes)


def test_frame_labels_leave_gaps_ignored():
    c = parse_chord("C")
    am7 = parse_chord("A:min7")
    expected = [list(c), [IGNORE, IGNORE, IGNORE], list(am7), [IGNORE, IGNORE, IGNORE]]
    assert frame_labels([(0, 1, c), (2, 3, am7)], 4, 1.0).tolist() == expected


@pytest.mark.parametrize("semitones", [-5, 0, 2])
def test_pitch_shift_matches_transposed_audio(semitones):
    t = np.arange(CONFIG.sample_rate * 2) / CONFIG.sample_rate
    a4, shifted = (np.sin(2 * np.pi * 440 * 2 ** (n / 12) * t) for n in (0, semitones))
    features, labels = pitch_shift(
        extract(a4, CONFIG),
        np.array([parse_chord("A:min7/b3")]),  # Am7/C
        semitones,
        CONFIG.bins_per_octave,
    )
    expected = extract(shifted, CONFIG)
    assert features.sum(0).argmax() == expected.sum(0).argmax()
    assert format_chord(*labels[0], mode="rich") == {
        -5: "Em7/G",
        0: "Am7/C",
        2: "Bm7/D",
    }[semitones]


def test_prepare_train_export_and_predict(tmp_path):
    rng = np.random.default_rng(0)
    (tmp_path / "audio/album").mkdir(parents=True)
    (tmp_path / "labels/album").mkdir(parents=True)
    for song in range(6):
        order = rng.permutation(list(CHORDS))
        # A dot in the name must survive pairing and the .npz path.
        soundfile.write(
            tmp_path / f"audio/album/{song}. song.wav",
            np.concatenate([synth(name, 4) for name in order]),
            CONFIG.sample_rate,
        )
        (tmp_path / f"labels/album/{song}. song.lab").write_text(
            "".join(f"{i * 4} {i * 4 + 4} {name}\n" for i, name in enumerate(order))
        )

    manifest = prepare(tmp_path / "audio", tmp_path / "labels", tmp_path / "features")
    assert len(manifest["train"]) == 5 and len(manifest["val"]) == 1

    checkpoint = train(
        tmp_path / "features", tmp_path / "run", epochs=20, batch_size=8, window=64, workers=0,
        device="cpu",
    )
    model_path = export_onnx(checkpoint, tmp_path / "model")
    config = json.loads((tmp_path / "model/config.json").read_text())
    assert config["metrics"]["val_basic_accuracy"] > 0.8
    assert config["metrics"]["val_rich_accuracy"] > 0.8
    assert not list((tmp_path / "model").glob("*.data"))

    # End-to-end prediction through ChordPredictor (both Basic and Rich modes).
    clip = np.concatenate([synth("A:min7", 4), synth("G/3", 4)]).astype(np.float32)
    predictor = ChordPredictor(tmp_path / "model")
    result = predictor.predict_audio(clip)
    assert result["duration"] == pytest.approx(8.0, abs=0.01)
    assert any(seg["basic"] == "Am" and seg["rich"] == "Am7" for seg in result["chords"])
    assert any(seg["basic"] == "G" and seg["rich"] == "G/B" for seg in result["chords"])

    # ONNX outputs must match PyTorch both end-to-end and via training features.
    session = onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    onnx_out = session.run(list(OUTPUT_NAMES), {"audio": clip[None]})
    torch_model, _ = load_model(checkpoint)
    with torch.no_grad():
        end_to_end = [t.numpy() for t in torch_model(torch.from_numpy(clip[None]))]
        via_features = [
            t.numpy() for t in torch_model.network(torch.from_numpy(extract(clip, CONFIG)[None]))
        ]
    for got, want_e2e, want_feat in zip(onnx_out, end_to_end, via_features, strict=True):
        np.testing.assert_allclose(got, want_e2e, atol=1e-3, rtol=1e-3)
        np.testing.assert_allclose(got, want_feat, atol=1e-3, rtol=1e-3)

    # Fine-tuning from an existing checkpoint should run cleanly and produce a new checkpoint.
    finetuned = train(
        tmp_path / "features",
        tmp_path / "finetuned",
        epochs=2,
        batch_size=8,
        window=64,
        workers=0,
        device="cpu",
        from_checkpoint=checkpoint,
    )
    assert finetuned.is_file()


def test_grouped_split_prevents_guitarset_progression_leakage():
    from ksae_tone.data import song_group, split_songs

    songs = [
        "guitarset/00_BN1-129-Eb_comp_mic",
        "guitarset/01_BN1-129-Eb_comp_mic",
        "guitarset/02_BN1-129-Eb_comp_mic",
        "guitarset/00_Funk1-97-C_comp_mic",
        "guitarset/01_Funk1-97-C_comp_mic",
        "guitarset/00_Rock1-130-A_comp_mic",
        "guitarset/01_Rock1-130-A_comp_mic",
    ]
    train_s, val_s = split_songs(songs, val_fraction=0.34, seed=0, group_by="auto")
    train_groups = {song_group(s, "auto") for s in train_s}
    val_groups = {song_group(s, "auto") for s in val_s}
    assert train_groups.isdisjoint(val_groups)
    assert len(train_s) > 0 and len(val_s) > 0


def test_prepare_many_with_vocals_non_music_and_tuning_jitter(tmp_path):
    from ksae_tone.chords import NO_CHORD
    from ksae_tone.data import prepare_many, tuning_jitter

    for ds in ("aam", "guitarset"):
        (tmp_path / f"{ds}/audio").mkdir(parents=True)
        (tmp_path / f"{ds}/labels").mkdir(parents=True)
        for i in range(2):
            name = f"0{i}_BN{i + 1}-120-C_comp_mic" if ds == "guitarset" else f"000{i + 1}_mix"
            soundfile.write(tmp_path / f"{ds}/audio/{name}.wav", synth("C", 2), CONFIG.sample_rate)
            (tmp_path / f"{ds}/labels/{name}.lab").write_text("0.0 2.0 C:maj\n")

    # Non-music speech/noise clips -> labeled all N.
    (tmp_path / "non_music").mkdir()
    rng = np.random.default_rng(1)
    for i in range(2):
        noise = (rng.normal(0, 0.05, CONFIG.sample_rate * 2)).astype(np.float32)
        soundfile.write(tmp_path / f"non_music/talk_{i}.wav", noise, CONFIG.sample_rate)

    # Open vocal clip -> mixed strictly onto training songs (never val).
    (tmp_path / "vocals").mkdir()
    t = np.arange(CONFIG.sample_rate * 2) / CONFIG.sample_rate
    vocal = (0.3 * np.sin(2 * np.pi * 523.25 * t)).astype(np.float32)
    soundfile.write(tmp_path / "vocals/singer.wav", vocal, CONFIG.sample_rate)

    manifest = prepare_many(
        [
            ("aam", tmp_path / "aam/audio", tmp_path / "aam/labels"),
            ("guitarset", tmp_path / "guitarset/audio", tmp_path / "guitarset/labels"),
        ],
        tmp_path / "features",
        val_fraction=0.25,
        non_music_dir=tmp_path / "non_music",
        vocals_dir=tmp_path / "vocals",
        vocal_copies=1,
    )
    assert manifest["sources"] == {"aam": 2, "guitarset": 2, "non_music": 2}
    assert any(s.endswith("__vocal1") for s in manifest["train"])
    assert not any(s.endswith("__vocal1") for s in manifest["val"])

    # Non-music .npz must have all NO_CHORD (0, 0, 0) labels.
    nm_item = next(s for s in manifest["train"] + manifest["val"] if s.startswith("non_music/"))
    with np.load(tmp_path / "features" / f"{nm_item}.npz") as data:
        assert (data["labels"] == NO_CHORD).all()

    # Tuning jitter shifts spectral peak smoothly without changing shape.
    feats = extract(synth("C", 2), CONFIG)
    jittered = tuning_jitter(feats, 0.5)
    assert jittered.shape == feats.shape
    assert not np.allclose(jittered, feats)
