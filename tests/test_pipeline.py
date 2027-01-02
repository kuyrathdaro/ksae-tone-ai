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
