"""Prepare, train and export on synthetic chords."""

import json

import numpy as np
import onnxruntime
import pytest
import soundfile
import torch

from pleng_chords.chords import IGNORE, LABELS
from pleng_chords.data import frame_labels, pitch_shift, prepare
from pleng_chords.export import export_onnx, load_model
from pleng_chords.features import FeatureConfig, extract
from pleng_chords.train import train

CONFIG = FeatureConfig()
CHORDS = {"C": (0, 4, 7), "A:min": (9, 12, 16), "F": (5, 9, 12), "G": (7, 11, 14)}


def synth(name: str, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * CONFIG.sample_rate)) / CONFIG.sample_rate
    return sum(np.sin(2 * np.pi * 261.6256 * 2 ** (n / 12) * t) for n in CHORDS[name]) / 3


def test_frame_labels_leave_gaps_ignored():
    assert frame_labels([(0, 1, 1), (2, 3, 5)], 4, 1.0).tolist() == [1, IGNORE, 5, IGNORE]


@pytest.mark.parametrize("semitones", [-5, 0, 2])
def test_pitch_shift_matches_transposed_audio(semitones):
    t = np.arange(CONFIG.sample_rate * 2) / CONFIG.sample_rate
    a4, shifted = (np.sin(2 * np.pi * 440 * 2 ** (n / 12) * t) for n in (0, semitones))
    features, labels = pitch_shift(
        extract(a4, CONFIG), np.array([LABELS.index("A")]), semitones, CONFIG.bins_per_octave
    )
    expected = extract(shifted, CONFIG)
    assert features.sum(0).argmax() == expected.sum(0).argmax()
    assert LABELS[labels[0]] == {-5: "E", 0: "A", 2: "B"}[semitones]


def test_prepare_train_export(tmp_path):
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
        tmp_path / "features", tmp_path / "run", epochs=15, batch_size=8, window=64, workers=0,
        device="cpu",
    )
    model = export_onnx(checkpoint, tmp_path / "model")
    config = json.loads((tmp_path / "model/config.json").read_text())
    assert config["metrics"]["val_frame_accuracy"] > 0.8  # chance is 0.25
    assert not list((tmp_path / "model").glob("*.data"))

    # What the app does: raw audio in, labels out.
    clip = np.concatenate([synth("A:min", 4), synth("F", 4)]).astype(np.float32)
    logits = onnxruntime.InferenceSession(model).run(None, {"audio": clip[None]})[0]
    names = [config["labels"][i] for i in logits[0].argmax(-1)]
    assert max(set(names[:43]), key=names[:43].count) == "Am"
    assert max(set(names[43:]), key=names[43:].count) == "F"

    # The same clip through PyTorch, both end to end and via the features used in training.
    torch_model, _ = load_model(checkpoint)
    with torch.no_grad():
        end_to_end = torch_model(torch.from_numpy(clip[None])).numpy()
        via_features = torch_model.network(torch.from_numpy(extract(clip, CONFIG)[None])).numpy()
    np.testing.assert_allclose(logits, end_to_end, atol=1e-3, rtol=1e-3)
    np.testing.assert_allclose(logits, via_features, atol=1e-3, rtol=1e-3)
