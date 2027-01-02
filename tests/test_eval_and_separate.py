"""Tests for ksae-tone eval benchmark scoring and optional Demucs harmonic stem separation."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import soundfile
import torch

from ksae_tone import separate
from ksae_tone.chords import BASSES, QUALITIES, ROOTS, parse_chord
from ksae_tone.cli import main as cli_main
from ksae_tone.evaluate import evaluate_directory, evaluate_segments
from ksae_tone.export import export_onnx
from ksae_tone.features import FeatureConfig
from ksae_tone.model import ChordNet


def _export_biased_model(tmp_path, root="G", quality="maj", bass="B"):
    config = FeatureConfig()
    model = ChordNet(config.n_bins, channels=8, hidden=16, dropout=0.0)
    with torch.no_grad():
        for head in (model.root_head, model.quality_head, model.bass_head):
            head.weight.zero_()
            head.bias.zero_()
        model.root_head.bias[ROOTS.index(root)] = 5.0
        model.quality_head.bias[QUALITIES.index(quality)] = 5.0
        model.bass_head.bias[BASSES.index(bass)] = 5.0
    ckpt = tmp_path / "best.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model": model.config,
            "features": asdict(config),
            "vocab": {
                "roots": list(ROOTS),
                "qualities": list(QUALITIES),
                "basses": list(BASSES),
            },
            "metrics": {"val_frame_accuracy": 1.0, "epoch": 1},
        },
        ckpt,
    )
    out = tmp_path / "v0.1.0"
    export_onnx(ckpt, out)
    return out


def test_evaluate_segments_computes_basic_rich_root_bass_and_n_accuracy():
    ref = [
        (0.0, 1.0, parse_chord("N")),
        (1.0, 2.0, parse_chord("G:maj/3")),  # G/B
        (2.0, 3.0, parse_chord("A:min7")),  # Am7 (basic: Am)
    ]
    pred = [
        {
            "start": 0.0, "end": 1.0, "basic": "N", "rich": "N",
            "root": None, "quality": None, "bass": None,
        },
        {
            "start": 1.0, "end": 2.0, "basic": "G", "rich": "G/B",
            "root": "G", "quality": "maj", "bass": "B",
        },
        # Predicted Am triad instead of Am7 -> basic & root & bass match, rich differs.
        {
            "start": 2.0, "end": 3.0, "basic": "Am", "rich": "Am",
            "root": "A", "quality": "min", "bass": "A",
        },
    ]
    metrics = evaluate_segments(pred, ref, duration=3.0, step_seconds=0.1)
    assert metrics["evaluated_seconds"] == pytest.approx(3.0)
    assert metrics["root_accuracy"] == 1.0
    assert metrics["basic_accuracy"] == 1.0
    assert metrics["bass_accuracy"] == 1.0
    assert metrics["n_accuracy"] == 1.0
    assert metrics["rich_accuracy"] == pytest.approx(2 / 3, abs=0.01)


def test_evaluate_directory_and_cli_eval_json(tmp_path, capsys):
    model_dir = _export_biased_model(tmp_path, root="G", quality="maj", bass="B")
    audio_dir = tmp_path / "audio"
    labels_dir = tmp_path / "labels"
    audio_dir.mkdir()
    labels_dir.mkdir()

    sr = 22050
    t = np.arange(int(1.2 * sr)) / sr
    wav = (0.4 * np.sin(2 * np.pi * 392 * t)).astype(np.float32)
    soundfile.write(audio_dir / "khmer_song.wav", wav, sr)
    (labels_dir / "khmer_song.lab").write_text("0.0 0.6 G:maj/3\n0.6 1.2 G:maj\n", encoding="utf-8")

    report = evaluate_directory(audio_dir, labels_dir, model_dir)
    assert report["overall"]["songs"] == 1
    assert report["overall"]["basic_accuracy"] == 1.0
    assert report["overall"]["root_accuracy"] == 1.0
    assert report["overall"]["rich_accuracy"] == pytest.approx(0.5, abs=0.05)

    capsys.readouterr()
    cli_main(["eval", str(audio_dir), str(labels_dir), str(model_dir), "--json"])
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["overall"]["songs"] == 1
    assert parsed["settings"]["beat_sync"] is True
    assert parsed["settings"]["hmm_penalty"] == 2.0


def test_separate_harmonic_combines_bass_and_other_and_validates(tmp_path, monkeypatch):
    sr = 22050
    n = sr
    t = np.arange(n) / sr
    mix = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    # Reject unknown Demucs model names cleanly.
    with pytest.raises(ValueError, match="Unsupported Demucs model"):
        separate._run_demucs(tmp_path / "a.wav", tmp_path / "out", model="bad;rm", timeout=5.0)

    # Missing Demucs raises clear RuntimeError.
    monkeypatch.setattr(separate, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="demucs"):
        separate.separate_harmonic_audio(mix, sr)

    # Mocked Demucs writes bass + other stems -> summed cleanly into harmonic output.
    def fake_run_demucs(input_wav, out_dir, model, timeout):
        stem_dir = out_dir / model / input_wav.stem
        stem_dir.mkdir(parents=True, exist_ok=True)
        soundfile.write(stem_dir / "bass.wav", np.full(n, 0.25, dtype=np.float32), sr)
        soundfile.write(stem_dir / "other.wav", np.full(n, 0.25, dtype=np.float32), sr)
        return stem_dir

    monkeypatch.setattr(separate, "is_available", lambda: True)
    monkeypatch.setattr(separate, "_run_demucs", fake_run_demucs)
    harmonic = separate.separate_harmonic_audio(mix, sr)
    assert harmonic.shape == mix.shape
    assert np.allclose(harmonic, 0.5, atol=1e-2)
