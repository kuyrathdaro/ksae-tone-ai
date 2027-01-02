"""Tests for the FastAPI chord-analysis backend."""

import io
from dataclasses import asdict

import numpy as np
import pytest
import soundfile
import torch
from fastapi.testclient import TestClient

from api.app import create_app
from ksae_tone.chords import BASSES, QUALITIES, ROOTS
from ksae_tone.export import export_onnx
from ksae_tone.features import FeatureConfig
from ksae_tone.model import ChordNet


@pytest.fixture(scope="module")
def exported_model_dir(tmp_path_factory):
    """Export an untrained tiny ChordNet quickly so API tests run in a couple of seconds."""
    root = tmp_path_factory.mktemp("api_model")
    config = FeatureConfig()
    model = ChordNet(config.n_bins, channels=8, hidden=16, dropout=0.0)
    # Bias heads deterministically so output is always G/B (basic: G, rich: G/B).
    with torch.no_grad():
        for head in (model.root_head, model.quality_head, model.bass_head):
            head.weight.zero_()
            head.bias.zero_()
        model.root_head.bias[ROOTS.index("G")] = 5.0
        model.quality_head.bias[QUALITIES.index("maj")] = 5.0
        model.bass_head.bias[BASSES.index("B")] = 5.0
    checkpoint = root / "best.pt"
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
        checkpoint,
    )
    out_dir = root / "exported"
    export_onnx(checkpoint, out_dir)
    return out_dir


def _wav_bytes(seconds: float = 1.5, sample_rate: int = 22050) -> bytes:
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    buf = io.BytesIO()
    soundfile.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


def test_api_without_model_returns_503():
    with TestClient(create_app(model_dir=None)) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "model_loaded": False,
            "model_dir": None,
        }
        assert client.get("/config").status_code == 503
        res = client.post("/analyze", files={"file": ("song.wav", _wav_bytes(), "audio/wav")})
        assert res.status_code == 503


def test_api_analyze_returns_basic_rich_and_transpose(exported_model_dir):
    with TestClient(create_app(model_dir=exported_model_dir, max_upload_mb=1)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True

        cfg = client.get("/config")
        assert cfg.status_code == 200
        assert cfg.json()["vocab"]["roots"] == list(ROOTS)

        res = client.post("/analyze", files={"file": ("song.wav", _wav_bytes(), "audio/wav")})
        assert res.status_code == 200
        body = res.json()
        assert body["duration"] == pytest.approx(1.5, abs=0.01)
        assert body["chords"] == [{"start": 0.0, "end": 1.5, "basic": "G", "rich": "G/B"}]

        # Transpose / Capo shifts both basic and rich slash chords.
        shifted = client.post(
            "/analyze?transpose=-2",
            files={"file": ("song.wav", _wav_bytes(), "audio/wav")},
        )
        assert shifted.status_code == 200
        assert shifted.json()["chords"] == [
            {"start": 0.0, "end": 1.5, "basic": "F", "rich": "F/A"}
        ]


def test_api_rejects_empty_and_oversized_uploads(exported_model_dir):
    with TestClient(create_app(model_dir=exported_model_dir, max_upload_mb=1)) as client:
        empty = client.post("/analyze", files={"file": ("empty.wav", b"", "audio/wav")})
        assert empty.status_code == 400

        too_big = client.post(
            "/analyze", files={"file": ("huge.wav", b"0" * (1024 * 1024 + 1), "audio/wav")}
        )
        assert too_big.status_code == 413
