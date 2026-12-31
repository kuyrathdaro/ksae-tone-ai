"""Export a checkpoint to ONNX."""

import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torch import nn

from .features import FeatureConfig, LogCQT
from .model import ChordNet


class AudioChordNet(nn.Module):
    """What the app runs: mono audio (batch, samples) to logits (batch, frames, classes)."""

    def __init__(self, features: LogCQT, network: ChordNet):
        super().__init__()
        self.features = features
        self.network = network

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.network(self.features(audio))


def load_model(checkpoint: str | Path) -> tuple[AudioChordNet, dict]:
    """Return the audio-to-logits model in eval mode, and the checkpoint contents."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    network = ChordNet(**saved["model"])
    network.load_state_dict(saved["state_dict"])
    return AudioChordNet(LogCQT(FeatureConfig(**saved["features"])), network).eval(), saved


def export_onnx(checkpoint: str | Path, out_dir: str | Path) -> Path:
    """Write model.onnx and config.json, then check ONNX Runtime agrees with PyTorch."""
    model, saved = load_model(checkpoint)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    torch.onnx.export(
        model,
        (torch.randn(2, 100_000),),
        path,
        input_names=["audio"],
        output_names=["logits"],
        dynamic_shapes={"audio": {0: torch.export.Dim("batch"), 1: torch.export.Dim("samples")}},
        dynamo=True,
        external_data=False,  # one self-contained file
    )
    config = {key: saved[key] for key in ("labels", "features", "model", "metrics")}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Shapes other than the traced one, to prove that batch and samples really are dynamic.
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    for shape in ((1, 1000), (3, 300_001)):
        audio = torch.randn(shape)
        with torch.no_grad():
            expected = model(audio).numpy()
        actual = session.run(["logits"], {"audio": audio.numpy()})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
    return path
