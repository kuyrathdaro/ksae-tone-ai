"""Export a checkpoint to ONNX."""

import json
from pathlib import Path

import numpy as np
import onnxruntime
import torch

from .model import ChordNet


def export_onnx(checkpoint: str | Path, out_dir: str | Path) -> Path:
    """Write model.onnx and config.json, then check ONNX Runtime agrees with PyTorch."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = ChordNet(**saved["model"])
    model.load_state_dict(saved["state_dict"])
    model.eval()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    n_bins = saved["model"]["n_bins"]
    torch.onnx.export(
        model,
        (torch.randn(2, 64, n_bins),),
        path,
        input_names=["features"],
        output_names=["logits"],
        dynamic_shapes={"features": {0: torch.export.Dim("batch"), 1: torch.export.Dim("frames")}},
        dynamo=True,
        external_data=False,  # one self-contained file
    )
    config = {key: saved[key] for key in ("labels", "features", "model", "metrics")}
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # Shapes other than the traced one, to prove that batch and frames really are dynamic.
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    for shape in ((1, 1, n_bins), (3, 401, n_bins)):
        features = torch.randn(shape)
        with torch.no_grad():
            expected = model(features).numpy()
        actual = session.run(["logits"], {"features": features.numpy()})[0]
        np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-3)
    return path
