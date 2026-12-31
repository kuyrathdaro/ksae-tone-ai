"""Audio to log-CQT features.

The ONNX model takes these features, not raw audio, so anything that runs the model
must reproduce ``extract`` exactly. The settings ship in the model's config.json.
"""

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    sample_rate: int = 22050
    hop_length: int = 2048
    fmin_hz: float = 32.70319566257483  # C1
    n_bins: int = 168  # 7 octaves
    bins_per_octave: int = 24
    log_scale: float = 100.0

    @property
    def frame_seconds(self) -> float:
        return self.hop_length / self.sample_rate


def extract(audio: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Return float32 features of shape (frames, n_bins) for mono audio."""
    peak = np.abs(audio).max(initial=0.0)
    if peak > 0:
        audio = audio / peak
    cqt = librosa.cqt(
        audio,
        sr=config.sample_rate,
        hop_length=config.hop_length,
        fmin=config.fmin_hz,
        n_bins=config.n_bins,
        bins_per_octave=config.bins_per_octave,
    )
    return np.log1p(config.log_scale * np.abs(cqt)).T.astype(np.float32)


def extract_file(path: str | Path, config: FeatureConfig) -> np.ndarray:
    audio, _ = librosa.load(path, sr=config.sample_rate, mono=True)
    return extract(audio, config)
