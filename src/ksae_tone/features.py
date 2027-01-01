"""Audio to log-CQT features, in PyTorch.

``LogCQT`` prepares the training data and is also built into the exported ONNX model, so
training and the app always compute the same features. It uses only convolutions and basic
arithmetic, which every ONNX runtime supports.
"""

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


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


class LogCQT(nn.Module):
    """Constant-Q transform by repeated halving of the sample rate.

    One bank of short filters covers the top octave. Halving the sample rate makes the same
    bank cover the octave below, so even the lowest notes need no long filters.

    Input: (batch, samples). Output: (batch, (samples - 1) // hop_length + 1, n_bins), where
    frame i is centred on sample i * hop_length.
    """

    def __init__(self, config: FeatureConfig):
        super().__init__()
        self.octaves, remainder = divmod(config.n_bins, config.bins_per_octave)
        if remainder:
            raise ValueError("n_bins must be a whole number of octaves")
        if config.hop_length % 2 ** (self.octaves - 1):
            raise ValueError(f"hop_length must be divisible by {2 ** (self.octaves - 1)}")
        top_hz = config.fmin_hz * 2**self.octaves
        if top_hz > config.sample_rate / 4:
            raise ValueError("The highest octave must stay below a quarter of the sample rate")
        self.hop_length = config.hop_length
        self.log_scale = config.log_scale

        steps = np.arange(config.bins_per_octave) / config.bins_per_octave
        frequencies = top_hz / 2 * 2**steps / config.sample_rate  # cycles per sample
        q = 1 / (2 ** (1 / config.bins_per_octave) - 1)
        half = math.ceil(q / frequencies[0] / 2)
        n = np.arange(-half, half + 1)
        filters = []
        for frequency in frequencies:
            position = n * frequency / q  # -0.5 to 0.5 inside the window
            window = np.where(np.abs(position) < 0.5, 0.5 + 0.5 * np.cos(2 * np.pi * position), 0)
            window *= 2 / window.sum()  # a sine of amplitude 1 gives magnitude 1
            phase = 2 * np.pi * frequency * n
            filters.append((window * np.cos(phase), window * np.sin(phase)))
        real, imaginary = zip(*filters, strict=True)
        bank = torch.tensor(np.array(real + imaginary), dtype=torch.float32)

        taps = np.arange(-31, 32)
        lowpass = 0.5 * np.sinc(taps / 2) * np.blackman(len(taps) + 2)[1:-1]
        lowpass = torch.tensor(lowpass / lowpass.sum(), dtype=torch.float32)
        # Not in checkpoints: both are rebuilt from the config.
        self.register_buffer("bank", bank[:, None], persistent=False)
        self.register_buffer("lowpass", lowpass[None, None], persistent=False)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        peak = audio.abs().amax(dim=1, keepdim=True).clamp(min=1e-5)
        x = (audio / peak).unsqueeze(1)
        hop = self.hop_length
        octaves = []
        for octave in range(self.octaves):
            if octave:
                x = F.conv1d(x, self.lowpass, stride=2, padding=self.lowpass.shape[-1] // 2)
                hop //= 2
            response = F.conv1d(x, self.bank, stride=hop, padding=self.bank.shape[-1] // 2)
            real, imaginary = response.chunk(2, dim=1)
            octaves.insert(0, torch.sqrt(real * real + imaginary * imaginary))
        return torch.log1p(self.log_scale * torch.cat(octaves, dim=1)).transpose(1, 2)


@lru_cache(maxsize=1)
def _transform(config: FeatureConfig) -> LogCQT:
    return LogCQT(config)


@torch.no_grad()
def extract(audio: np.ndarray, config: FeatureConfig) -> np.ndarray:
    """Return float32 features of shape (frames, n_bins) for mono audio."""
    samples = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    return _transform(config)(samples[None])[0].numpy()


def extract_file(path: str | Path, config: FeatureConfig) -> np.ndarray:
    audio, _ = librosa.load(path, sr=config.sample_rate, mono=True)
    return extract(audio, config)
