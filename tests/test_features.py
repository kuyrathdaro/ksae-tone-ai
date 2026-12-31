import librosa
import numpy as np
import pytest

from pleng_chords.features import FeatureConfig, extract

CONFIG = FeatureConfig()


def sine(hz: float, seconds: float = 3) -> np.ndarray:
    t = np.arange(int(seconds * CONFIG.sample_rate)) / CONFIG.sample_rate
    return np.sin(2 * np.pi * hz * t)


@pytest.mark.parametrize("bin_index", [0, 1, 23, 24, 71, 100, 144, 167])
def test_a_note_lands_in_its_own_bin(bin_index):
    features = extract(sine(CONFIG.fmin_hz * 2 ** (bin_index / 24)), CONFIG)
    middle = features[len(features) // 2]
    assert middle.argmax() == bin_index
    # Amplitude 1 gives magnitude 1 in every octave; notes 2+ semitones away stay quiet.
    assert np.expm1(middle[bin_index]) / CONFIG.log_scale == pytest.approx(1, abs=0.03)
    far = np.abs(np.arange(CONFIG.n_bins) - bin_index) >= 4
    assert np.expm1(middle[far]).max() / CONFIG.log_scale < 0.03


def test_agrees_with_librosa():
    rng = np.random.default_rng(0)
    audio = sum(rng.uniform(0.2, 1) * sine(librosa.midi_to_hz(m)) for m in (36, 48, 55, 64, 72, 91))
    ours = extract(audio, CONFIG)
    theirs = np.abs(librosa.cqt(
        audio / np.abs(audio).max(), sr=CONFIG.sample_rate, hop_length=CONFIG.hop_length,
        fmin=CONFIG.fmin_hz, n_bins=CONFIG.n_bins, bins_per_octave=CONFIG.bins_per_octave,
        scale=False,
    )).T
    n = min(len(ours), len(theirs))
    middle = slice(n // 3, 2 * n // 3)
    # librosa's unscaled magnitudes grow with filter length, so compare each frame per octave.
    for octave in range(7):
        bins = slice(octave * 24, octave * 24 + 24)
        a, b = np.expm1(ours[middle, bins]).ravel(), theirs[middle, bins].ravel()
        if a.max() > 1:
            assert np.corrcoef(a, b)[0, 1] > 0.97


@pytest.mark.parametrize("samples", [1, 2048, 2049, 100_001])
def test_frame_count_and_silence(samples):
    features = extract(np.zeros(samples), CONFIG)
    assert features.shape == ((samples - 1) // 2048 + 1, 168)
    assert not features.any()


def test_volume_does_not_matter():
    quiet, loud = extract(sine(440) * 0.01, CONFIG), extract(sine(440), CONFIG)
    np.testing.assert_allclose(quiet, loud, atol=1e-3)
