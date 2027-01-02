"""Optional vocal & drum removal (harmonic stem extraction) via Demucs.

Demucs is NOT a required dependency. Install it only on machines where you want
``--separate`` / ``?separate=true`` for dense studio pop mixes:

    pip install demucs
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import librosa
import numpy as np
import soundfile

VALID_DEMUCS_MODELS = frozenset({"htdemucs", "htdemucs_ft", "mdx_extra", "mdx_extra_q"})


def is_available() -> bool:
    """Return True if a Demucs CLI or Python module is installed."""
    if shutil.which("demucs") is not None:
        return True
    try:
        import importlib.util

        return importlib.util.find_spec("demucs") is not None
    except Exception:
        return False


def _run_demucs(input_wav: Path, out_dir: Path, model: str, timeout: float) -> Path:
    """Run Demucs safely with list arguments (never shell=True) and return the stem directory."""
    if model not in VALID_DEMUCS_MODELS:
        raise ValueError(f"Unsupported Demucs model {model!r}")
    exe = shutil.which("demucs")
    if exe is not None:
        cmd = [exe, "-n", model, "-o", str(out_dir), str(input_wav)]
    else:
        cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", str(out_dir), str(input_wav)]
    try:
        result = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=False,
            timeout=timeout,
        )
    except FileNotFoundError as error:
        raise RuntimeError(
            "Stem separation requires optional package 'demucs' (pip install demucs)."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("Stem separation timed out.") from error
    if result.returncode != 0:
        raise RuntimeError("Demucs stem separation failed.")
    stem_dir = out_dir / model / input_wav.stem
    if not stem_dir.is_dir():
        raise RuntimeError("Demucs did not produce expected stem files.")
    return stem_dir


def separate_harmonic_audio(
    audio: np.ndarray,
    sample_rate: int,
    *,
    model: str = "htdemucs",
    timeout: float = 180.0,
) -> np.ndarray:
    """Extract the harmonic accompaniment (``bass + other``) by removing vocals and drums."""
    if not is_available():
        raise RuntimeError(
            "Stem separation requires optional package 'demucs' (pip install demucs)."
        )
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        raise ValueError("Audio must be a non-empty 1D mono array.")

    with tempfile.TemporaryDirectory(prefix="ksae_sep_") as tmp:
        tmp_path = Path(tmp)
        src_wav = tmp_path / "mix.wav"
        out_dir = tmp_path / "stems"
        soundfile.write(src_wav, samples, sample_rate, format="WAV")
        stem_dir = _run_demucs(src_wav, out_dir, model=model, timeout=timeout)

        combined = np.zeros(samples.size, dtype=np.float32)
        found = 0
        for stem_name in ("bass", "other"):
            stem_file = stem_dir / f"{stem_name}.wav"
            if not stem_file.is_file():
                continue
            stem_audio, _ = librosa.load(stem_file, sr=sample_rate, mono=True)
            stem_vec = np.asarray(stem_audio, dtype=np.float32)
            n = min(combined.size, stem_vec.size)
            combined[:n] += stem_vec[:n]
            found += 1
        if found == 0:
            raise RuntimeError("Demucs did not output 'bass' or 'other' harmonic stems.")
        peak = float(np.abs(combined).max())
        if peak > 1.0:
            combined /= peak
        return combined
