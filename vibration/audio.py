"""From a recording to a table of numbers."""

import subprocess
from pathlib import Path

import librosa
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

SAMPLE_RATE = 16_000
WINDOW = 320  # 20 ms
HOP = 160  # 10 ms: each window shares half of its sound with the next one
N_MFCC = 13


def read_audio(path: Path) -> np.ndarray:
    """Decode any audio file to mono, 16 kHz. ffmpeg writes the samples to a pipe."""
    if not Path(path).is_file():
        raise FileNotFoundError(path)
    command = [get_ffmpeg_exe(), "-v", "error", "-i", str(path)]
    command += ["-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise ValueError(f"ffmpeg cannot read {path}: {result.stderr.decode()}")
    return np.frombuffer(result.stdout, dtype=np.float32)


def extract_features(signal: np.ndarray) -> np.ndarray:
    """Return one row of 13 MFCC for each window of 20 ms.

    MFCC describe the shape of the sound spectrum, a little like the ear does.
    """
    mfcc = librosa.feature.mfcc(
        y=signal,
        sr=SAMPLE_RATE,
        n_mfcc=N_MFCC,
        n_fft=512,
        win_length=WINDOW,
        hop_length=HOP,
        n_mels=40,
        center=False,
    )
    return mfcc.T.astype(np.float32)
