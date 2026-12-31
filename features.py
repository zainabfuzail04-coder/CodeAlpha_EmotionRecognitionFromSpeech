"""Shared audio loading, validation, augmentation, and MFCC feature extraction.

Used identically by both ``src/train.py`` and ``app.py`` so training and
inference stay 100% consistent.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO, Union

import librosa
import numpy as np
import soundfile as sf

# ---------------------------------------------------------------------------
# Constants (single source of truth for training and inference)
# ---------------------------------------------------------------------------
SAMPLE_RATE: int = 22050
DURATION_SEC: float = 4.0
TARGET_SAMPLES: int = int(SAMPLE_RATE * DURATION_SEC)  # 88,200 samples

N_MFCC: int = 40
N_FFT: int = 2048
HOP_LENGTH: int = 512
N_MELS: int = 128
MAX_FRAMES: int = 1 + (TARGET_SAMPLES // HOP_LENGTH)  # 173 frames
NUM_CHANNELS: int = N_MFCC * 3  # MFCC + Delta + Delta-Delta = 120

MIN_DURATION_SEC: float = 0.25
LONG_WARNING_SEC: float = 10.0
MAX_DURATION_SEC: float = 120.0
MAX_FILE_BYTES: int = 20 * 1024 * 1024  # 20 MB

# Silence thresholds evaluated BEFORE peak normalization
# Calibrated below the quietest real RAVDESS speech clip (rms=0.000652, peak=0.006134)
# while still rejecting silent or near-silent recordings.
SILENCE_RMS_THRESHOLD: float = 0.0002
SILENCE_PEAK_THRESHOLD: float = 0.002

EMOTION_MAP: dict[int, str] = {
    1: "Neutral",
    2: "Calm",
    3: "Happy",
    4: "Sad",
    5: "Angry",
    6: "Fearful",
    7: "Disgust",
    8: "Surprised",
}
EMOTION_LABELS: list[str] = [EMOTION_MAP[i] for i in range(1, 9)]
NUM_CLASSES: int = len(EMOTION_LABELS)

AudioSource = Union[str, Path, bytes, bytearray, BinaryIO]


class AudioValidationError(ValueError):
    """Raised when an audio input cannot be safely analyzed."""


@dataclass
class AudioData:
    """Validated, mono, resampled audio signal plus user-facing diagnostics."""

    signal: np.ndarray  # Float32 waveform at SAMPLE_RATE, length == TARGET_SAMPLES
    raw_signal: np.ndarray  # Pre-trim/pad mono signal at SAMPLE_RATE (for waveform display)
    sample_rate: int
    original_duration: float
    original_sample_rate: int
    original_channels: int
    notices: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Audio loading & validation
# ---------------------------------------------------------------------------
def _read_raw_bytes(source: AudioSource) -> bytes:
    """Read raw bytes from a path, bytes object, or file-like buffer."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise AudioValidationError(f"Audio file not found: {path.name}")
        size = path.stat().st_size
        if size == 0:
            raise AudioValidationError(
                "This file is empty (0 bytes). Please upload a valid WAV audio file."
            )
        if size > MAX_FILE_BYTES:
            raise AudioValidationError(
                f"This file is too large ({size / (1024 * 1024):.1f} MB). "
                "Please upload a WAV file smaller than 20 MB."
            )
        return path.read_bytes()

    if isinstance(source, (bytes, bytearray)):
        data = bytes(source)
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)

    if not data:
        raise AudioValidationError(
            "No audio data received (empty file). Please upload a valid WAV file or record your voice."
        )
    if len(data) > MAX_FILE_BYTES:
        raise AudioValidationError(
            f"This file is too large ({len(data) / (1024 * 1024):.1f} MB). "
            "Please upload a WAV file smaller than 20 MB."
        )
    return data


def _select_most_active_window(y: np.ndarray, target_samples: int) -> np.ndarray:
    """Select the highest-energy contiguous window of length ``target_samples``."""
    if len(y) <= target_samples:
        return y
    frame_len = HOP_LENGTH * 4
    energy = np.convolve(y.astype(np.float64) ** 2, np.ones(frame_len), mode="valid")
    if len(energy) == 0:
        return y[:target_samples]
    win_len = max(1, target_samples - frame_len + 1)
    csum = np.concatenate([[0.0], np.cumsum(energy)])
    if len(csum) <= win_len:
        start = int(np.argmax(energy))
    else:
        window_energies = csum[win_len:] - csum[:-win_len]
        start = int(np.argmax(window_energies))
    start = min(start, len(y) - target_samples)
    return y[start : start + target_samples]


def load_and_validate_audio(
    source: AudioSource,
    *,
    trim_silence: bool = True,
) -> AudioData:
    """Load, validate, convert to mono, resample, and standardize an audio clip.

    Handles empty, corrupt/invalid, stereo, silent, very short, and very long
    inputs gracefully by raising ``AudioValidationError`` with a friendly
    message or returning helpful ``notices``.
    """
    raw_bytes = _read_raw_bytes(source)
    notices: list[str] = []

    try:
        audio, orig_sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=True)
    except Exception as exc:
        raise AudioValidationError(
            "Could not read this file as a valid audio recording. "
            "Please upload a standard uncompressed WAV file (PCM/float) or record with the microphone."
        ) from exc

    if audio.size == 0 or audio.shape[0] == 0:
        raise AudioValidationError(
            "This audio file contains no samples. Please upload a valid recording."
        )
    if orig_sr <= 0:
        raise AudioValidationError("This audio file has an invalid sample rate.")

    orig_channels = int(audio.shape[1])
    if not np.isfinite(audio).all():
        audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
        notices.append("Invalid sample values (NaN/Inf) were cleaned before analysis.")

    # Convert stereo / multi-channel audio to mono
    if orig_channels > 1:
        y = np.mean(audio, axis=1).astype(np.float32)
        notices.append(
            f"Multi-channel audio ({orig_channels} channels) detected — converted to mono."
        )
    else:
        y = audio[:, 0].astype(np.float32)

    orig_duration = float(len(y)) / float(orig_sr)

    if orig_duration < MIN_DURATION_SEC:
        raise AudioValidationError(
            f"Audio is too short ({orig_duration:.2f} s). "
            f"Please provide at least {MIN_DURATION_SEC:.2f} seconds of clear speech."
        )

    if orig_duration > MAX_DURATION_SEC:
        raise AudioValidationError(
            f"Audio is too long ({orig_duration:.1f} s). "
            f"Please upload a clip shorter than {MAX_DURATION_SEC:.0f} seconds "
            "so the emotion estimate stays focused on a single utterance."
        )

    # Check silence BEFORE normalization so quiet noise isn't amplified into speech
    raw_rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    raw_peak = float(np.max(np.abs(y)))
    if raw_rms < SILENCE_RMS_THRESHOLD or raw_peak < SILENCE_PEAK_THRESHOLD:
        raise AudioValidationError(
            "This recording appears to be silent or too quiet to analyze. "
            "Please speak closer to the microphone or upload a clearer speech clip."
        )

    # Resample to model sample rate
    if orig_sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=orig_sr, target_sr=SAMPLE_RATE).astype(np.float32)

    raw_signal = y.copy()

    # Trim leading/trailing silence (with safeguard so we never wipe out short speech)
    if trim_silence:
        trimmed, _ = librosa.effects.trim(y, top_db=30)
        if len(trimmed) >= int(SAMPLE_RATE * MIN_DURATION_SEC):
            y = trimmed

    if orig_duration > LONG_WARNING_SEC:
        notices.append(
            f"Long recording ({orig_duration:.1f} s) detected — analyzing the most active "
            f"{DURATION_SEC:.0f}-second speech segment."
        )
    elif orig_duration > DURATION_SEC + 0.5:
        notices.append(
            f"Clip is {orig_duration:.1f} s long — focusing on the most active "
            f"{DURATION_SEC:.0f}-second segment."
        )

    if orig_duration < 1.0:
        notices.append(
            f"Short clip ({orig_duration:.2f} s) — padded with silence to {DURATION_SEC:.0f} s. "
            "Longer utterances (2–5 s) usually yield more reliable predictions."
        )

    # Crop or pad to fixed target length
    if len(y) > TARGET_SAMPLES:
        y = _select_most_active_window(y, TARGET_SAMPLES)
    elif len(y) < TARGET_SAMPLES:
        pad_total = TARGET_SAMPLES - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode="constant")

    # Peak normalize for consistent volume across microphones/actors
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = (y / peak * 0.95).astype(np.float32)

    return AudioData(
        signal=y.astype(np.float32),
        raw_signal=raw_signal,
        sample_rate=SAMPLE_RATE,
        original_duration=orig_duration,
        original_sample_rate=int(orig_sr),
        original_channels=orig_channels,
        notices=notices,
    )


def pad_or_crop(y: np.ndarray, target_samples: int = TARGET_SAMPLES) -> np.ndarray:
    """Pad or crop a 1D waveform to ``target_samples`` and peak-normalize."""
    y = np.asarray(y, dtype=np.float32)
    if len(y) > target_samples:
        y = _select_most_active_window(y, target_samples)
    elif len(y) < target_samples:
        pad_total = target_samples - len(y)
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        y = np.pad(y, (pad_left, pad_right), mode="constant")
    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = y / peak * 0.95
    return y.astype(np.float32)


# ---------------------------------------------------------------------------
# Feature extraction (MFCC + Delta + Delta-Delta)
# ---------------------------------------------------------------------------
def extract_mfcc_features(
    y: np.ndarray,
    sr: int = SAMPLE_RATE,
    *,
    return_components: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract time-major MFCC + Delta + Delta-Delta features of shape ``(173, 120)``.

    Parameters
    ----------
    y : np.ndarray
        Mono audio waveform (automatically padded/cropped to ``TARGET_SAMPLES``).
    sr : int
        Sample rate (defaults to ``SAMPLE_RATE``).
    return_components : bool
        If True, also return a dict containing the individual ``(40, 173)`` matrices
        for ``mfcc``, ``delta``, and ``delta2`` (useful for heatmap visualizations).
    """
    if len(y) != TARGET_SAMPLES:
        y = pad_or_crop(y, TARGET_SAMPLES)

    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    delta = librosa.feature.delta(mfcc, order=1)
    delta2 = librosa.feature.delta(mfcc, order=2)

    # Guarantee exact frame count (173)
    def _fix_frames(mat: np.ndarray) -> np.ndarray:
        if mat.shape[1] > MAX_FRAMES:
            return mat[:, :MAX_FRAMES]
        if mat.shape[1] < MAX_FRAMES:
            return np.pad(mat, ((0, 0), (0, MAX_FRAMES - mat.shape[1])), mode="edge")
        return mat

    mfcc = _fix_frames(mfcc).astype(np.float32)
    delta = _fix_frames(delta).astype(np.float32)
    delta2 = _fix_frames(delta2).astype(np.float32)

    # Stack channels then transpose to (time_steps, features) = (173, 120)
    stacked = np.vstack([mfcc, delta, delta2]).T.astype(np.float32)
    if not np.isfinite(stacked).all():
        stacked = np.nan_to_num(stacked, nan=0.0, posinf=0.0, neginf=0.0)

    if return_components:
        return stacked, {"mfcc": mfcc, "delta": delta, "delta2": delta2}
    return stacked


# ---------------------------------------------------------------------------
# Data augmentation (used ONLY on training split inside src/train.py)
# ---------------------------------------------------------------------------
def augment_noise(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Add subtle Gaussian noise scaled to the signal amplitude."""
    rms = float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))
    snr_db = float(rng.uniform(18.0, 28.0))
    noise_rms = rms / (10.0 ** (snr_db / 20.0)) if rms > 1e-6 else 0.002
    noise = rng.normal(0.0, noise_rms, size=y.shape).astype(np.float32)
    return (y + noise).astype(np.float32)


def augment_pitch_shift(
    y: np.ndarray, sr: int, rng: np.random.Generator
) -> np.ndarray:
    """Shift pitch by ±1.0 to ±2.5 semitones without altering duration."""
    sign = -1.0 if rng.random() < 0.5 else 1.0
    steps = sign * float(rng.uniform(1.0, 2.5))
    return librosa.effects.pitch_shift(y=y, sr=sr, n_steps=steps).astype(np.float32)


def augment_time_stretch(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Stretch or compress speaking rate slightly (0.88x–0.94x or 1.06x–1.14x)."""
    if rng.random() < 0.5:
        rate = float(rng.uniform(0.88, 0.94))
    else:
        rate = float(rng.uniform(1.06, 1.14))
    return librosa.effects.time_stretch(y=y, rate=rate).astype(np.float32)


# ---------------------------------------------------------------------------
# Feature standardization (fit on TRAIN only, applied identically at inference)
# ---------------------------------------------------------------------------
def fit_scaler(x_train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel mean and std across ``(N, T, F)`` training tensor."""
    mean = np.mean(x_train, axis=(0, 1), keepdims=False).astype(np.float32)
    std = np.std(x_train, axis=(0, 1), keepdims=False).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_scaler(
    x: np.ndarray, mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Standardize feature tensor ``(..., F)`` using saved training stats."""
    return ((x - mean) / std).astype(np.float32)


def save_scaler(path: str | Path, mean: np.ndarray, std: np.ndarray) -> None:
    """Save scaler statistics and feature config to an ``.npz`` file."""
    np.savez_compressed(
        path,
        mean=mean.astype(np.float32),
        std=std.astype(np.float32),
        sample_rate=np.int32(SAMPLE_RATE),
        duration_sec=np.float32(DURATION_SEC),
        n_mfcc=np.int32(N_MFCC),
        n_fft=np.int32(N_FFT),
        hop_length=np.int32(HOP_LENGTH),
        max_frames=np.int32(MAX_FRAMES),
        num_channels=np.int32(NUM_CHANNELS),
    )


def load_scaler(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load saved per-channel scaler statistics from an ``.npz`` file."""
    data = np.load(path)
    return data["mean"].astype(np.float32), data["std"].astype(np.float32)


# ---------------------------------------------------------------------------
# RAVDESS filename parser
# ---------------------------------------------------------------------------
def parse_ravdess_filename(path: str | Path) -> dict[str, int | str] | None:
    """Parse RAVDESS filename ``MM-VC-EE-II-SS-RR-AA.wav``.

    Returns None if the filename does not match the audio-only speech pattern.
    """
    p = Path(path)
    parts = p.stem.split("-")
    if len(parts) != 7 or p.suffix.lower() != ".wav":
        return None
    try:
        modality, vocal_channel, emotion, intensity, statement, repetition, actor = (
            int(part) for part in parts
        )
    except ValueError:
        return None
    if modality != 3 or vocal_channel != 1 or emotion not in EMOTION_MAP:
        return None
    return {
        "path": str(p),
        "filename": p.name,
        "modality": modality,
        "vocal_channel": vocal_channel,
        "emotion_code": emotion,
        "emotion_idx": emotion - 1,
        "emotion": EMOTION_MAP[emotion],
        "intensity": intensity,
        "statement": statement,
        "repetition": repetition,
        "actor": actor,
        "gender": "Female" if actor % 2 == 0 else "Male",
    }
