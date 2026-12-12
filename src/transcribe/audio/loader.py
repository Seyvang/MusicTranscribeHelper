"""Audio decoding into canonical contiguous float32 stereo NumPy buffers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np
import soundfile as sf

SOUNDFILE_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif"})
PYAV_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".m4a", ".aac", ".opus", ".wma"})
SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = SOUNDFILE_EXTENSIONS | PYAV_EXTENSIONS


class AudioLoadError(RuntimeError):
    """Raised when an audio file cannot be opened or decoded."""


@dataclass(frozen=True, slots=True)
class LoadedAudio:
    """Canonical decoded audio data in contiguous float32 stereo format."""

    audio: np.ndarray
    sample_rate: int
    duration_sec: float
    num_frames: int
    channels: int
    source_channels: int
    file_path: Path


def to_canonical_stereo(data: np.ndarray) -> tuple[np.ndarray, int]:
    """Convert 1D or 2D audio samples to contiguous float32 stereo (num_frames, 2)."""
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        source_channels = 1
        stereo = np.column_stack((arr, arr))
    elif arr.ndim == 2:
        source_channels = arr.shape[1]
        if source_channels <= 0:
            raise AudioLoadError("Audio stream contains zero channels.")
        if source_channels == 1:
            stereo = np.repeat(arr, 2, axis=1)
        elif source_channels == 2:
            stereo = arr
        else:
            left = arr[:, 0::2].mean(axis=1)
            right = arr[:, 1::2].mean(axis=1)
            stereo = np.column_stack((left, right))
    else:
        raise AudioLoadError(f"Unsupported audio array dimensionality: {arr.ndim}")

    return np.ascontiguousarray(stereo, dtype=np.float32), source_channels


def _decode_with_soundfile(path: Path) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    return data, int(sample_rate)


def _decode_with_pyav(path: Path) -> tuple[np.ndarray, int]:
    try:
        container = av.open(str(path))
    except Exception as exc:
        raise AudioLoadError(f"Failed to open '{path.name}' with PyAV: {exc}") from exc

    with container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise AudioLoadError(f"No audio stream found in '{path.name}'.")

        stream = audio_streams[0]
        target_rate = int(stream.rate or 0)
        source_channels = int(getattr(stream, "channels", 0) or 0)

        resampler = (
            av.AudioResampler(format="fltp", layout="stereo", rate=target_rate)
            if target_rate > 0
            else av.AudioResampler(format="fltp", layout="stereo")
        )

        chunks: list[np.ndarray] = []

        def _collect(resampled_result: av.AudioFrame | list[av.AudioFrame] | None) -> None:
            nonlocal target_rate
            if resampled_result is None:
                return
            frames = resampled_result if isinstance(resampled_result, list) else [resampled_result]
            for rf in frames:
                if target_rate <= 0 and rf.sample_rate:
                    target_rate = int(rf.sample_rate)
                arr = rf.to_ndarray()
                if arr.ndim == 2 and arr.shape[0] == 2:
                    chunks.append(arr.T)
                elif arr.ndim == 2 and arr.shape[0] == 1:
                    chunks.append(arr.reshape(-1, 2))
                elif arr.ndim == 1:
                    chunks.append(arr.reshape(-1, 2))
                else:
                    chunks.append(arr.T)

        try:
            for frame in container.decode(stream):
                if source_channels <= 0:
                    source_channels = len(frame.layout.channels)
                _collect(resampler.resample(frame))
            _collect(resampler.resample(None))
        except Exception as exc:
            raise AudioLoadError(f"Error decoding '{path.name}' with PyAV: {exc}") from exc

    if not chunks or target_rate <= 0:
        raise AudioLoadError(f"Decoded audio from '{path.name}' is empty.")

    combined = np.concatenate(chunks, axis=0)
    return combined, target_rate


def load_audio(path: str | Path) -> LoadedAudio:
    """Decode an audio file into canonical float32 stereo + metadata."""
    file_path = Path(path)
    if not file_path.exists() or not file_path.is_file():
        raise AudioLoadError(f"Audio file does not exist: {file_path}")

    ext = file_path.suffix.lower()
    raw_data: np.ndarray | None = None
    sample_rate = 0

    if ext in SOUNDFILE_EXTENSIONS:
        try:
            raw_data, sample_rate = _decode_with_soundfile(file_path)
        except Exception:
            raw_data = None

    if raw_data is None:
        raw_data, sample_rate = _decode_with_pyav(file_path)

    if sample_rate <= 0 or raw_data.size == 0:
        raise AudioLoadError(f"Decoded audio from '{file_path.name}' contains no frames.")

    stereo, source_channels = to_canonical_stereo(raw_data)
    num_frames = int(stereo.shape[0])
    if num_frames == 0:
        raise AudioLoadError(f"Decoded audio from '{file_path.name}' contains zero frames.")

    duration_sec = num_frames / sample_rate
    return LoadedAudio(
        audio=stereo,
        sample_rate=sample_rate,
        duration_sec=duration_sec,
        num_frames=num_frames,
        channels=2,
        source_channels=source_channels,
        file_path=file_path,
    )
