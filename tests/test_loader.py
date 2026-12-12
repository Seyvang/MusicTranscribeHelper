"""Unit tests for transcribe.audio.loader."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest
import soundfile as sf

from transcribe.audio.loader import AudioLoadError, load_audio, to_canonical_stereo


def test_to_canonical_stereo_conversions() -> None:
    mono_1d = np.array([0.1, -0.2, 0.3], dtype=np.float64)
    stereo, src_ch = to_canonical_stereo(mono_1d)
    assert src_ch == 1
    assert stereo.shape == (3, 2)
    assert stereo.dtype == np.float32
    assert stereo.flags["C_CONTIGUOUS"]
    np.testing.assert_allclose(stereo[:, 0], mono_1d, atol=1e-6)
    np.testing.assert_allclose(stereo[:, 1], mono_1d, atol=1e-6)

    mono_2d = np.array([[0.5], [-0.5]], dtype=np.float32)
    stereo_2d, src_ch = to_canonical_stereo(mono_2d)
    assert src_ch == 1
    assert stereo_2d.shape == (2, 2)

    quad = np.array([[1.0, 0.0, 0.5, 0.5]], dtype=np.float32)
    stereo_quad, src_ch = to_canonical_stereo(quad)
    assert src_ch == 4
    assert stereo_quad.shape == (1, 2)
    np.testing.assert_allclose(stereo_quad, [[0.75, 0.25]], atol=1e-6)

    with pytest.raises(AudioLoadError):
        to_canonical_stereo(np.zeros((2, 0), dtype=np.float32))
    with pytest.raises(AudioLoadError):
        to_canonical_stereo(np.zeros((2, 2, 2), dtype=np.float32))


def test_load_audio_wav_flac_ogg(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    mono = (0.4 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    for ext in (".wav", ".flac", ".ogg"):
        file_path = tmp_path / f"sample{ext}"
        sf.write(str(file_path), mono, sr)
        loaded = load_audio(file_path)
        assert loaded.sample_rate == sr
        assert loaded.channels == 2
        assert loaded.source_channels == 1
        assert loaded.num_frames == loaded.audio.shape[0]
        assert loaded.audio.dtype == np.float32
        assert loaded.audio.flags["C_CONTIGUOUS"]
        assert loaded.duration_sec == pytest.approx(loaded.num_frames / sr)
        np.testing.assert_allclose(loaded.audio[:, 0], loaded.audio[:, 1], atol=1e-6)


def test_load_audio_pyav_mp3_and_aac(tmp_path: Path) -> None:
    """Encode an AAC (.m4a) or MP3 (.mp3) file via PyAV and verify decoding."""
    sr = 44100
    samples = sr // 2  # 0.5 sec
    t = np.arange(samples, dtype=np.float32) / sr
    tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    stereo_planar = np.vstack((tone, tone))

    out_path = tmp_path / "sample.mp3"
    with av.open(str(out_path), mode="w") as container:
        stream = container.add_stream("mp3", rate=sr)
        stream.layout = "stereo"
        chunk_size = 1152
        for start in range(0, samples, chunk_size):
            chunk = stereo_planar[:, start : start + chunk_size]
            if chunk.shape[1] < chunk_size:
                pad = np.zeros((2, chunk_size - chunk.shape[1]), dtype=np.float32)
                chunk = np.hstack((chunk, pad))
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
            frame.sample_rate = sr
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    loaded = load_audio(out_path)
    assert loaded.sample_rate == sr
    assert loaded.channels == 2
    assert loaded.audio.dtype == np.float32
    assert loaded.audio.flags["C_CONTIGUOUS"]
    assert loaded.num_frames > samples // 2


def test_load_audio_errors(tmp_path: Path) -> None:
    with pytest.raises(AudioLoadError):
        load_audio(tmp_path / "does_not_exist.wav")

    bad_file = tmp_path / "corrupt.mp3"
    bad_file.write_bytes(b"not valid audio data")
    with pytest.raises(AudioLoadError):
        load_audio(bad_file)
