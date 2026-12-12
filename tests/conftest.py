"""Shared pytest configuration and fixtures."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# Ensure Qt runs headlessly during automated test execution.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def sample_rate() -> int:
    return 16000


@pytest.fixture
def stereo_sine_wav(tmp_path: Path, sample_rate: int) -> Path:
    """Create a 2-second 440 Hz stereo WAV file for testing."""
    duration_sec = 2.0
    num_frames = int(sample_rate * duration_sec)
    t = np.arange(num_frames, dtype=np.float32) / sample_rate
    left = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.25 * np.cos(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack((left, right)).astype(np.float32)

    out_path = tmp_path / "test_tone.wav"
    sf.write(str(out_path), stereo, sample_rate, subtype="FLOAT")
    return out_path
