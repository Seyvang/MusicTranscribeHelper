"""Unit tests for transcribe.analysis.waveform."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe.analysis.waveform import DEFAULT_BLOCK_SIZES, PeakPyramid


def test_peak_pyramid_levels_and_accuracy() -> None:
    sr = 10000
    # 5000 frames: not an exact multiple of 64, 256, 1024, or 4096 -> tests tail handling.
    num_frames = 5000
    left = np.linspace(-0.5, 0.8, num_frames, dtype=np.float32)
    right = np.linspace(0.6, -0.9, num_frames, dtype=np.float32)
    stereo = np.column_stack((left, right))

    pyramid = PeakPyramid(stereo, sr)
    assert pyramid.block_sizes == DEFAULT_BLOCK_SIZES
    assert pyramid.duration_sec == pytest.approx(0.5)

    lvl_64 = pyramid.levels[64]
    expected_blocks_64 = (num_frames + 63) // 64
    assert lvl_64.num_blocks == expected_blocks_64
    assert lvl_64.mins[0] == pytest.approx(min(left[:64].min(), right[:64].min()))
    assert lvl_64.maxs[0] == pytest.approx(max(left[:64].max(), right[:64].max()))

    # Verify remainder tail block is accurate and not zero-padded.
    tail_start = (num_frames // 64) * 64
    assert lvl_64.mins[-1] == pytest.approx(min(left[tail_start:].min(), right[tail_start:].min()))
    assert lvl_64.maxs[-1] == pytest.approx(max(left[tail_start:].max(), right[tail_start:].max()))


def test_peak_pyramid_level_selection_and_query() -> None:
    sr = 44100
    num_frames = sr * 60  # 60 seconds = 2,646,000 frames
    audio = np.zeros((num_frames, 2), dtype=np.float32)
    audio[:, 0] = 0.5
    audio[:, 1] = -0.5

    pyramid = PeakPyramid(audio, sr)

    # Full 60s window with 500 bins -> ideal block ~5292 -> picks coarsest (4096)
    coarse = pyramid.select_level(0.0, 60.0, target_bins=500)
    assert coarse.block_size == 4096

    # 1s window with 600 bins -> ideal block ~73 -> picks 64
    fine = pyramid.select_level(10.0, 11.0, target_bins=600)
    assert fine.block_size == 64

    times, mins, maxs = pyramid.query(0.0, 60.0, target_bins=500)
    assert len(times) == len(mins) == len(maxs)
    assert times[0] >= 0.0
    assert times[-1] <= 60.0
    np.testing.assert_allclose(mins, -0.5)
    np.testing.assert_allclose(maxs, 0.5)

    # Ultra-tight zoom (< 128 samples) returns exact samples
    t_zoom, min_zoom, max_zoom = pyramid.query(1.0, 1.0 + 50 / sr, target_bins=200)
    assert 49 <= len(t_zoom) <= 52
    np.testing.assert_allclose(min_zoom, -0.5)
    np.testing.assert_allclose(max_zoom, 0.5)

    # Invalid/empty range returns empty arrays
    t_empty, m1, m2 = pyramid.query(5.0, 5.0)
    assert len(t_empty) == len(m1) == len(m2) == 0
