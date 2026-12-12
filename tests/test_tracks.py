"""Unit tests for transcribe.audio.tracks."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe.audio.tracks import TrackBuffer, TrackSet


def test_track_buffer_coercion_and_validation() -> None:
    mono = np.array([0.25, -0.5], dtype=np.float64)
    tb = TrackBuffer(name="Master", audio=mono)
    assert tb.audio.shape == (2, 2)
    assert tb.audio.dtype == np.float32
    assert tb.audio.flags["C_CONTIGUOUS"]

    with pytest.raises(ValueError):
        TrackBuffer(name="Bad", audio=np.zeros((2, 2, 2), dtype=np.float32))


def test_track_set_mixing_gain_mute_solo() -> None:
    bass = TrackBuffer("Bass", np.ones((4, 2), dtype=np.float32) * 0.4)
    mid = TrackBuffer("Mid", np.ones((4, 2), dtype=np.float32) * 0.2)
    treble = TrackBuffer("Treble", np.ones((4, 2), dtype=np.float32) * 0.1)

    tset = TrackSet([bass, mid, treble])
    assert tset.shape == (4, 2)
    np.testing.assert_allclose(tset.mix(), 0.7, atol=1e-6)

    # Gain adjustment
    tset.set_gain("Mid", 2.0)
    np.testing.assert_allclose(tset.mix(), 0.9, atol=1e-6)

    # Mute removes track from mix
    tset.set_mute("Bass", True)
    np.testing.assert_allclose(tset.mix(), 0.5, atol=1e-6)

    # Solo plays only soloed non-muted tracks
    tset.set_solo("Treble", True)
    np.testing.assert_allclose(tset.mix(), 0.1, atol=1e-6)

    # Muting the only soloed track yields silence
    tset.set_mute("Treble", True)
    np.testing.assert_allclose(tset.mix(), 0.0, atol=1e-6)

    # Shape mismatch raises ValueError
    with pytest.raises(ValueError):
        tset.add_track(TrackBuffer("Other", np.zeros((5, 2), dtype=np.float32)))

    # Unknown track operations raise KeyError
    with pytest.raises(KeyError):
        tset.set_gain("Missing", 1.0)

    assert tset.remove_track("Mid") is True
    assert tset.remove_track("Mid") is False
    tset.clear()
    assert tset.mix().shape == (0, 2)
