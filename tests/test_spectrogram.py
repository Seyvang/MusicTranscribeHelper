"""Unit tests for piano-aligned spectrogram analysis."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe.analysis.spectrogram import (
    MIDI_HIGH,
    MIDI_LOW,
    analyze_range,
    analyze_window,
    is_black_key,
    midi_to_freq,
    midi_to_name,
)

SR = 16000


def _tone(freq: float, seconds: float = 1.0, amp: float = 0.5, start: float = 0.0) -> np.ndarray:
    """Stereo segment of one sine, optionally placed after silence."""
    total = int(SR * (start + seconds))
    t = np.arange(total, dtype=np.float64) / SR
    mono = np.where(
        t >= start, amp * np.sin(2.0 * np.pi * freq * (t - start)), 0.0
    ).astype(np.float32)
    return np.column_stack((mono, mono)).astype(np.float32)


def test_midi_helpers() -> None:
    assert midi_to_freq(69) == pytest.approx(440.0)
    assert midi_to_freq(60) == pytest.approx(261.63, abs=0.01)
    assert midi_to_name(60) == "C4"
    assert midi_to_name(69) == "A4"
    assert midi_to_name(21) == "A0"
    assert is_black_key(61)
    assert not is_black_key(60)


def test_analyze_window_single_note() -> None:
    audio = _tone(midi_to_freq(69))
    spectrum = analyze_window(audio, SR, center_sec=0.5, window_sec=1.0)
    assert spectrum.midi_notes[0] == MIDI_LOW
    assert spectrum.midi_notes[-1] == MIDI_HIGH
    peaks = spectrum.top_peaks(4)
    assert peaks[0].midi == 69
    assert peaks[0].name == "A4"
    assert peaks[0].db_below_max == pytest.approx(0.0, abs=1e-4)
    assert spectrum.magnitude_for(69) == pytest.approx(1.0)


def test_analyze_window_chord_top_peaks() -> None:
    chord = (_tone(midi_to_freq(60), amp=0.3) + _tone(midi_to_freq(64), amp=0.3)).astype(np.float32)
    peaks = analyze_window(chord, SR, center_sec=0.5, window_sec=1.0).top_peaks(4)
    assert {p.midi for p in peaks[:2]} == {60, 64}
    assert {p.name for p in peaks[:2]} == {"C4", "E4"}


def test_analyze_window_silence() -> None:
    silence = np.zeros((SR, 2), dtype=np.float32)
    spectrum = analyze_window(silence, SR, center_sec=0.5, window_sec=1.0)
    assert spectrum.is_silent
    assert spectrum.top_peaks(4) == []
    np.testing.assert_allclose(spectrum.magnitudes, 0.0)


def test_analyze_window_clamps_at_edges() -> None:
    audio = _tone(midi_to_freq(72))  # C5 at the very start
    peaks = analyze_window(audio, SR, center_sec=0.0, window_sec=1.0).top_peaks(2)
    assert peaks[0].midi == 72


def test_analyze_range_averages_loop_region() -> None:
    # C4 in the first second, E4 in the second; both should surface.
    audio = np.zeros((2 * SR, 2), dtype=np.float32)
    audio[:SR] = _tone(midi_to_freq(60), seconds=1.0)
    audio[SR:] = _tone(midi_to_freq(64), seconds=1.0)
    spectrum = analyze_range(audio, SR, start_sec=0.0, end_sec=2.0, window_sec=0.5)
    peak_midis = {p.midi for p in spectrum.top_peaks(4)}
    assert 60 in peak_midis
    assert 64 in peak_midis


def test_spectrogram_validation() -> None:
    with pytest.raises(ValueError):
        analyze_window(np.zeros((10, 2), dtype=np.float32), 0, center_sec=0.0)
    empty = analyze_window(np.zeros((0, 2), dtype=np.float32), SR, center_sec=0.0)
    assert empty.is_silent
