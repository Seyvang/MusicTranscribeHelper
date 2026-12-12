"""Piano-aligned spectrum analysis for the Stage 3 spectrogram widget.

FFT magnitudes are summed into semitone bands spanning MIDI 21 (A0) to
MIDI 108 (C8), so every bin maps 1:1 to a piano key at A4 = 440 Hz tuning.
This is the Constant-Q layout from the plan, computed with a Hann-windowed
rFFT (long zero-padding for low-note resolution) instead of librosa.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

MIDI_LOW = 21
MIDI_HIGH = 108
NOTE_NAMES: tuple[str, ...] = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
PEAK_THRESHOLD_DB = -48.0


def midi_to_freq(midi: int) -> float:
    """Frequency of a MIDI note at A4 = 440 Hz."""
    return 440.0 * (2.0 ** ((int(midi) - 69) / 12.0))


def midi_to_name(midi: int) -> str:
    """Note name with octave, e.g. MIDI 60 -> 'C4', 69 -> 'A4'."""
    midi = int(midi)
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def is_black_key(midi: int) -> bool:
    """True when the MIDI note is a piano black key."""
    return int(midi) % 12 in (1, 3, 6, 8, 10)


@dataclass(frozen=True, slots=True)
class NotePeak:
    """One highlighted note in the analyzed window."""

    midi: int
    name: str
    freq_hz: float
    magnitude: float
    db_below_max: float


@dataclass(frozen=True)
class NoteSpectrum:
    """Per-semitone magnitudes (MIDI_LOW..MIDI_HIGH) for one analysis window."""

    midi_notes: tuple[int, ...]
    magnitudes: np.ndarray
    magnitudes_db: np.ndarray

    @property
    def is_silent(self) -> bool:
        return bool(self.magnitudes.size == 0 or float(np.max(self.magnitudes)) <= 0.0)

    def magnitude_for(self, midi: int) -> float:
        idx = int(midi) - MIDI_LOW
        if 0 <= idx < self.magnitudes.shape[0]:
            return float(self.magnitudes[idx])
        return 0.0

    def top_peaks(self, count: int = 8) -> list[NotePeak]:
        """Top N notes by magnitude, suppressing immediate neighbours of picks.

        Notes below PEAK_THRESHOLD_DB relative to the loudest note are
        excluded so highlights stay musically meaningful on quiet windows.
        """
        count = max(1, int(count))
        if self.is_silent:
            return []
        order = np.argsort(self.magnitudes)[::-1]
        picked: list[NotePeak] = []
        picked_midis: list[int] = []
        for idx in order:
            if len(picked) >= count:
                break
            midi = int(self.midi_notes[int(idx)])
            db = float(self.magnitudes_db[int(idx)])
            if db < PEAK_THRESHOLD_DB:
                continue
            if any(abs(midi - chosen) <= 1 for chosen in picked_midis):
                continue
            picked_midis.append(midi)
            picked.append(
                NotePeak(
                    midi=midi,
                    name=midi_to_name(midi),
                    freq_hz=midi_to_freq(midi),
                    magnitude=float(self.magnitudes[int(idx)]),
                    db_below_max=db,
                )
            )
        return picked


def _to_mono(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr.mean(axis=1).astype(np.float32) if arr.shape[1] else arr[:, 0]
    raise ValueError(f"Expected 1D or 2D audio buffer, got shape {arr.shape}")


def _note_magnitudes(segment: np.ndarray, sample_rate: int) -> np.ndarray:
    """Raw (unnormalized) summed FFT magnitude per piano semitone."""
    notes = tuple(range(MIDI_LOW, MIDI_HIGH + 1))
    mags = np.zeros(len(notes), dtype=np.float64)
    seg = np.asarray(segment, dtype=np.float64)
    if seg.size == 0 or sample_rate <= 0:
        return mags

    windowed = seg * np.hanning(seg.size)
    fft_size = 1 << int(math.ceil(math.log2(max(8192, seg.size * 4))))
    spectrum = np.abs(np.fft.rfft(windowed, n=fft_size))
    freqs = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)

    for idx, midi in enumerate(notes):
        center = midi_to_freq(midi)
        lo = center * (2.0 ** (-1.0 / 24.0))
        hi = center * (2.0 ** (1.0 / 24.0))
        start = int(np.searchsorted(freqs, lo))
        end = int(np.searchsorted(freqs, hi))
        if end > start:
            mags[idx] = float(spectrum[start:end].sum())
    return mags


def _spectrum_from_raw(raw: np.ndarray) -> NoteSpectrum:
    notes = tuple(range(MIDI_LOW, MIDI_HIGH + 1))
    peak = float(np.max(raw)) if raw.size else 0.0
    if peak <= 0.0:
        zeros = np.zeros(len(notes), dtype=np.float32)
        return NoteSpectrum(notes, zeros, np.full(len(notes), -80.0, dtype=np.float32))
    normalized = (raw / peak).astype(np.float32)
    db = np.clip(20.0 * np.log10(np.maximum(normalized, 1e-6)), -80.0, 0.0).astype(np.float32)
    return NoteSpectrum(notes, normalized, db)


def analyze_window(
    audio: np.ndarray,
    sample_rate: int,
    center_sec: float,
    window_sec: float = 1.0,
) -> NoteSpectrum:
    """Spectrum of the window of ``window_sec`` centered on ``center_sec``.

    The window is clamped/shifted to stay inside the buffer, so analysis at
    the very start or end of a song still uses the full window length.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    mono = _to_mono(audio)
    notes = tuple(range(MIDI_LOW, MIDI_HIGH + 1))
    if mono.size == 0:
        return _spectrum_from_raw(np.zeros(len(notes), dtype=np.float64))

    window_sec = max(0.05, float(window_sec)) if math.isfinite(window_sec) else 1.0
    window_len = max(1, min(mono.size, int(round(window_sec * sample_rate))))
    center = int(round(center_sec * sample_rate)) if math.isfinite(center_sec) else 0
    start = center - window_len // 2
    start = max(0, min(start, mono.size - window_len))
    segment = mono[start : start + window_len]
    return _spectrum_from_raw(_note_magnitudes(segment, sample_rate))


def analyze_range(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    window_sec: float = 1.0,
) -> NoteSpectrum:
    """Average spectrum across ``[start_sec, end_sec]`` (e.g. the A/B loop).

    Windows advance by half their length across the range and their raw
    per-note magnitudes are averaged before normalization, which surfaces
    sustained notes/chords over the whole selection.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    mono = _to_mono(audio)
    notes = tuple(range(MIDI_LOW, MIDI_HIGH + 1))
    if mono.size == 0:
        return _spectrum_from_raw(np.zeros(len(notes), dtype=np.float64))

    lo_sec, hi_sec = sorted((float(start_sec), float(end_sec)))
    start_sample = max(0, int(math.floor(lo_sec * sample_rate))) if math.isfinite(lo_sec) else 0
    end_sample = min(mono.size, int(math.ceil(hi_sec * sample_rate))) if math.isfinite(hi_sec) else mono.size
    if end_sample <= start_sample:
        return analyze_window(mono, sample_rate, start_sample / sample_rate, window_sec)

    window_sec = max(0.05, float(window_sec)) if math.isfinite(window_sec) else 1.0
    window_len = max(1, int(round(window_sec * sample_rate)))
    hop = max(1, window_len // 2)

    starts: list[int] = []
    pos = start_sample
    while pos < end_sample:
        starts.append(pos)
        pos += hop
    if not starts:
        starts = [start_sample]

    total = np.zeros(len(notes), dtype=np.float64)
    for win_start in starts:
        segment = mono[win_start : min(end_sample, win_start + window_len)]
        if segment.size:
            total += _note_magnitudes(segment, sample_rate)
    total /= len(starts)
    return _spectrum_from_raw(total)
