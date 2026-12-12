"""Unit tests for Stage 3 EQ isolation (transcribe.audio.eq)."""

from __future__ import annotations

import numpy as np
import pytest

from transcribe.audio.eq import (
    EQ_PRESETS,
    EqCoordinator,
    EqSettings,
    apply_eq,
    band_masks,
    db_to_linear,
    preset_by_name,
    split_bands,
)

SR = 16000


def _tone(freq: float, seconds: float = 1.0, amp: float = 0.5) -> np.ndarray:
    t = np.arange(int(SR * seconds), dtype=np.float64) / SR
    mono = amp * np.sin(2.0 * np.pi * freq * t)
    return np.column_stack((mono, mono)).astype(np.float32)


def _rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(audio, dtype=np.float64) ** 2)))


def test_db_to_linear() -> None:
    assert db_to_linear(0.0) == pytest.approx(1.0)
    assert db_to_linear(20.0) == pytest.approx(10.0)
    assert db_to_linear(-6.0) == pytest.approx(0.5012, abs=1e-3)


def test_settings_validation_and_clamping() -> None:
    with pytest.raises(ValueError):
        EqSettings(low_crossover_hz=4000.0, high_crossover_hz=250.0)
    clamped = EqSettings(gains_db=(99.0, -99.0, 0.0))
    assert clamped.gains_db == (12.0, -24.0, 0.0)
    assert EqSettings().is_flat
    assert not EqSettings(gains_db=(0.0, 0.0, -12.0)).is_flat
    with pytest.raises(ValueError):
        EqSettings(gains_db=(0.0, 0.0))


def test_effective_gains_mute_solo() -> None:
    assert EqSettings().effective_linear_gains() == (1.0, 1.0, 1.0)
    muted_mid = EqSettings(muted=(False, True, False))
    assert muted_mid.effective_linear_gains() == (1.0, 0.0, 1.0)
    solo_bass = EqSettings(gains_db=(6.0, 0.0, 0.0), solo=(True, False, False))
    gains = solo_bass.effective_linear_gains()
    assert gains[0] == pytest.approx(db_to_linear(6.0))
    assert gains[1:] == (0.0, 0.0)


def test_band_masks_sum_to_one() -> None:
    freqs = np.fft.rfftfreq(4096, d=1.0 / SR)
    bass, mid, treble = band_masks(freqs, 250.0, 4000.0)
    np.testing.assert_allclose(bass + mid + treble, 1.0)
    assert bass[0] == pytest.approx(1.0)
    assert mid[freqs > 1000][0] > 0.9 if np.any(freqs > 1000) else False
    assert treble[-1] == pytest.approx(1.0)


def test_band_masks_transition_is_sharp() -> None:
    freqs = np.array([177.0, 250.0, 353.0, 1000.0])
    bass, mid, _treble = band_masks(freqs, 250.0, 4000.0)
    idx = {float(f): i for i, f in enumerate(freqs)}
    # At the crossover the bands split evenly...
    assert bass[idx[250.0]] == pytest.approx(0.5)
    # ...half an octave below it the bass band owns the signal outright,
    # and half an octave above the mid band does (minimal bleed).
    assert bass[idx[177.0]] > 0.99
    assert bass[idx[353.0]] < 0.01
    assert mid[idx[353.0]] > 0.99


def test_split_reconstructs_original() -> None:
    audio = (_tone(100.0) + _tone(1000.0) + _tone(6000.0) * 0.5).astype(np.float32)
    bass, mid, treble = split_bands(audio, SR, 250.0, 4000.0)
    np.testing.assert_allclose(bass + mid + treble, audio, atol=1e-5)
    assert bass.dtype == np.float32 and bass.shape == audio.shape


def test_split_routes_tones_to_bands() -> None:
    bass, mid, treble = split_bands(_tone(100.0), SR, 250.0, 4000.0)
    assert _rms(bass) > 0.30
    assert _rms(mid) < 0.01
    assert _rms(treble) < 0.01

    bass, mid, treble = split_bands(_tone(6000.0), SR, 250.0, 4000.0)
    assert _rms(treble) > 0.30
    assert _rms(bass) < 0.01

    bass, mid, treble = split_bands(_tone(1000.0), SR, 250.0, 4000.0)
    assert _rms(mid) > 0.30


def test_apply_eq_cut_bass_attenuates_low_tone() -> None:
    original = _rms(_tone(100.0))
    cut = apply_eq(_tone(100.0), SR, EqSettings(gains_db=(-12.0, 0.0, 0.0)))
    assert _rms(cut) == pytest.approx(original * db_to_linear(-12.0), rel=0.05)


def test_apply_eq_flat_returns_copy() -> None:
    audio = _tone(440.0)
    out = apply_eq(audio, SR, EqSettings())
    np.testing.assert_allclose(out, audio)
    assert out is not audio


def test_presets_cover_isolation_and_taming() -> None:
    names = {preset.name for preset in EQ_PRESETS}
    assert {"Flat", "Isolate Bass", "Isolate Mids", "Isolate Treble", "Cut Bass", "Cut Treble"} <= names

    isolate_bass = preset_by_name("Isolate Bass")
    assert isolate_bass is not None
    assert isolate_bass.settings.muted == (False, True, True)

    mix = (_tone(100.0) + _tone(1000.0)).astype(np.float32)
    out = apply_eq(mix, SR, isolate_bass.settings)
    expected = split_bands(mix, SR, 250.0, 4000.0)[0]
    np.testing.assert_allclose(out, expected, atol=1e-5)

    assert preset_by_name("No Such Preset") is None


def test_split_validation_and_empty() -> None:
    with pytest.raises(ValueError):
        split_bands(_tone(440.0), SR, 4000.0, 250.0)
    empty = np.zeros((0, 2), dtype=np.float32)
    bands = split_bands(empty, SR, 250.0, 4000.0)
    assert all(band.shape == (0, 2) for band in bands)


def test_eq_coordinator_flat_resolves_synchronously(qtbot) -> None:
    coord = EqCoordinator()
    ready: list[tuple] = []
    coord.eq_ready.connect(lambda s, b, m, t: ready.append((s, b, m, t)))
    audio = _tone(440.0, seconds=0.1)
    coord.request_eq(audio, SR, EqSettings())
    assert len(ready) == 1
    np.testing.assert_allclose(ready[0][1], audio)
    coord.wait_for_done(1000)


def test_eq_coordinator_splits_in_background(qtbot) -> None:
    coord = EqCoordinator()
    ready: list[tuple] = []
    coord.eq_ready.connect(lambda s, b, m, t: ready.append((s, b, m, t)))
    audio = _tone(100.0, seconds=0.25)
    coord.request_eq(audio, SR, EqSettings(gains_db=(-12.0, 0.0, 0.0)))
    qtbot.waitUntil(lambda: len(ready) == 1, timeout=5000)
    _settings, bass, _mid, _treble = ready[0]
    assert _rms(bass) > 0.30
    coord.wait_for_done(1000)
