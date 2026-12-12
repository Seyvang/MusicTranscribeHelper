"""Stage 3 EQ isolation: Bass/Mid/Treble split, presets, and async coordinator.

The split uses zero-phase FFT masks whose weights sum to 1 at every bin, so
Bass + Mid + Treble reconstructs the original exactly at flat gains. This
needs only NumPy (no scipy/librosa install required) and the phase of the
original signal is preserved in every band.

Note the bands are frequency ranges, not instrument stems: sounds whose
energy falls in the same range (e.g. a vocal fundamental in the mids) stay
mixed together. True per-instrument separation would need ML stems.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal

BAND_NAMES: tuple[str, str, str] = ("Bass", "Mid", "Treble")
MIN_GAIN_DB = -24.0
MAX_GAIN_DB = 12.0
MIN_CROSSOVER_HZ = 20.0
MAX_CROSSOVER_HZ = 20000.0
TRANSITION_OCTAVES = 0.5


def db_to_linear(db: float) -> float:
    """Convert decibels to a linear amplitude multiplier."""
    return float(10.0 ** (float(db) / 20.0))


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(min(hi, max(lo, value)))


@dataclass(frozen=True)
class EqSettings:
    """Complete 3-band EQ state: crossovers, per-band gains, mute/solo flags."""

    low_crossover_hz: float = 250.0
    high_crossover_hz: float = 4000.0
    gains_db: tuple[float, float, float] = (0.0, 0.0, 0.0)
    muted: tuple[bool, bool, bool] = (False, False, False)
    solo: tuple[bool, bool, bool] = (False, False, False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "low_crossover_hz", _clamp(float(self.low_crossover_hz), MIN_CROSSOVER_HZ, MAX_CROSSOVER_HZ)
        )
        object.__setattr__(
            self, "high_crossover_hz", _clamp(float(self.high_crossover_hz), MIN_CROSSOVER_HZ, MAX_CROSSOVER_HZ)
        )
        if self.low_crossover_hz >= self.high_crossover_hz:
            raise ValueError(
                f"Low crossover ({self.low_crossover_hz} Hz) must be below "
                f"high crossover ({self.high_crossover_hz} Hz)."
            )
        gains = tuple(_clamp(float(g), MIN_GAIN_DB, MAX_GAIN_DB) for g in self.gains_db)
        if len(gains) != 3:
            raise ValueError(f"gains_db must have 3 entries (Bass/Mid/Treble), got {gains}")
        object.__setattr__(self, "gains_db", gains)
        for field_name, values in (("muted", self.muted), ("solo", self.solo)):
            vals = tuple(bool(v) for v in values)
            if len(vals) != 3:
                raise ValueError(f"{field_name} must have 3 entries (Bass/Mid/Treble), got {vals}")
            object.__setattr__(self, field_name, vals)

    @property
    def is_flat(self) -> bool:
        """True when the EQ passes audio through unchanged (crossovers irrelevant)."""
        return (
            all(abs(g) < 1e-9 for g in self.gains_db)
            and not any(self.muted)
            and not any(self.solo)
        )

    def effective_linear_gains(self) -> tuple[float, float, float]:
        """Linear per-band gains after applying dB, mute, and solo rules."""
        any_solo = any(self.solo)
        gains: list[float] = []
        for idx in range(3):
            if self.muted[idx] or (any_solo and not self.solo[idx]):
                gains.append(0.0)
            else:
                gains.append(db_to_linear(self.gains_db[idx]))
        return tuple(gains)  # type: ignore[return-value]


DEFAULT_EQ_SETTINGS = EqSettings()


@dataclass(frozen=True)
class EqPreset:
    """A named EQ starting point: crossovers plus per-band gain/mute/solo."""

    name: str
    description: str
    settings: EqSettings


def _preset(
    name: str,
    description: str,
    gains_db: tuple[float, float, float] = (0.0, 0.0, 0.0),
    muted: tuple[bool, bool, bool] = (False, False, False),
    solo: tuple[bool, bool, bool] = (False, False, False),
    low: float = 250.0,
    high: float = 4000.0,
) -> EqPreset:
    return EqPreset(
        name=name,
        description=description,
        settings=EqSettings(
            low_crossover_hz=low,
            high_crossover_hz=high,
            gains_db=gains_db,
            muted=muted,
            solo=solo,
        ),
    )


EQ_PRESETS: tuple[EqPreset, ...] = (
    _preset("Flat", "Bypass — original mix, no isolation"),
    _preset("Isolate Bass", "Only lows below the crossover (kick, bass guitar)", muted=(False, True, True)),
    _preset("Isolate Mids", "Only mids (vocals, guitar, piano body)", muted=(True, False, True)),
    _preset("Isolate Treble", "Only highs above the crossover (hats, air, sibilance)", muted=(True, True, False)),
    _preset("Cut Bass", "Tame kick/sub thump by 12 dB, keep everything else", gains_db=(-12.0, 0.0, 0.0)),
    _preset("Cut Treble", "Soften harsh highs by 12 dB", gains_db=(0.0, 0.0, -12.0)),
    _preset("Bass Boost", "Reinforce lows by 6 dB", gains_db=(6.0, 0.0, 0.0)),
    _preset("Presence Boost", "Lift mids 3 dB and treble 6 dB for melody/clarity", gains_db=(0.0, 3.0, 6.0)),
    _preset("Vocal Focus", "Mids up 6 dB, bass and treble down 6 dB", gains_db=(-6.0, 6.0, -6.0)),
    _preset(
        "Piano - Left Hand",
        "Isolate low piano notes (below ~300 Hz crossover)",
        muted=(False, True, True),
        low=300.0,
    ),
    _preset(
        "Piano - Right Hand",
        "Isolate high piano notes (above ~300 Hz crossover)",
        muted=(True, False, False),
        low=300.0,
    ),
)

PRESET_BY_NAME: dict[str, EqPreset] = {preset.name: preset for preset in EQ_PRESETS}


def preset_by_name(name: str) -> EqPreset | None:
    """Return the preset with this exact name, or None."""
    return PRESET_BY_NAME.get(name)


def _smoothstep(log_freq: np.ndarray, lo: float, hi: float) -> np.ndarray:
    u = np.clip((log_freq - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def band_masks(
    freqs: np.ndarray,
    low_crossover_hz: float,
    high_crossover_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bass, mid, treble) FFT magnitude masks summing to 1 at every bin.

    Each crossover is a raised-cosine (smoothstep) transition
    ``TRANSITION_OCTAVES`` wide in log-frequency. A narrower transition
    suppresses bleed between bands (stronger perceived isolation) at the
    cost of slightly longer ringing near the crossover.
    """
    freqs = np.asarray(freqs, dtype=np.float64)
    masks = np.zeros((3, freqs.shape[0]), dtype=np.float64)
    positive = freqs > 0
    if np.any(positive):
        log_f = np.log2(freqs[positive])
        half = TRANSITION_OCTAVES / 2.0
        low_t = _smoothstep(log_f, math.log2(low_crossover_hz) - half, math.log2(low_crossover_hz) + half)
        high_t = _smoothstep(log_f, math.log2(high_crossover_hz) - half, math.log2(high_crossover_hz) + half)
        masks[0, positive] = 1.0 - low_t
        masks[1, positive] = np.clip(low_t - high_t, 0.0, None)
        masks[2, positive] = high_t
    masks[:, ~positive] = np.array([[1.0], [0.0], [0.0]])
    total = masks.sum(axis=0)
    total[total <= 0] = 1.0
    masks /= total
    return masks[0], masks[1], masks[2]


def _next_fast_len(n: int) -> int:
    """Smallest 5-smooth number >= n (fast pocketfft lengths; avoids huge prime factors)."""
    if n <= 1:
        return 1
    best = 1 << (n - 1).bit_length()
    p2 = 1
    while p2 < best:
        p3 = p2
        while p3 < best:
            p5 = p3
            while p5 < best:
                if p5 >= n:
                    best = p5
                p5 *= 5
            p3 *= 3
        p2 *= 2
    return best


def _normalized_audio(audio: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr, True
    if arr.ndim == 2 and arr.shape[1] > 0:
        return arr, False
    raise ValueError(f"Expected 1D or 2D audio buffer, got shape {arr.shape}")


def split_bands(
    audio: np.ndarray,
    sample_rate: int,
    low_crossover_hz: float,
    high_crossover_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split audio into (Bass, Mid, Treble) buffers of the same shape as input.

    The three bands sum back to the input (up to float32 round-off).
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    low = _clamp(float(low_crossover_hz), MIN_CROSSOVER_HZ, MAX_CROSSOVER_HZ)
    high = _clamp(float(high_crossover_hz), MIN_CROSSOVER_HZ, MAX_CROSSOVER_HZ)
    if low >= high:
        raise ValueError(f"Low crossover ({low} Hz) must be below high crossover ({high} Hz).")

    arr, mono = _normalized_audio(audio)
    if arr.shape[0] == 0:
        empty = np.ascontiguousarray(arr, dtype=np.float32)
        return empty, empty.copy(), empty.copy()

    # Pad to a 5-smooth length: song lengths often have large prime factors,
    # which make pocketfft orders of magnitude slower. Zero-padding keeps the
    # masks summing to 1, so reconstruction stays exact after truncation.
    fft_len = _next_fast_len(arr.shape[0])
    spectrum = np.fft.rfft(arr, n=fft_len, axis=0)
    freqs = np.fft.rfftfreq(fft_len, d=1.0 / sample_rate)
    masks = band_masks(freqs, low, high)

    bands: list[np.ndarray] = []
    for mask in masks:
        shaped = mask[:, None] if not mono else mask
        band = np.fft.irfft(spectrum * shaped, n=fft_len, axis=0)[: arr.shape[0]]
        bands.append(np.ascontiguousarray(band, dtype=np.float32))
    return bands[0], bands[1], bands[2]


def apply_eq(audio: np.ndarray, sample_rate: int, settings: EqSettings) -> np.ndarray:
    """Return audio after 3-band EQ (flat settings return an unchanged copy)."""
    arr, _mono = _normalized_audio(audio)
    if settings.is_flat:
        return np.ascontiguousarray(arr.copy(), dtype=np.float32)
    bass, mid, treble = split_bands(
        arr, sample_rate, settings.low_crossover_hz, settings.high_crossover_hz
    )
    gains = settings.effective_linear_gains()
    out = (
        bass * np.float32(gains[0])
        + mid * np.float32(gains[1])
        + treble * np.float32(gains[2])
    )
    return np.ascontiguousarray(out, dtype=np.float32)


class _EqSignals(QObject):
    finished = Signal(int, object, object, object, object)
    failed = Signal(int, object, str)


class _EqRunnable(QRunnable):
    def __init__(
        self,
        request_id: int,
        audio: np.ndarray,
        sample_rate: int,
        settings: EqSettings,
        signals: _EqSignals,
        is_stale: Callable[[int], bool],
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.audio = audio
        self.sample_rate = sample_rate
        self.settings = settings
        self.signals = signals
        self.is_stale = is_stale

    def run(self) -> None:
        if self.is_stale(self.request_id):
            return
        try:
            bands = split_bands(
                self.audio,
                self.sample_rate,
                self.settings.low_crossover_hz,
                self.settings.high_crossover_hz,
            )
            if not self.is_stale(self.request_id):
                self.signals.finished.emit(self.request_id, self.settings, bands[0], bands[1], bands[2])
        except Exception as exc:
            if not self.is_stale(self.request_id):
                self.signals.failed.emit(self.request_id, self.settings, str(exc))


class EqCoordinator(QObject):
    """Coordinates async band splits and discards superseded results.

    Mirrors StretchCoordinator: ``ready(settings, bass, mid, treble)`` fires
    on the GUI thread; flat settings resolve synchronously with the original
    buffer passed through for every band.
    """

    eq_started = Signal(object)
    eq_ready = Signal(object, object, object, object)
    eq_failed = Signal(object, str)

    def __init__(
        self,
        parent: QObject | None = None,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        if thread_pool is not None:
            self._pool = thread_pool
        else:
            self._pool = QThreadPool(self)
            self._pool.setMaxThreadCount(1)
        self._latest_request_id = 0
        self._worker_signals = _EqSignals(self)
        self._worker_signals.finished.connect(
            self._on_worker_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker_signals.failed.connect(
            self._on_worker_failed, Qt.ConnectionType.QueuedConnection
        )

    @property
    def latest_request_id(self) -> int:
        return self._latest_request_id

    def cancel_pending(self) -> None:
        """Invalidate any in-flight or queued split requests."""
        self._latest_request_id += 1

    def request_eq(
        self, audio: np.ndarray, sample_rate: int, settings: EqSettings
    ) -> int:
        """Schedule a band split; supersedes any older in-flight job."""
        self._latest_request_id += 1
        req_id = self._latest_request_id

        if settings.is_flat or np.asarray(audio).size == 0:
            original = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
            self.eq_ready.emit(settings, original, original, original)
            return req_id

        self.eq_started.emit(settings)
        runnable = _EqRunnable(
            request_id=req_id,
            audio=np.ascontiguousarray(np.asarray(audio, dtype=np.float32)),
            sample_rate=int(sample_rate),
            settings=settings,
            signals=self._worker_signals,
            is_stale=lambda rid: rid != self._latest_request_id,
        )
        self._pool.start(runnable)
        return req_id

    def _on_worker_finished(
        self, request_id: int, settings: object, bass: object, mid: object, treble: object
    ) -> None:
        if request_id != self._latest_request_id:
            return
        self.eq_ready.emit(settings, bass, mid, treble)

    def _on_worker_failed(self, request_id: int, settings: object, error_msg: str) -> None:
        if request_id != self._latest_request_id:
            return
        self.eq_failed.emit(settings, error_msg)

    def wait_for_done(self, msecs: int = 5000) -> bool:
        """Wait for queued split jobs to complete (useful in tests and teardown)."""
        return self._pool.waitForDone(msecs)
