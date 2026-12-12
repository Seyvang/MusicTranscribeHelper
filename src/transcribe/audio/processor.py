"""Background pitch-preserving time-stretching and pitch-shifting via pyrubberband."""

from __future__ import annotations

import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pyrubberband as pyrb
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal


class TimeStretchError(RuntimeError):
    """Raised when time-stretching fails or rubberband is unavailable."""


class PitchShiftError(RuntimeError):
    """Raised when pitch-shifting fails or rubberband is unavailable."""


MIN_PITCH_SEMITONES = -12
MAX_PITCH_SEMITONES = 12
MIN_PITCH_CENTS = -100.0
MAX_PITCH_CENTS = 100.0


@dataclass(frozen=True, slots=True)
class PitchSettings:
    """Pitch-shift amount: whole semitones (±12) plus a fine-tune cents offset (±100)."""

    semitones: int = 0
    cents: float = 0.0

    def __post_init__(self) -> None:
        semis = int(round(float(self.semitones))) if math.isfinite(float(self.semitones)) else 0
        object.__setattr__(
            self, "semitones", min(MAX_PITCH_SEMITONES, max(MIN_PITCH_SEMITONES, semis))
        )
        cents = float(self.cents) if math.isfinite(float(self.cents)) else 0.0
        object.__setattr__(self, "cents", min(MAX_PITCH_CENTS, max(MIN_PITCH_CENTS, cents)))

    @property
    def total_semitones(self) -> float:
        """Combined shift in semitones (semitones + cents/100) for pyrubberband."""
        return self.semitones + self.cents / 100.0

    @property
    def is_zero(self) -> bool:
        """True when no shift is applied (audio passes through unchanged)."""
        return abs(self.total_semitones) < 1e-9

    @property
    def description(self) -> str:
        """Human-readable shift, e.g. ``+2 st +30 cents`` or ``original pitch``."""
        if self.is_zero:
            return "original pitch"
        text = f"{self.semitones:+d} st"
        if abs(self.cents) >= 0.5:
            text += f" {self.cents:+.0f} cents"
        return text


def default_bin_dir() -> Path:
    """Return the repository-local bin/ directory path."""
    return Path(__file__).resolve().parents[3] / "bin"


def find_rubberband_executable(bin_dir: Path | None = None) -> Path | None:
    """Locate the rubberband CLI binary in local bin/ or on PATH."""
    local_dir = bin_dir if bin_dir is not None else default_bin_dir()
    if local_dir.is_dir():
        for name in ("rubberband.exe", "rubberband"):
            candidate = local_dir / name
            if candidate.is_file():
                return candidate

    found = shutil.which("rubberband")
    return Path(found) if found else None


def ensure_rubberband_on_path(bin_dir: Path | None = None) -> Path | None:
    """Prepend local bin/ to PATH if it contains rubberband, returning its path if found."""
    local_dir = bin_dir if bin_dir is not None else default_bin_dir()
    if local_dir.is_dir():
        for name in ("rubberband.exe", "rubberband"):
            candidate = local_dir / name
            if candidate.is_file():
                current_path = os.environ.get("PATH", "")
                dir_str = str(local_dir)
                path_parts = current_path.split(os.pathsep) if current_path else []
                if dir_str not in path_parts:
                    os.environ["PATH"] = (
                        f"{dir_str}{os.pathsep}{current_path}" if current_path else dir_str
                    )
                return candidate

    found = shutil.which("rubberband")
    return Path(found) if found else None


def stretch_audio(
    audio: np.ndarray,
    sample_rate: int,
    speed: float,
    bin_dir: Path | None = None,
) -> np.ndarray:
    """Time-stretch audio without altering pitch. Returns unstretched buffer at 1.0x."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if speed <= 0:
        raise ValueError(f"speed must be positive, got {speed}")

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or abs(speed - 1.0) < 1e-6:
        return arr

    if ensure_rubberband_on_path(bin_dir) is None:
        raise TimeStretchError(
            "Rubber Band CLI ('rubberband') was not found on PATH or in bin/. "
            "Place rubberband.exe in bin/ or install rubberband-cli to use non-1.0x speeds."
        )

    try:
        stretched = pyrb.time_stretch(arr, sample_rate, rate=float(speed))
    except Exception as exc:
        raise TimeStretchError(f"pyrubberband time_stretch failed: {exc}") from exc

    out = np.asarray(stretched, dtype=np.float32)
    if arr.ndim == 2 and out.ndim == 1:
        out = np.column_stack((out, out))
    return np.ascontiguousarray(out, dtype=np.float32)


def pitch_shift_audio(
    audio: np.ndarray,
    sample_rate: int,
    settings: PitchSettings,
    bin_dir: Path | None = None,
) -> np.ndarray:
    """Pitch-shift audio (duration preserved) by ``settings`` at A4 = 440 Hz tuning.

    Zero settings (and empty audio) return the input buffer unchanged without
    invoking rubberband, mirroring ``stretch_audio`` at 1.0x.
    """
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if not isinstance(settings, PitchSettings):
        settings = PitchSettings(semitones=int(settings))  # type: ignore[arg-type]

    arr = np.asarray(audio, dtype=np.float32)
    if arr.size == 0 or settings.is_zero:
        return arr

    if ensure_rubberband_on_path(bin_dir) is None:
        raise PitchShiftError(
            "Rubber Band CLI ('rubberband') was not found on PATH or in bin/. "
            "Place rubberband.exe in bin/ or install rubberband-cli to use pitch shifting."
        )

    try:
        shifted = pyrb.pitch_shift(arr, sample_rate, float(settings.total_semitones))
    except Exception as exc:
        raise PitchShiftError(f"pyrubberband pitch_shift failed: {exc}") from exc

    out = np.asarray(shifted, dtype=np.float32)
    if arr.ndim == 2 and out.ndim == 1:
        out = np.column_stack((out, out))
    return np.ascontiguousarray(out, dtype=np.float32)


def _speed_key(speed: float) -> float:
    return round(float(speed), 4)


class _StretchSignals(QObject):
    finished = Signal(int, int, float, object)
    failed = Signal(int, int, float, str)


class _StretchRunnable(QRunnable):
    def __init__(
        self,
        request_id: int,
        generation: int,
        audio: np.ndarray,
        sample_rate: int,
        speed: float,
        bin_dir: Path | None,
        signals: _StretchSignals,
        is_stale: Callable[[int, int], bool],
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.generation = generation
        self.audio = audio
        self.sample_rate = sample_rate
        self.speed = speed
        self.bin_dir = bin_dir
        self.signals = signals
        self.is_stale = is_stale

    def run(self) -> None:
        if self.is_stale(self.request_id, self.generation):
            return
        try:
            result = stretch_audio(
                self.audio,
                self.sample_rate,
                self.speed,
                bin_dir=self.bin_dir,
            )
            if not self.is_stale(self.request_id, self.generation):
                self.signals.finished.emit(
                    self.request_id, self.generation, self.speed, result
                )
        except Exception as exc:
            if not self.is_stale(self.request_id, self.generation):
                self.signals.failed.emit(
                    self.request_id, self.generation, self.speed, str(exc)
                )


class _PrecompileSignals(QObject):
    item_finished = Signal(int, float, object)
    item_failed = Signal(int, float, str)
    finished = Signal(int)


class _PrecompileRunnable(QRunnable):
    def __init__(
        self,
        generation: int,
        audio: np.ndarray,
        sample_rate: int,
        speeds: list[float],
        bin_dir: Path | None,
        signals: _PrecompileSignals,
        is_stale: Callable[[int], bool],
    ) -> None:
        super().__init__()
        self.generation = generation
        self.audio = audio
        self.sample_rate = sample_rate
        self.speeds = speeds
        self.bin_dir = bin_dir
        self.signals = signals
        self.is_stale = is_stale

    def run(self) -> None:
        for speed in self.speeds:
            if self.is_stale(self.generation):
                return
            try:
                result = stretch_audio(
                    self.audio,
                    self.sample_rate,
                    speed,
                    bin_dir=self.bin_dir,
                )
            except Exception as exc:
                if not self.is_stale(self.generation):
                    self.signals.item_failed.emit(self.generation, speed, str(exc))
                continue
            if not self.is_stale(self.generation):
                self.signals.item_finished.emit(self.generation, speed, result)
        if not self.is_stale(self.generation):
            self.signals.finished.emit(self.generation)


class StretchCoordinator(QObject):
    """Coordinates asynchronous time-stretching with a per-source speed cache.

    Results are cached by speed for the current source buffer (identified by
    object identity plus sample rate). A new source buffer clears the cache,
    so stale stretches from a previous song or EQ mix are never reused.
    ``request_stretch`` serves cache hits synchronously; other speeds are
    stretched in the background and cached on completion, even when a newer
    speed request has superseded them. ``request_precompile`` stretches a
    batch of speeds (used at load time) with the same caching.
    """

    stretch_started = Signal(float)
    stretch_ready = Signal(float, object)
    stretch_failed = Signal(float, str)
    precompile_started = Signal(object)
    precompile_ready = Signal(float, object)
    precompile_failed = Signal(float, str)
    precompile_finished = Signal()

    def __init__(
        self,
        parent: QObject | None = None,
        bin_dir: Path | None = None,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self._bin_dir = bin_dir
        if thread_pool is not None:
            self._pool = thread_pool
        else:
            self._pool = QThreadPool(self)
            self._pool.setMaxThreadCount(2)
        self._latest_request_id = 0
        self._source_generation = 0
        self._source_audio: np.ndarray | None = None
        self._source_sample_rate = 0
        self._cache: dict[float, np.ndarray] = {}
        self._inflight: dict[float, object] = {}
        self._desired_speed: float | None = None
        self._worker_signals = _StretchSignals(self)
        self._worker_signals.finished.connect(
            self._on_worker_finished, Qt.ConnectionType.QueuedConnection
        )
        self._worker_signals.failed.connect(
            self._on_worker_failed, Qt.ConnectionType.QueuedConnection
        )
        self._precompile_signals = _PrecompileSignals(self)
        self._precompile_signals.item_finished.connect(
            self._on_precompile_item_finished, Qt.ConnectionType.QueuedConnection
        )
        self._precompile_signals.item_failed.connect(
            self._on_precompile_item_failed, Qt.ConnectionType.QueuedConnection
        )
        self._precompile_signals.finished.connect(
            self._on_precompile_finished, Qt.ConnectionType.QueuedConnection
        )

    @property
    def latest_request_id(self) -> int:
        return self._latest_request_id

    @property
    def cached_speeds(self) -> tuple[float, ...]:
        """Speeds whose stretched buffers are currently cached for the source."""
        return tuple(sorted(self._cache))

    def has_cached(self, speed: float) -> bool:
        return _speed_key(speed) in self._cache

    def cached_audio(self, speed: float) -> np.ndarray | None:
        """Return the cached stretched buffer for speed, or None."""
        return self._cache.get(_speed_key(speed))

    def clear_cache(self) -> None:
        """Drop every cached buffer and invalidate in-flight results."""
        self._cache.clear()
        self._inflight.clear()
        self._desired_speed = None
        self._source_audio = None
        self._source_sample_rate = 0
        self._source_generation += 1
        self._latest_request_id += 1

    def cancel_pending(self) -> None:
        """Invalidate any in-flight or queued stretch/precompile requests."""
        self._latest_request_id += 1
        self._source_generation += 1
        self._inflight.clear()
        self._desired_speed = None

    def _adopt_source(self, audio: np.ndarray, sample_rate: int) -> None:
        if audio is self._source_audio and sample_rate == self._source_sample_rate:
            return
        self._source_audio = audio
        self._source_sample_rate = int(sample_rate)
        self._source_generation += 1
        self._cache.clear()
        self._inflight.clear()
        self._desired_speed = None

    def _is_stale_generation(self, generation: int) -> bool:
        return generation != self._source_generation

    def request_stretch(self, audio: np.ndarray, sample_rate: int, speed: float) -> int:
        """Stretch audio to speed, serving cached buffers synchronously.

        Supersedes any older desired speed; superseded results are still
        cached for the current source but not emitted as ready.
        """
        key = _speed_key(speed)
        self._adopt_source(audio, int(sample_rate))
        self._latest_request_id += 1
        req_id = self._latest_request_id
        self._desired_speed = key

        if abs(key - 1.0) < 1e-6 or np.asarray(audio).size == 0:
            self._cache[key] = audio
            self._desired_speed = None
            self.stretch_ready.emit(key, audio)
            return req_id

        cached = self._cache.get(key)
        if cached is not None:
            self._desired_speed = None
            self.stretch_ready.emit(key, cached)
            return req_id

        if key in self._inflight:
            self.stretch_started.emit(key)
            return req_id

        self.stretch_started.emit(key)
        self._inflight[key] = req_id
        runnable = _StretchRunnable(
            request_id=req_id,
            generation=self._source_generation,
            audio=audio,
            sample_rate=int(sample_rate),
            speed=key,
            bin_dir=self._bin_dir,
            signals=self._worker_signals,
            is_stale=lambda _rid, gen: gen != self._source_generation,
        )
        self._pool.start(runnable)
        return req_id

    def request_precompile(
        self, audio: np.ndarray, sample_rate: int, speeds: tuple[float, ...]
    ) -> int:
        """Stretch the given speeds in the background, caching each result.

        1.0x (and empty audio) resolves synchronously to the source buffer;
        speeds already cached or in flight are skipped.
        """
        self._adopt_source(audio, int(sample_rate))
        generation = self._source_generation
        is_empty = np.asarray(audio).size == 0

        pending: list[float] = []
        for raw_speed in speeds:
            key = _speed_key(raw_speed)
            if key in self._cache or key in pending:
                continue
            if abs(key - 1.0) < 1e-6 or is_empty:
                self._cache[key] = audio
                continue
            if key in self._inflight:
                continue
            pending.append(key)

        if not pending:
            self.precompile_finished.emit()
            return generation

        for key in pending:
            self._inflight[key] = ("precompile", generation)
        self.precompile_started.emit(tuple(pending))
        runnable = _PrecompileRunnable(
            generation=generation,
            audio=audio,
            sample_rate=int(sample_rate),
            speeds=pending,
            bin_dir=self._bin_dir,
            signals=self._precompile_signals,
            is_stale=lambda gen: gen != self._source_generation,
        )
        self._pool.start(runnable)
        return generation

    def _emit_ready_if_desired(self, key: float, audio: object) -> None:
        if self._desired_speed is not None and _speed_key(self._desired_speed) == key:
            self._desired_speed = None
            self.stretch_ready.emit(key, audio)

    def _emit_failed_if_desired(self, key: float, error_msg: str) -> None:
        if self._desired_speed is not None and _speed_key(self._desired_speed) == key:
            self._desired_speed = None
            self.stretch_failed.emit(key, error_msg)

    def _on_worker_finished(
        self, _request_id: int, generation: int, speed: float, audio: object
    ) -> None:
        if generation != self._source_generation:
            return
        key = _speed_key(speed)
        self._cache[key] = audio  # type: ignore[assignment]
        self._inflight.pop(key, None)
        self._emit_ready_if_desired(key, audio)

    def _on_worker_failed(
        self, _request_id: int, generation: int, speed: float, error_msg: str
    ) -> None:
        if generation != self._source_generation:
            return
        key = _speed_key(speed)
        self._inflight.pop(key, None)
        self._emit_failed_if_desired(key, error_msg)

    def _on_precompile_item_finished(
        self, generation: int, speed: float, audio: object
    ) -> None:
        if generation != self._source_generation:
            return
        key = _speed_key(speed)
        self._cache[key] = audio  # type: ignore[assignment]
        self._inflight.pop(key, None)
        self.precompile_ready.emit(key, audio)
        self._emit_ready_if_desired(key, audio)

    def _on_precompile_item_failed(
        self, generation: int, speed: float, error_msg: str
    ) -> None:
        if generation != self._source_generation:
            return
        key = _speed_key(speed)
        self._inflight.pop(key, None)
        self.precompile_failed.emit(key, error_msg)
        if self._desired_speed is not None and _speed_key(self._desired_speed) == key:
            source = self._source_audio
            sample_rate = self._source_sample_rate
            self._desired_speed = None
            if source is not None and sample_rate > 0:
                self.request_stretch(source, sample_rate, key)
            else:
                self.stretch_failed.emit(key, error_msg)

    def _on_precompile_finished(self, generation: int) -> None:
        if generation != self._source_generation:
            return
        self.precompile_finished.emit()

    def wait_for_done(self, msecs: int = 5000) -> bool:
        """Wait for queued stretch jobs to complete (useful in tests and teardown)."""
        return self._pool.waitForDone(msecs)


class _PitchSignals(QObject):
    finished = Signal(int, object, object)
    failed = Signal(int, object, str)


class _PitchRunnable(QRunnable):
    def __init__(
        self,
        request_id: int,
        audio: np.ndarray,
        sample_rate: int,
        settings: PitchSettings,
        bin_dir: Path | None,
        signals: _PitchSignals,
        is_stale: Callable[[int], bool],
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.audio = audio
        self.sample_rate = sample_rate
        self.settings = settings
        self.bin_dir = bin_dir
        self.signals = signals
        self.is_stale = is_stale

    def run(self) -> None:
        if self.is_stale(self.request_id):
            return
        try:
            result = pitch_shift_audio(
                self.audio,
                self.sample_rate,
                self.settings,
                bin_dir=self.bin_dir,
            )
            if not self.is_stale(self.request_id):
                self.signals.finished.emit(self.request_id, self.settings, result)
        except Exception as exc:
            if not self.is_stale(self.request_id):
                self.signals.failed.emit(self.request_id, self.settings, str(exc))


class PitchCoordinator(QObject):
    """Coordinates async pitch-shifting, discarding superseded results.

    Mirrors ``EqCoordinator``: ``ready(settings, audio)`` fires on the GUI
    thread; zero settings (or empty audio) resolve synchronously with the
    input buffer passed through, so the common no-shift path never touches
    rubberband. The shifted buffer feeds the StretchCoordinator, whose
    per-source cache invalidates automatically when the pitch changes.
    """

    pitch_started = Signal(object)
    pitch_ready = Signal(object, object)
    pitch_failed = Signal(object, str)

    def __init__(
        self,
        parent: QObject | None = None,
        bin_dir: Path | None = None,
        thread_pool: QThreadPool | None = None,
    ) -> None:
        super().__init__(parent)
        self._bin_dir = bin_dir
        if thread_pool is not None:
            self._pool = thread_pool
        else:
            self._pool = QThreadPool(self)
            self._pool.setMaxThreadCount(1)
        self._latest_request_id = 0
        self._worker_signals = _PitchSignals(self)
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
        """Invalidate any in-flight or queued pitch-shift requests."""
        self._latest_request_id += 1

    def request_pitch(
        self, audio: np.ndarray, sample_rate: int, settings: PitchSettings
    ) -> int:
        """Schedule a pitch shift; supersedes any older in-flight job."""
        if not isinstance(settings, PitchSettings):
            settings = PitchSettings(semitones=int(settings))  # type: ignore[arg-type]
        self._latest_request_id += 1
        req_id = self._latest_request_id

        if settings.is_zero or np.asarray(audio).size == 0:
            original = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
            self.pitch_ready.emit(settings, original)
            return req_id

        self.pitch_started.emit(settings)
        runnable = _PitchRunnable(
            request_id=req_id,
            audio=np.ascontiguousarray(np.asarray(audio, dtype=np.float32)),
            sample_rate=int(sample_rate),
            settings=settings,
            bin_dir=self._bin_dir,
            signals=self._worker_signals,
            is_stale=lambda rid: rid != self._latest_request_id,
        )
        self._pool.start(runnable)
        return req_id

    def _on_worker_finished(self, request_id: int, settings: object, audio: object) -> None:
        if request_id != self._latest_request_id:
            return
        self.pitch_ready.emit(settings, audio)

    def _on_worker_failed(self, request_id: int, settings: object, error_msg: str) -> None:
        if request_id != self._latest_request_id:
            return
        self.pitch_failed.emit(settings, error_msg)

    def wait_for_done(self, msecs: int = 5000) -> bool:
        """Wait for queued pitch jobs to complete (useful in tests and teardown)."""
        return self._pool.waitForDone(msecs)
