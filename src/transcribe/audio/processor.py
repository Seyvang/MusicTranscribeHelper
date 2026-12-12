"""Background pitch-preserving time-stretching via pyrubberband."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable

import numpy as np
import pyrubberband as pyrb
from PySide6.QtCore import QObject, QRunnable, Qt, QThreadPool, Signal


class TimeStretchError(RuntimeError):
    """Raised when time-stretching fails or rubberband is unavailable."""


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


class _StretchSignals(QObject):
    finished = Signal(int, float, object)
    failed = Signal(int, float, str)


class _StretchRunnable(QRunnable):
    def __init__(
        self,
        request_id: int,
        audio: np.ndarray,
        sample_rate: int,
        speed: float,
        bin_dir: Path | None,
        signals: _StretchSignals,
        is_stale: Callable[[int], bool],
    ) -> None:
        super().__init__()
        self.request_id = request_id
        self.audio = audio
        self.sample_rate = sample_rate
        self.speed = speed
        self.bin_dir = bin_dir
        self.signals = signals
        self.is_stale = is_stale

    def run(self) -> None:
        if self.is_stale(self.request_id):
            return
        try:
            result = stretch_audio(
                self.audio,
                self.sample_rate,
                self.speed,
                bin_dir=self.bin_dir,
            )
            if not self.is_stale(self.request_id):
                self.signals.finished.emit(self.request_id, self.speed, result)
        except Exception as exc:
            if not self.is_stale(self.request_id):
                self.signals.failed.emit(self.request_id, self.speed, str(exc))


class StretchCoordinator(QObject):
    """Coordinates asynchronous time-stretch requests and discards superseded results."""

    stretch_started = Signal(float)
    stretch_ready = Signal(float, object)
    stretch_failed = Signal(float, str)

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
        self._worker_signals = _StretchSignals(self)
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
        """Invalidate any in-flight or queued stretch requests."""
        self._latest_request_id += 1

    def request_stretch(self, audio: np.ndarray, sample_rate: int, speed: float) -> int:
        """Schedule a time-stretch job; supersedes any older in-flight job."""
        self._latest_request_id += 1
        req_id = self._latest_request_id

        if abs(speed - 1.0) < 1e-6 or audio.size == 0:
            self.stretch_ready.emit(float(speed), audio)
            return req_id

        self.stretch_started.emit(float(speed))
        runnable = _StretchRunnable(
            request_id=req_id,
            audio=audio,
            sample_rate=sample_rate,
            speed=float(speed),
            bin_dir=self._bin_dir,
            signals=self._worker_signals,
            is_stale=lambda rid: rid != self._latest_request_id,
        )
        self._pool.start(runnable)
        return req_id

    def _on_worker_finished(self, request_id: int, speed: float, audio: object) -> None:
        if request_id != self._latest_request_id:
            return
        self.stretch_ready.emit(speed, audio)

    def _on_worker_failed(self, request_id: int, speed: float, error_msg: str) -> None:
        if request_id != self._latest_request_id:
            return
        self.stretch_failed.emit(speed, error_msg)

    def wait_for_done(self, msecs: int = 5000) -> bool:
        """Wait for queued stretch jobs to complete (useful in tests and teardown)."""
        return self._pool.waitForDone(msecs)
