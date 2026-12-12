"""Sample-accurate audio playback engine backed by sounddevice.OutputStream."""

from __future__ import annotations

import threading
from typing import Any, Callable

import numpy as np
import sounddevice as sd

from transcribe.state import (
    DEFAULT_SPEED,
    active_sample_to_song_time,
    song_time_to_active_sample,
)

StreamFactory = Callable[..., Any]
_UNSET = object()


class AudioEngine:
    """Callback-driven audio playback engine with zero-gap sample-accurate A/B looping."""

    def __init__(
        self,
        blocksize: int = 1024,
        stream_factory: StreamFactory | None = None,
        on_playback_ended: Callable[[], None] | None = None,
    ) -> None:
        # _lock guards audio buffer, cursor, and loop state shared with the audio callback.
        # _stream_lock serializes stream lifecycle operations and must NEVER be acquired by the callback.
        self._lock = threading.RLock()
        self._stream_lock = threading.RLock()
        self._blocksize = int(blocksize)
        self._stream_factory: StreamFactory = stream_factory or sd.OutputStream
        self._on_playback_ended = on_playback_ended

        self._active_audio: np.ndarray = np.zeros((0, 2), dtype=np.float32)
        self._sample_rate: int = 44100
        self._speed: float = DEFAULT_SPEED
        self._duration_sec: float = 0.0

        self._frame_cursor: int = 0
        self._is_playing: bool = False
        self._loop_enabled: bool = False
        self._loop_start_sec: float | None = None
        self._loop_end_sec: float | None = None
        self._loop_start_sample: int = 0
        self._loop_end_sample: int = 0

        self._stream: Any = None
        self._stream_sample_rate: int = 0
        self._stream_channels: int = 0

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._is_playing

    @property
    def frame_cursor(self) -> int:
        with self._lock:
            return self._frame_cursor

    @property
    def speed(self) -> float:
        with self._lock:
            return self._speed

    @property
    def sample_rate(self) -> int:
        with self._lock:
            return self._sample_rate

    @property
    def loop_sample_bounds(self) -> tuple[int, int]:
        with self._lock:
            return (self._loop_start_sample, self._loop_end_sample)

    @staticmethod
    def _normalize_buffer(audio: np.ndarray) -> np.ndarray:
        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.ndim != 2 or arr.shape[1] == 0:
            raise ValueError(f"Expected 2D audio buffer, got shape {arr.shape}")
        if arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.shape[1] > 2:
            arr = np.column_stack((arr[:, 0::2].mean(axis=1), arr[:, 1::2].mean(axis=1)))
        return np.ascontiguousarray(arr, dtype=np.float32)

    def load_buffer(
        self,
        audio: np.ndarray,
        sample_rate: int,
        duration_sec: float | None = None,
    ) -> None:
        """Load a new base buffer at 1.0x speed, resetting cursor to 0."""
        arr = self._normalize_buffer(audio)
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")

        needs_reopen = False
        with self._lock:
            self._is_playing = False
            self._active_audio = arr
            self._sample_rate = int(sample_rate)
            self._speed = DEFAULT_SPEED
            self._duration_sec = (
                float(duration_sec)
                if duration_sec is not None
                else float(arr.shape[0] / sample_rate)
            )
            self._frame_cursor = 0
            self._loop_enabled = False
            self._loop_start_sec = None
            self._loop_end_sec = None
            self._loop_start_sample = 0
            self._loop_end_sample = arr.shape[0]

        with self._stream_lock:
            if (
                self._stream is not None
                and (
                    self._stream_sample_rate != self._sample_rate
                    or self._stream_channels != arr.shape[1]
                )
            ):
                needs_reopen = True

        if needs_reopen:
            self._close_stream()

    def set_active_audio(
        self,
        audio: np.ndarray,
        speed: float,
        song_time: float | None = None,
    ) -> None:
        """Swap the active playback buffer (e.g. after speed stretching) keeping song_time."""
        arr = self._normalize_buffer(audio)
        if speed <= 0:
            raise ValueError(f"speed must be positive, got {speed}")

        with self._lock:
            current_song_time = (
                self.get_song_time() if song_time is None else max(0.0, float(song_time))
            )
            self._active_audio = arr
            self._speed = float(speed)
            total_frames = int(arr.shape[0])
            self._frame_cursor = song_time_to_active_sample(
                current_song_time,
                self._sample_rate,
                self._speed,
                max_samples=total_frames,
            )
            self._recompute_loop_samples_locked()

    def set_loop(
        self,
        enabled: bool,
        start_sec: float | None | object = _UNSET,
        end_sec: float | None | object = _UNSET,
    ) -> None:
        """Configure A/B loop state in canonical song seconds."""
        with self._lock:
            if start_sec is not _UNSET:
                self._loop_start_sec = None if start_sec is None else float(start_sec)
            if end_sec is not _UNSET:
                self._loop_end_sec = None if end_sec is None else float(end_sec)
            self._recompute_loop_samples_locked()
            self._loop_enabled = bool(enabled) and (self._loop_end_sample > self._loop_start_sample)

    def clear_loop(self) -> None:
        """Disable looping and clear stored A/B bounds."""
        self.set_loop(False, None, None)

    def _recompute_loop_samples_locked(self) -> None:
        total_frames = int(self._active_audio.shape[0])
        if (
            self._loop_start_sec is None
            or self._loop_end_sec is None
            or self._loop_end_sec <= self._loop_start_sec
            or total_frames == 0
        ):
            self._loop_start_sample = 0
            self._loop_end_sample = total_frames
            return

        start_sample = song_time_to_active_sample(
            self._loop_start_sec,
            self._sample_rate,
            self._speed,
            max_samples=total_frames,
        )
        end_sample = song_time_to_active_sample(
            self._loop_end_sec,
            self._sample_rate,
            self._speed,
            max_samples=total_frames,
        )
        if end_sample <= start_sample and total_frames > start_sample:
            end_sample = start_sample + 1
        self._loop_start_sample = start_sample
        self._loop_end_sample = end_sample

    def seek_song_time(self, song_time: float) -> None:
        """Seek playback cursor to canonical song time (seconds)."""
        with self._lock:
            total_frames = int(self._active_audio.shape[0])
            self._frame_cursor = song_time_to_active_sample(
                song_time,
                self._sample_rate,
                self._speed,
                max_samples=total_frames,
            )

    def get_song_time(self) -> float:
        """Return current playback cursor in canonical song seconds."""
        with self._lock:
            if self._active_audio.shape[0] == 0:
                return 0.0
            return active_sample_to_song_time(
                self._frame_cursor,
                self._sample_rate,
                self._speed,
                duration_sec=self._duration_sec,
            )

    def play(self) -> None:
        """Start or resume playback from current cursor."""
        with self._lock:
            total_frames = int(self._active_audio.shape[0])
            if total_frames == 0:
                return
            if self._loop_enabled and self._loop_end_sample > self._loop_start_sample:
                if self._frame_cursor >= self._loop_end_sample:
                    self._frame_cursor = self._loop_start_sample
            elif self._frame_cursor >= total_frames:
                self._frame_cursor = 0
            self._is_playing = True

        try:
            self._ensure_stream_started()
        except Exception:
            with self._lock:
                self._is_playing = False
            raise

    def pause(self) -> None:
        """Pause playback while preserving exact cursor position."""
        with self._lock:
            self._is_playing = False

    def stop(self) -> None:
        """Stop playback and reset cursor to start (or loop start if looping)."""
        with self._lock:
            self._is_playing = False
            self._frame_cursor = (
                self._loop_start_sample if self._loop_enabled else 0
            )

    def _ensure_stream_started(self) -> None:
        with self._lock:
            channels = self._active_audio.shape[1] if self._active_audio.ndim == 2 else 2
            sr = self._sample_rate

        with self._stream_lock:
            if self._stream is not None:
                if not getattr(self._stream, "active", True):
                    self._stream.start()
                return

            stream = self._stream_factory(
                samplerate=sr,
                channels=channels,
                dtype="float32",
                blocksize=self._blocksize,
                callback=self._audio_callback,
            )
            self._stream = stream
            self._stream_sample_rate = sr
            self._stream_channels = channels
            try:
                stream.start()
            except Exception:
                self._stream = None
                self._stream_sample_rate = 0
                self._stream_channels = 0
                try:
                    stream.close()
                except Exception:
                    pass
                raise

    def _close_stream(self) -> None:
        with self._stream_lock:
            stream = self._stream
            self._stream = None
            self._stream_sample_rate = 0
            self._stream_channels = 0
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def close(self) -> None:
        """Stop playback and release the underlying audio stream."""
        self.pause()
        self._close_stream()

    def fill_output(self, outdata: np.ndarray) -> bool:
        """Fill outdata with sequential or zero-gap looped frames.

        Returns True if playback reached the end of the buffer without looping.
        """
        frames_needed = int(outdata.shape[0])
        if frames_needed <= 0:
            return False
        ended = False

        with self._lock:
            buf = self._active_audio
            total_frames = int(buf.shape[0])

            if not self._is_playing or total_frames == 0:
                outdata.fill(0.0)
                return False

            if outdata.ndim == 2 and buf.shape[1] != outdata.shape[1]:
                outdata.fill(0.0)
                self._is_playing = False
                return False

            loop_active = (
                self._loop_enabled
                and self._loop_end_sample > self._loop_start_sample
                and self._loop_start_sample < total_frames
            )

            if loop_active:
                loop_start = max(0, self._loop_start_sample)
                loop_end = min(self._loop_end_sample, total_frames)
                if loop_end <= loop_start:
                    outdata.fill(0.0)
                    return False

                cursor = self._frame_cursor
                if cursor >= loop_end or cursor < 0:
                    cursor = loop_start

                written = 0
                while written < frames_needed:
                    available = loop_end - cursor
                    if available <= 0:
                        cursor = loop_start
                        available = loop_end - cursor
                        if available <= 0:
                            outdata[written:].fill(0.0)
                            break

                    to_copy = min(frames_needed - written, available)
                    outdata[written : written + to_copy] = buf[cursor : cursor + to_copy]
                    written += to_copy
                    cursor += to_copy

                    if cursor >= loop_end:
                        cursor = loop_start

                self._frame_cursor = cursor
            else:
                cursor = max(0, self._frame_cursor)
                remaining = total_frames - cursor
                if remaining <= 0:
                    outdata.fill(0.0)
                    self._is_playing = False
                    self._frame_cursor = total_frames
                    ended = True
                elif remaining >= frames_needed:
                    outdata[:] = buf[cursor : cursor + frames_needed]
                    self._frame_cursor = cursor + frames_needed
                else:
                    outdata[:remaining] = buf[cursor:total_frames]
                    outdata[remaining:].fill(0.0)
                    self._frame_cursor = total_frames
                    self._is_playing = False
                    ended = True

        return ended

    def _audio_callback(
        self,
        outdata: np.ndarray,
        frames: int,
        time_info: Any,
        status: Any,
    ) -> None:
        try:
            ended = self.fill_output(outdata)
        except Exception:
            outdata.fill(0.0)
            return
        if ended and self._on_playback_ended is not None:
            try:
                self._on_playback_ended()
            except Exception:
                pass
