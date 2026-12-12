"""Track and stem buffer abstraction for Stage 1 Master and Stage 3+ isolation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TrackBuffer:
    """A single named audio track/stem with gain, mute, and solo controls."""

    name: str
    audio: np.ndarray
    gain: float = 1.0
    mute: bool = False
    solo: bool = False

    def __post_init__(self) -> None:
        arr = np.asarray(self.audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.column_stack((arr, arr))
        elif arr.ndim != 2:
            raise ValueError(f"Track '{self.name}' audio must be 1D or 2D, got shape {arr.shape}")
        self.audio = np.ascontiguousarray(arr, dtype=np.float32)
        self.gain = float(self.gain)


class TrackSet:
    """Collection of aligned audio tracks mixed into a single playback buffer."""

    def __init__(self, tracks: list[TrackBuffer] | None = None) -> None:
        self._tracks: dict[str, TrackBuffer] = {}
        if tracks:
            for track in tracks:
                self.add_track(track)

    @property
    def tracks(self) -> list[TrackBuffer]:
        """Return tracks in insertion order."""
        return list(self._tracks.values())

    @property
    def shape(self) -> tuple[int, int] | None:
        """Return (num_frames, channels) of tracks in the set, or None if empty."""
        if not self._tracks:
            return None
        first = next(iter(self._tracks.values()))
        return first.audio.shape

    def add_track(self, track: TrackBuffer) -> None:
        """Add or replace a track, validating consistent frame/channel dimensions."""
        expected = self.shape
        if expected is not None and track.name not in self._tracks:
            if track.audio.shape != expected:
                raise ValueError(
                    f"Track '{track.name}' shape {track.audio.shape} does not match {expected}"
                )
        elif expected is not None and len(self._tracks) > 1 and track.audio.shape != expected:
            raise ValueError(
                f"Track '{track.name}' shape {track.audio.shape} does not match {expected}"
            )
        self._tracks[track.name] = track

    def get_track(self, name: str) -> TrackBuffer | None:
        """Return a track by name, or None if not found."""
        return self._tracks.get(name)

    def remove_track(self, name: str) -> bool:
        """Remove a track by name, returning True if it existed."""
        return self._tracks.pop(name, None) is not None

    def clear(self) -> None:
        """Remove all tracks."""
        self._tracks.clear()

    def set_gain(self, name: str, gain: float) -> None:
        """Set linear gain multiplier for a named track."""
        track = self._require_track(name)
        track.gain = max(0.0, float(gain))

    def set_mute(self, name: str, mute: bool) -> None:
        """Set mute state for a named track."""
        track = self._require_track(name)
        track.mute = bool(mute)

    def set_solo(self, name: str, solo: bool) -> None:
        """Set solo state for a named track."""
        track = self._require_track(name)
        track.solo = bool(solo)

    def active_tracks(self) -> list[TrackBuffer]:
        """Return tracks that contribute to the mix under current mute/solo flags."""
        any_solo = any(track.solo for track in self._tracks.values())
        if any_solo:
            return [t for t in self._tracks.values() if t.solo and not t.mute]
        return [t for t in self._tracks.values() if not t.mute]

    def mix(self) -> np.ndarray:
        """Mix active tracks into a contiguous float32 buffer of shape (num_frames, channels)."""
        expected = self.shape
        if expected is None:
            return np.zeros((0, 2), dtype=np.float32)

        active = self.active_tracks()
        if not active:
            return np.zeros(expected, dtype=np.float32)

        if len(active) == 1 and active[0].gain == 1.0:
            return np.ascontiguousarray(active[0].audio.copy(), dtype=np.float32)

        out = np.zeros(expected, dtype=np.float32)
        for track in active:
            if track.gain != 0.0:
                out += track.audio * np.float32(track.gain)
        return np.ascontiguousarray(out, dtype=np.float32)

    def _require_track(self, name: str) -> TrackBuffer:
        track = self._tracks.get(name)
        if track is None:
            raise KeyError(f"Unknown track: '{name}'")
        return track
