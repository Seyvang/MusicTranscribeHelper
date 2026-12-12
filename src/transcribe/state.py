"""Central application state for SongTranscribe."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

MIN_SPEED: float = 0.25
MAX_SPEED: float = 1.50
DEFAULT_SPEED: float = 1.00
MIN_LOOP_DURATION_SEC: float = 0.01


def song_time_to_active_sample(
    song_time: float,
    sample_rate: int,
    speed: float,
    max_samples: int | None = None,
) -> int:
    """Convert canonical song time (seconds) into an active stretched buffer sample index."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if speed <= 0 or not math.isfinite(speed):
        raise ValueError(f"speed must be positive and finite, got {speed}")
    if not math.isfinite(song_time):
        song_time = 0.0

    sample = int(max(0.0, song_time) * sample_rate / speed)
    if max_samples is not None:
        if max_samples <= 0:
            return 0
        sample = min(sample, max_samples)
    return sample


def active_sample_to_song_time(
    active_sample: int,
    sample_rate: int,
    speed: float,
    duration_sec: float | None = None,
) -> float:
    """Convert an active stretched buffer sample index back to canonical song time (seconds)."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if speed <= 0 or not math.isfinite(speed):
        raise ValueError(f"speed must be positive and finite, got {speed}")

    song_time = max(0, active_sample) / sample_rate * speed
    if duration_sec is not None:
        song_time = min(song_time, max(0.0, duration_sec))
    return float(song_time)


@dataclass(slots=True)
class Marker:
    """A timestamped point of interest anchored in canonical song time."""

    id: int
    time_sec: float
    label: str = ""


@dataclass(slots=True)
class SongMetadata:
    """Metadata describing the currently loaded audio file."""

    file_path: Path | None = None
    sample_rate: int = 44100
    num_frames: int = 0
    channels: int = 2
    duration_sec: float = 0.0


@dataclass
class AppState:
    """Central state holding song metadata, playhead, A/B loop, markers, and speed."""

    song: SongMetadata = field(default_factory=SongMetadata)
    playhead_sec: float = 0.0
    is_playing: bool = False
    speed: float = DEFAULT_SPEED
    loop_start_sec: float | None = None
    loop_end_sec: float | None = None
    loop_enabled: bool = False
    markers: list[Marker] = field(default_factory=list)
    _next_marker_id: int = field(default=1, init=False, repr=False)

    @property
    def has_audio(self) -> bool:
        """Return True when a non-empty audio track is loaded."""
        return self.song.num_frames > 0 and self.song.duration_sec > 0.0

    @property
    def has_valid_loop(self) -> bool:
        """Return True when both A and B bounds exist with A < B."""
        return (
            self.loop_start_sec is not None
            and self.loop_end_sec is not None
            and self.loop_end_sec > self.loop_start_sec
        )

    def load_song(self, metadata: SongMetadata) -> None:
        """Reset playback, loop, and markers for a newly loaded song."""
        self.song = metadata
        self.playhead_sec = 0.0
        self.is_playing = False
        self.speed = DEFAULT_SPEED
        self.loop_start_sec = None
        self.loop_end_sec = None
        self.loop_enabled = False
        self.markers.clear()
        self._next_marker_id = 1

    def clamp_time(self, time_sec: float) -> float:
        """Clamp a timestamp into [0.0, song.duration_sec]."""
        if not math.isfinite(time_sec):
            return 0.0
        return float(min(max(0.0, time_sec), max(0.0, self.song.duration_sec)))

    def set_playhead(self, time_sec: float) -> float:
        """Set the playhead in canonical song seconds, clamped to song bounds."""
        self.playhead_sec = self.clamp_time(time_sec)
        return self.playhead_sec

    def set_playing(self, playing: bool) -> None:
        """Update playing state (cannot play when no audio is loaded)."""
        self.is_playing = bool(playing) if self.has_audio else False

    def set_speed(self, speed: float) -> float:
        """Set playback speed clamped to [MIN_SPEED, MAX_SPEED]."""
        if not math.isfinite(speed):
            return self.speed
        clamped = min(MAX_SPEED, max(MIN_SPEED, float(speed)))
        self.speed = round(clamped, 4)
        return self.speed

    def set_loop_bounds(self, start_sec: float, end_sec: float) -> tuple[float, float]:
        """Set [A, B] loop bounds, ordering and clamping them to song duration."""
        if not self.has_audio:
            raise ValueError("Cannot set loop bounds without loaded audio.")

        a = self.clamp_time(min(start_sec, end_sec))
        b = self.clamp_time(max(start_sec, end_sec))
        min_gap = min(MIN_LOOP_DURATION_SEC, self.song.duration_sec)
        if b - a < min_gap:
            if a + min_gap <= self.song.duration_sec:
                b = a + min_gap
            else:
                a = max(0.0, self.song.duration_sec - min_gap)
                b = self.song.duration_sec

        self.loop_start_sec = a
        self.loop_end_sec = b
        return (a, b)

    def set_loop_start(self, time_sec: float | None = None) -> float:
        """Set loop start A (defaults to current playhead)."""
        if not self.has_audio:
            raise ValueError("Cannot set loop start without loaded audio.")

        target = self.clamp_time(self.playhead_sec if time_sec is None else time_sec)
        if self.loop_end_sec is None:
            end_target = self.song.duration_sec
        elif target >= self.loop_end_sec:
            end_target = self.song.duration_sec
        else:
            end_target = self.loop_end_sec

        start, _ = self.set_loop_bounds(target, end_target)
        return start

    def set_loop_end(self, time_sec: float | None = None) -> float:
        """Set loop end B (defaults to current playhead)."""
        if not self.has_audio:
            raise ValueError("Cannot set loop end without loaded audio.")

        target = self.clamp_time(self.playhead_sec if time_sec is None else time_sec)
        if self.loop_start_sec is None or target <= self.loop_start_sec:
            start_target = 0.0
        else:
            start_target = self.loop_start_sec

        _, end = self.set_loop_bounds(start_target, target)
        return end

    def set_loop_enabled(self, enabled: bool) -> bool:
        """Enable or disable A/B looping. Initializes [0, duration] if unset."""
        if not enabled:
            self.loop_enabled = False
            return False

        if not self.has_audio:
            self.loop_enabled = False
            return False

        if not self.has_valid_loop:
            self.set_loop_bounds(0.0, self.song.duration_sec)

        self.loop_enabled = self.has_valid_loop
        return self.loop_enabled

    def clear_loop(self) -> None:
        """Disable looping and clear A/B waypoints."""
        self.loop_enabled = False
        self.loop_start_sec = None
        self.loop_end_sec = None

    def drop_marker(self, time_sec: float | None = None, label: str | None = None) -> Marker:
        """Record a marker at time_sec (or current playhead) sorted chronologically."""
        t = self.clamp_time(self.playhead_sec if time_sec is None else time_sec)
        marker_id = self._next_marker_id
        self._next_marker_id += 1
        marker = Marker(
            id=marker_id,
            time_sec=t,
            label=label if label is not None else f"M{marker_id}",
        )
        self.markers.append(marker)
        self.markers.sort(key=lambda m: (m.time_sec, m.id))
        return marker

    def get_marker(self, marker_id: int) -> Marker | None:
        """Find a marker by ID."""
        for marker in self.markers:
            if marker.id == marker_id:
                return marker
        return None

    def remove_marker(self, marker_id: int) -> bool:
        """Remove a marker by ID, returning True if removed."""
        for idx, marker in enumerate(self.markers):
            if marker.id == marker_id:
                del self.markers[idx]
                return True
        return False

    def clear_markers(self) -> None:
        """Remove all markers."""
        self.markers.clear()

    def set_loop_from_markers(self, marker_id_a: int, marker_id_b: int) -> tuple[float, float]:
        """Set [A, B] loop bounds from two distinct marker timestamps."""
        if not self.has_audio:
            raise ValueError("Cannot set loop from markers without loaded audio.")

        marker_a = self.get_marker(marker_id_a)
        marker_b = self.get_marker(marker_id_b)
        if marker_a is None or marker_b is None:
            raise ValueError("Both marker IDs must exist.")
        if abs(marker_a.time_sec - marker_b.time_sec) < 1e-6:
            raise ValueError("Selected markers must have distinct timestamps.")

        return self.set_loop_bounds(marker_a.time_sec, marker_b.time_sec)
