"""Central application state for SongTranscribe."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

from transcribe.analysis.tempo import (
    DEFAULT_BPM,
    DEFAULT_TIME_SIGNATURE,
    SNAP_BAR,
    SNAP_BEAT,
    SNAP_MODES,
    SNAP_OFF,
    KeySignature,
    TempoMap,
    TempoSegment,
    TempoSettings,
    TimeSignature,
    clamp_bpm,
)

SPEED_PRESETS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)
PRECOMPILE_SPEEDS: tuple[float, ...] = (0.50, 1.00, 0.25)
MIN_SPEED: float = SPEED_PRESETS[0]
MAX_SPEED: float = SPEED_PRESETS[-1]
DEFAULT_SPEED: float = 1.00
MIN_LOOP_DURATION_SEC: float = 0.01
MIN_PITCH_SEMITONES: int = -12
MAX_PITCH_SEMITONES: int = 12
MIN_PITCH_CENTS: float = -100.0
MAX_PITCH_CENTS: float = 100.0


def snap_speed(speed: float) -> float:
    """Snap a requested speed to the nearest preset, clamped to the preset range."""
    if not math.isfinite(speed):
        return DEFAULT_SPEED
    clamped = min(MAX_SPEED, max(MIN_SPEED, float(speed)))
    return min(SPEED_PRESETS, key=lambda preset: abs(preset - clamped))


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
    # Stage 2 musical grid: the single-value fields describe section 0 (its
    # start is the downbeat anchor); tempo_changes holds later sections where
    # BPM/time signature/key change mid-song. Grid is off by default.
    bpm: float = DEFAULT_BPM
    time_signature: TimeSignature = DEFAULT_TIME_SIGNATURE
    downbeat_sec: float = 0.0
    show_grid: bool = False
    snap_mode: str = SNAP_OFF
    musical_key: KeySignature | None = None
    tempo_changes: tuple[TempoSegment, ...] = ()
    pitch_semitones: int = 0
    pitch_cents: float = 0.0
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
        self.bpm = DEFAULT_BPM
        self.time_signature = DEFAULT_TIME_SIGNATURE
        self.downbeat_sec = 0.0
        self.show_grid = False
        self.snap_mode = SNAP_OFF
        self.musical_key = None
        self.tempo_changes = ()
        self.pitch_semitones = 0
        self.pitch_cents = 0.0

    # --- Stage 2 tempo / key / pitch ---

    @property
    def tempo_settings(self) -> TempoSettings:
        """Snapshot of the current musical-grid settings."""
        return TempoSettings(
            bpm=self.bpm,
            time_signature=self.time_signature,
            downbeat_sec=self.downbeat_sec,
            show_grid=self.show_grid,
            snap_mode=self.snap_mode,
        )

    def set_bpm(self, bpm: float) -> float:
        """Set the grid BPM, clamped to [MIN_BPM, MAX_BPM]."""
        self.bpm = clamp_bpm(float(bpm)) if math.isfinite(bpm) else self.bpm
        return self.bpm

    def set_time_signature(self, time_signature: TimeSignature | str) -> TimeSignature:
        """Set the time signature from a TimeSignature or ``"6/8"``-style name."""
        if isinstance(time_signature, str):
            time_signature = TimeSignature.from_name(time_signature)
        self.time_signature = time_signature
        return self.time_signature

    def set_downbeat(self, time_sec: float) -> float:
        """Set the Beat-1 (downbeat) anchor, clamped to the song bounds."""
        self.downbeat_sec = self.clamp_time(time_sec)
        return self.downbeat_sec

    def nudge_downbeat(self, beats: float) -> float:
        """Shift the downbeat anchor by ``beats`` quarter-note beats."""
        return self.set_downbeat(self.downbeat_sec + float(beats) * self.tempo_settings.beat_sec)

    def set_show_grid(self, show: bool) -> bool:
        self.show_grid = bool(show)
        return self.show_grid

    def set_snap_mode(self, mode: str) -> str:
        """Set A/B loop snapping: ``off``, ``beat``, or ``bar`` (unknown -> off)."""
        self.snap_mode = mode if mode in SNAP_MODES else SNAP_OFF
        return self.snap_mode

    def apply_tempo_settings(self, settings: TempoSettings) -> TempoSettings:
        """Apply a TempoSettings snapshot to section 0, returning stored settings.

        Later tempo-change sections are preserved (those starting at/before
        the new downbeat simply fall out of the effective map).
        """
        self.bpm = settings.bpm
        self.time_signature = settings.time_signature
        self.downbeat_sec = self.clamp_time(settings.downbeat_sec)
        self.show_grid = settings.show_grid
        self.snap_mode = settings.snap_mode
        return self.tempo_settings

    # --- multiple tempo/key sections ---

    @property
    def tempo_map(self) -> TempoMap:
        """Piecewise tempo/key map: section 0 from the single-value fields,
        followed by any mid-song tempo changes after the downbeat."""
        first = TempoSegment(
            start_sec=self.downbeat_sec,
            bpm=self.bpm,
            time_signature=self.time_signature,
            key=self.musical_key,
        )
        later = tuple(
            seg for seg in self.tempo_changes if seg.start_sec > self.downbeat_sec + 1e-9
        )
        return TempoMap((first, *later))

    @property
    def tempo_segments(self) -> tuple[TempoSegment, ...]:
        """All tempo sections (section 0 first) as an effective map."""
        return self.tempo_map.segments

    def set_tempo_segments(self, segments: list[TempoSegment] | tuple[TempoSegment, ...]) -> tuple[TempoSegment, ...]:
        """Replace the whole tempo map, mirroring section 0 into the legacy fields."""
        effective = TempoMap(segments).segments
        first = effective[0]
        self.downbeat_sec = self.clamp_time(first.start_sec)
        self.bpm = first.bpm
        self.time_signature = first.time_signature
        self.musical_key = first.key
        self.tempo_changes = effective[1:]
        return effective

    def add_tempo_change(
        self,
        start_sec: float,
        *,
        bpm: float | None = None,
        time_signature: TimeSignature | None = None,
        key: KeySignature | None = None,
    ) -> TempoSegment:
        """Add (or replace) a tempo-change section at ``start_sec``.

        Unspecified fields copy the section sounding at ``start_sec`` (its
        effective key when ``key`` is None), so the change starts as a pure
        re-anchor that can then be edited.
        """
        start = self.clamp_time(start_sec)
        sounding = self.segment_at(start)
        new_segment = TempoSegment(
            start_sec=start,
            bpm=sounding.bpm if bpm is None else bpm,
            time_signature=sounding.time_signature if time_signature is None else time_signature,
            key=key if key is not None else self.tempo_map.effective_key_at(start),
        )
        segments = [s for s in self.tempo_segments if abs(s.start_sec - start) > 1e-9]
        segments.append(new_segment)
        self.set_tempo_segments(segments)
        return new_segment

    def remove_tempo_change(self, start_sec: float) -> bool:
        """Remove the section starting at ``start_sec``; False when none matches."""
        segments = [s for s in self.tempo_segments if abs(s.start_sec - float(start_sec)) > 1e-9]
        if len(segments) == len(self.tempo_segments):
            return False
        self.set_tempo_segments(segments)
        return True

    def move_tempo_segment(self, old_start_sec: float, new_start_sec: float) -> bool:
        """Move a section's start (e.g. re-anchor it at the playhead)."""
        target = self.clamp_time(new_start_sec)
        segments: list[TempoSegment] = []
        moved = False
        for seg in self.tempo_segments:
            if not moved and abs(seg.start_sec - float(old_start_sec)) <= 1e-9:
                segments.append(
                    TempoSegment(
                        start_sec=target,
                        bpm=seg.bpm,
                        time_signature=seg.time_signature,
                        key=seg.key,
                    )
                )
                moved = True
            else:
                segments.append(seg)
        if not moved:
            return False
        self.set_tempo_segments(segments)
        return True

    def segment_at(self, time_sec: float) -> TempoSegment:
        """The tempo section sounding at ``time_sec``."""
        return self.tempo_map.segment_at(time_sec)

    def snap_loop_time(self, time_sec: float) -> float:
        """Snap a loop-boundary time to the nearest beat/bar per ``snap_mode``."""
        mode = self.snap_mode
        if mode not in (SNAP_BEAT, SNAP_BAR):
            return self.clamp_time(time_sec)
        snapped = self.tempo_map.snap_time(time_sec, mode)
        return self.clamp_time(snapped)

    def bar_beat_at(self, time_sec: float) -> tuple[int, int]:
        """1-based (bar, beat-in-bar) at ``time_sec`` on the tempo map."""
        return self.tempo_map.bar_beat_at(time_sec)

    def set_key(self, key: KeySignature | None) -> KeySignature | None:
        """Define (or clear) the song's key signature."""
        self.musical_key = key
        return self.musical_key

    def set_pitch(self, semitones: int, cents: float = 0.0) -> tuple[int, float]:
        """Set pitch shift: semitones clamped to ±12, cents to ±100."""
        semis = int(round(float(semitones))) if math.isfinite(semitones) else self.pitch_semitones
        self.pitch_semitones = min(MAX_PITCH_SEMITONES, max(MIN_PITCH_SEMITONES, semis))
        cents_value = float(cents) if math.isfinite(cents) else self.pitch_cents
        self.pitch_cents = float(min(MAX_PITCH_CENTS, max(MIN_PITCH_CENTS, cents_value)))
        return (self.pitch_semitones, self.pitch_cents)

    @property
    def pitch_total_semitones(self) -> float:
        """Combined pitch offset in semitones (semitones + cents/100)."""
        return self.pitch_semitones + self.pitch_cents / 100.0

    def effective_key(self) -> KeySignature | None:
        """The key as heard after the current pitch shift (None when unset)."""
        if self.musical_key is None:
            return None
        return self.musical_key.transposed(self.pitch_semitones)

    def effective_key_at(self, time_sec: float) -> KeySignature | None:
        """Key sounding at ``time_sec`` (inheriting across sections), pitch-shifted."""
        key = self.tempo_map.effective_key_at(time_sec)
        return key.transposed(self.pitch_semitones) if key is not None else None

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
        """Set playback speed, snapped to the nearest SPEED_PRESETS value."""
        if not math.isfinite(speed):
            return self.speed
        self.speed = snap_speed(speed)
        return self.speed

    def set_loop_bounds(
        self, start_sec: float, end_sec: float, snap: bool = False
    ) -> tuple[float, float]:
        """Set [A, B] loop bounds, ordering and clamping them to song duration.

        With ``snap=True`` both bounds first snap to the tempo grid according
        to ``snap_mode`` (used for timeline drags); marker-derived and
        programmatic bounds stay exact by default.
        """
        if not self.has_audio:
            raise ValueError("Cannot set loop bounds without loaded audio.")

        if snap:
            start_sec = self.snap_loop_time(start_sec)
            end_sec = self.snap_loop_time(end_sec)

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
        target = self.snap_loop_time(target)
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
        target = self.snap_loop_time(target)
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
