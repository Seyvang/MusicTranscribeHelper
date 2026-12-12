"""Stage 2 musical grid: steady BPM, time signatures, downbeats, keys, tap tempo.

Pure (Qt-free) tempo/key math shared by ``AppState`` and the timeline widget.
A single steady tempo places beat ``k`` at ``downbeat_sec + k * 60 / bpm``;
bar (downbeat) lines repeat every ``numerator * 4 / denominator``
quarter-note beats, so e.g. 4/4 bars are 4 beats and 6/8 bars are 3 beats at
the given quarter-note BPM.

A ``TempoMap`` chains multiple ``TempoSegment`` sections (each with its own
BPM, time signature, and optional key) so tempo/key/time-signature changes
can occur mid-song: every segment boundary is a downbeat, the first segment
extrapolates backwards from its start, and the last forwards to the end.
The grid is *off by default* (``TempoSettings.show_grid``); users opt in.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from transcribe.analysis.spectrogram import NOTE_NAMES

MIN_BPM = 20.0
MAX_BPM = 300.0
DEFAULT_BPM = 120.0

SNAP_OFF = "off"
SNAP_BEAT = "beat"
SNAP_BAR = "bar"
SNAP_MODES: tuple[str, ...] = (SNAP_OFF, SNAP_BEAT, SNAP_BAR)

_VALID_DENOMINATORS = (1, 2, 4, 8, 16)
_MAJOR_STEPS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_STEPS = (0, 2, 3, 5, 7, 8, 10)  # natural minor
_MODES = ("major", "minor")


def clamp_bpm(bpm: float) -> float:
    """Clamp a BPM value into [MIN_BPM, MAX_BPM] (non-finite -> DEFAULT_BPM)."""
    if not math.isfinite(bpm):
        return DEFAULT_BPM
    return float(min(MAX_BPM, max(MIN_BPM, float(bpm))))


@dataclass(frozen=True, slots=True)
class TimeSignature:
    """A time signature such as 4/4 or 6/8."""

    numerator: int = 4
    denominator: int = 4

    def __post_init__(self) -> None:
        numerator = int(self.numerator)
        denominator = int(self.denominator)
        if not 1 <= numerator <= 32:
            raise ValueError(f"Time signature numerator must be 1..32, got {numerator}")
        if denominator not in _VALID_DENOMINATORS:
            raise ValueError(
                f"Time signature denominator must be one of {_VALID_DENOMINATORS}, got {denominator}"
            )
        object.__setattr__(self, "numerator", numerator)
        object.__setattr__(self, "denominator", denominator)

    @property
    def name(self) -> str:
        return f"{self.numerator}/{self.denominator}"

    @property
    def quarters_per_bar(self) -> float:
        """Quarter-note beats per bar (4/4 -> 4, 6/8 -> 3, 7/8 -> 3.5)."""
        return self.numerator * 4.0 / self.denominator

    def beat_duration_sec(self, bpm: float) -> float:
        """Duration of one quarter-note beat at ``bpm``."""
        return 60.0 / clamp_bpm(bpm)

    def bar_duration_sec(self, bpm: float) -> float:
        """Duration of one bar (downbeat to downbeat) at ``bpm``."""
        return self.quarters_per_bar * self.beat_duration_sec(bpm)

    @classmethod
    def from_name(cls, name: str) -> TimeSignature:
        """Parse ``"6/8"``-style names, raising ValueError if malformed."""
        parts = str(name).strip().split("/")
        if len(parts) != 2:
            raise ValueError(f"Invalid time signature name: {name!r}")
        return cls(int(parts[0]), int(parts[1]))


DEFAULT_TIME_SIGNATURE = TimeSignature(4, 4)
TIME_SIGNATURE_PRESETS: tuple[TimeSignature, ...] = (
    TimeSignature(4, 4),
    TimeSignature(3, 4),
    TimeSignature(2, 4),
    TimeSignature(6, 8),
    TimeSignature(9, 8),
    TimeSignature(12, 8),
    TimeSignature(5, 4),
    TimeSignature(7, 8),
    TimeSignature(5, 8),
    TimeSignature(2, 2),
)


@dataclass(frozen=True, slots=True)
class TempoSettings:
    """Steady-tempo grid state: BPM, time signature, downbeat anchor, snapping."""

    bpm: float = DEFAULT_BPM
    time_signature: TimeSignature = DEFAULT_TIME_SIGNATURE
    downbeat_sec: float = 0.0
    show_grid: bool = False  # grid overlay is off until the user enables it
    snap_mode: str = SNAP_OFF

    def __post_init__(self) -> None:
        object.__setattr__(self, "bpm", clamp_bpm(float(self.bpm)))
        if not isinstance(self.time_signature, TimeSignature):
            object.__setattr__(
                self, "time_signature", TimeSignature.from_name(str(self.time_signature))
            )
        downbeat = float(self.downbeat_sec) if math.isfinite(self.downbeat_sec) else 0.0
        object.__setattr__(self, "downbeat_sec", max(0.0, downbeat))
        object.__setattr__(self, "show_grid", bool(self.show_grid))
        snap = str(self.snap_mode)
        object.__setattr__(self, "snap_mode", snap if snap in SNAP_MODES else SNAP_OFF)

    @property
    def beat_sec(self) -> float:
        return self.time_signature.beat_duration_sec(self.bpm)

    @property
    def bar_sec(self) -> float:
        return self.time_signature.bar_duration_sec(self.bpm)

    def beat_times_in(self, start_sec: float, end_sec: float) -> list[float]:
        """Quarter-note beat positions within [start_sec, end_sec] (inclusive)."""
        return self._positions_in(start_sec, end_sec, self.beat_sec)

    def bar_times_in(self, start_sec: float, end_sec: float) -> list[float]:
        """Downbeat (bar line) positions within [start_sec, end_sec] (inclusive)."""
        return self._positions_in(start_sec, end_sec, self.bar_sec)

    def _positions_in(self, start_sec: float, end_sec: float, step_sec: float) -> list[float]:
        lo, hi = sorted((float(start_sec), float(end_sec)))
        if not (math.isfinite(lo) and math.isfinite(hi)) or step_sec <= 0:
            return []
        first_k = math.ceil((lo - self.downbeat_sec) / step_sec - 1e-9)
        positions: list[float] = []
        k = first_k
        while True:
            pos = self.downbeat_sec + k * step_sec
            if pos > hi + 1e-9:
                break
            positions.append(pos)
            k += 1
        return positions

    def bar_beat_at(self, time_sec: float) -> tuple[int, int]:
        """1-based (bar, beat-in-bar) at ``time_sec`` relative to the downbeat anchor.

        Beats inside a bar are counted in quarter-note beats (floor), so times
        before the anchor report bars/beats counting back from it.
        """
        if not math.isfinite(time_sec):
            time_sec = 0.0
        offset = float(time_sec) - self.downbeat_sec
        bar_index = math.floor(offset / self.bar_sec + 1e-9)
        beat_index = math.floor((offset - bar_index * self.bar_sec) / self.beat_sec + 1e-9)
        # Guard against float dust at bar boundaries (e.g. 3.9999999 beats).
        beat_index = max(0, min(beat_index, math.ceil(self.time_signature.quarters_per_bar) - 1))
        return (bar_index + 1, beat_index + 1)

    def snap_time(self, time_sec: float, mode: str | None = None) -> float:
        """Snap ``time_sec`` to the nearest beat/bar line (``mode`` defaults to snap_mode)."""
        mode = self.snap_mode if mode is None else str(mode)
        if mode not in (SNAP_BEAT, SNAP_BAR) or not math.isfinite(time_sec):
            return float(time_sec) if math.isfinite(time_sec) else 0.0
        step = self.bar_sec if mode == SNAP_BAR else self.beat_sec
        k = math.floor((float(time_sec) - self.downbeat_sec) / step + 0.5)
        return max(0.0, self.downbeat_sec + k * step)


@dataclass(frozen=True, slots=True)
class KeySignature:
    """A major/minor key defined by root pitch class (C = 0) and mode."""

    root_pc: int = 0
    mode: str = "major"

    def __post_init__(self) -> None:
        object.__setattr__(self, "root_pc", int(self.root_pc) % 12)
        mode = str(self.mode).lower()
        if mode not in _MODES:
            raise ValueError(f"Key mode must be one of {_MODES}, got {self.mode!r}")
        object.__setattr__(self, "mode", mode)

    @property
    def root_name(self) -> str:
        return NOTE_NAMES[self.root_pc]

    @property
    def name(self) -> str:
        return f"{self.root_name} {self.mode}"

    @property
    def scale_pcs(self) -> tuple[int, ...]:
        """Pitch classes of the scale (natural minor for minor keys)."""
        steps = _MAJOR_STEPS if self.mode == "major" else _MINOR_STEPS
        return tuple((self.root_pc + step) % 12 for step in steps)

    @property
    def scale_note_names(self) -> tuple[str, ...]:
        return tuple(NOTE_NAMES[pc] for pc in self.scale_pcs)

    def transposed(self, semitones: int) -> KeySignature:
        """The key heard after shifting pitch by ``semitones``."""
        return KeySignature((self.root_pc + int(semitones)) % 12, self.mode)


KEY_SIGNATURES: tuple[KeySignature, ...] = tuple(
    KeySignature(root_pc, mode) for mode in _MODES for root_pc in range(12)
)


def key_by_name(name: str) -> KeySignature | None:
    """Return the preset key with this exact display name, or None."""
    for key in KEY_SIGNATURES:
        if key.name == name:
            return key
    return None


@dataclass(frozen=True, slots=True)
class TempoSegment:
    """One section of a tempo map: from ``start_sec`` (a downbeat) until the next section.

    ``key=None`` means "inherit the previous section's key" (unset for the
    first section).
    """

    start_sec: float = 0.0
    bpm: float = DEFAULT_BPM
    time_signature: TimeSignature = DEFAULT_TIME_SIGNATURE
    key: KeySignature | None = None

    def __post_init__(self) -> None:
        start = float(self.start_sec) if math.isfinite(float(self.start_sec)) else 0.0
        object.__setattr__(self, "start_sec", max(0.0, start))
        object.__setattr__(self, "bpm", clamp_bpm(float(self.bpm)))
        if not isinstance(self.time_signature, TimeSignature):
            object.__setattr__(
                self, "time_signature", TimeSignature.from_name(str(self.time_signature))
            )
        key = self.key
        if isinstance(key, str):
            key = key_by_name(key)
        object.__setattr__(self, "key", key if isinstance(key, KeySignature) else None)

    @property
    def beat_sec(self) -> float:
        return self.time_signature.beat_duration_sec(self.bpm)

    @property
    def bar_sec(self) -> float:
        return self.time_signature.bar_duration_sec(self.bpm)

    def to_settings(
        self, show_grid: bool = False, snap_mode: str = SNAP_OFF
    ) -> TempoSettings:
        """This section as a single-segment TempoSettings snapshot."""
        return TempoSettings(
            bpm=self.bpm,
            time_signature=self.time_signature,
            downbeat_sec=self.start_sec,
            show_grid=show_grid,
            snap_mode=snap_mode,
        )


class TempoMap:
    """Piecewise-constant tempo/key map over a song.

    Segments are sorted by start time (later entries win on duplicate
    starts); a single default segment is used when none are given. Every
    segment boundary is treated as a downbeat, bar numbers count
    continuously across boundaries (a partial final bar of a section counts
    as one bar), and keys inherit backwards when a section leaves its key
    unset.
    """

    _MAX_POSITIONS = 100_000

    def __init__(self, segments: tuple[TempoSegment, ...] | list[TempoSegment] = ()) -> None:
        ordered = sorted(
            (seg for seg in segments if isinstance(seg, TempoSegment)),
            key=lambda seg: seg.start_sec,
        )
        deduped: list[TempoSegment] = []
        for seg in ordered:
            if deduped and abs(seg.start_sec - deduped[-1].start_sec) < 1e-9:
                deduped[-1] = seg  # later entry wins at the same start
            else:
                deduped.append(seg)
        self._segments: tuple[TempoSegment, ...] = tuple(deduped) or (TempoSegment(),)

        offsets: list[int] = []
        total = 0
        for idx, seg in enumerate(self._segments):
            offsets.append(total)
            if idx + 1 < len(self._segments):
                length = self._segments[idx + 1].start_sec - seg.start_sec
                if length > 0:
                    total += max(1, math.ceil(length / seg.bar_sec - 1e-9))
        self._bar_offsets: tuple[int, ...] = tuple(offsets)

    @property
    def segments(self) -> tuple[TempoSegment, ...]:
        return self._segments

    @classmethod
    def from_settings(cls, settings: TempoSettings) -> TempoMap:
        """Single-segment map from a TempoSettings snapshot."""
        return cls(
            (
                TempoSegment(
                    start_sec=settings.downbeat_sec,
                    bpm=settings.bpm,
                    time_signature=settings.time_signature,
                ),
            )
        )

    def segment_index_at(self, time_sec: float) -> int:
        """Index of the segment sounding at ``time_sec`` (first if before its start)."""
        t = float(time_sec) if math.isfinite(float(time_sec)) else 0.0
        index = 0
        for idx, seg in enumerate(self._segments):
            if seg.start_sec <= t:
                index = idx
            else:
                break
        return index

    def segment_at(self, time_sec: float) -> TempoSegment:
        """The segment sounding at ``time_sec``."""
        return self._segments[self.segment_index_at(time_sec)]

    def effective_key_at(self, time_sec: float) -> KeySignature | None:
        """Key sounding at ``time_sec``, inheriting backwards past unset sections."""
        for idx in range(self.segment_index_at(time_sec), -1, -1):
            key = self._segments[idx].key
            if key is not None:
                return key
        return None

    def beat_times_in(self, start_sec: float, end_sec: float) -> list[float]:
        """Quarter-note beat positions within [start_sec, end_sec] across all sections."""
        return self._positions_in(start_sec, end_sec, bar=False)

    def bar_times_in(self, start_sec: float, end_sec: float) -> list[float]:
        """Downbeat positions within [start_sec, end_sec] across all sections."""
        return self._positions_in(start_sec, end_sec, bar=True)

    def _positions_in(self, start_sec: float, end_sec: float, *, bar: bool) -> list[float]:
        lo, hi = sorted((float(start_sec), float(end_sec)))
        if not (math.isfinite(lo) and math.isfinite(hi)):
            return []
        positions: list[float] = []
        segments = self._segments
        for idx, seg in enumerate(segments):
            step = seg.bar_sec if bar else seg.beat_sec
            region_lo = seg.start_sec if idx > 0 else -math.inf
            region_hi = segments[idx + 1].start_sec if idx + 1 < len(segments) else math.inf
            a = max(lo, region_lo)
            b = min(hi, region_hi)
            if a > b or step <= 0:
                continue
            k = math.ceil((a - seg.start_sec) / step - 1e-9)
            while True:
                pos = seg.start_sec + k * step
                if pos > b + 1e-9:
                    break
                if pos >= lo - 1e-9 and (pos < region_hi - 1e-9 or idx == len(segments) - 1):
                    positions.append(pos)
                k += 1
                if len(positions) > self._MAX_POSITIONS:
                    return positions
        return positions

    def bar_index_at(self, time_sec: float) -> int:
        """0-based global bar index at ``time_sec`` (negative before the first downbeat)."""
        t = float(time_sec) if math.isfinite(float(time_sec)) else 0.0
        idx = self.segment_index_at(t)
        seg = self._segments[idx]
        return self._bar_offsets[idx] + math.floor((t - seg.start_sec) / seg.bar_sec + 1e-9)

    def bar_beat_at(self, time_sec: float) -> tuple[int, int]:
        """1-based (global bar, beat-in-bar) at ``time_sec`` on this map."""
        t = float(time_sec) if math.isfinite(float(time_sec)) else 0.0
        idx = self.segment_index_at(t)
        seg = self._segments[idx]
        offset = t - seg.start_sec
        local_bar = math.floor(offset / seg.bar_sec + 1e-9)
        beat_index = math.floor((offset - local_bar * seg.bar_sec) / seg.beat_sec + 1e-9)
        beat_index = max(0, min(beat_index, math.ceil(seg.time_signature.quarters_per_bar) - 1))
        return (self._bar_offsets[idx] + local_bar + 1, beat_index + 1)

    def snap_time(self, time_sec: float, mode: str | None = None) -> float:
        """Snap ``time_sec`` to the nearest beat/bar line of the sounding section."""
        if mode not in (SNAP_BEAT, SNAP_BAR) or not math.isfinite(float(time_sec)):
            return float(time_sec) if math.isfinite(float(time_sec)) else 0.0
        t = float(time_sec)
        idx = self.segment_index_at(t)
        seg = self._segments[idx]
        step = seg.bar_sec if mode == SNAP_BAR else seg.beat_sec
        k = math.floor((t - seg.start_sec) / step + 0.5)
        candidates = [seg.start_sec + k * step, seg.start_sec]
        if idx + 1 < len(self._segments):
            candidates.append(self._segments[idx + 1].start_sec)
        if idx > 0:
            candidates.append(self._segments[idx - 1].start_sec)
        return max(0.0, min(candidates, key=lambda c: abs(c - t)))


class TapTempo:
    """Rolling-average tap tempo: feed tap timestamps, get a BPM estimate.

    A gap longer than ``max_gap_sec`` between taps resets the average, so
    starting to tap again after a pause re-locks quickly. Only the most
    recent ``max_intervals`` intervals are averaged.
    """

    def __init__(self, max_gap_sec: float = 2.0, max_intervals: int = 8) -> None:
        self._max_gap_sec = max(0.1, float(max_gap_sec))
        self._max_intervals = max(1, int(max_intervals))
        self._taps: list[float] = []

    def reset(self) -> None:
        self._taps.clear()

    @property
    def tap_count(self) -> int:
        return len(self._taps)

    def tap(self, timestamp: float | None = None) -> float | None:
        """Register a tap; returns the averaged BPM, or None until 2 taps lock."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        if self._taps and now - self._taps[-1] > self._max_gap_sec:
            self._taps.clear()
        self._taps.append(now)
        if len(self._taps) > self._max_intervals + 1:
            self._taps = self._taps[-(self._max_intervals + 1) :]
        return self.bpm

    @property
    def bpm(self) -> float | None:
        """Averaged BPM from recent tap intervals, clamped to [MIN_BPM, MAX_BPM]."""
        if len(self._taps) < 2:
            return None
        intervals = [b - a for a, b in zip(self._taps, self._taps[1:]) if b > a]
        if not intervals:
            return None
        mean_interval = sum(intervals) / len(intervals)
        if mean_interval <= 0:
            return None
        return clamp_bpm(60.0 / mean_interval)
