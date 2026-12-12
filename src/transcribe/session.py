"""Per-song session persistence: one JSON sidecar matched to each audio file.

Opening a song restores its saved markers, playback speed, pitch shift, tempo
grid (BPM/time signature/downbeat/snap), key, loop, and playhead; changes are
autosaved (debounced by the UI) and flushed on close or when another song is
opened. The sidecar lives next to the audio file as
``<audio filename>.songtranscribe.json`` and carries a small fingerprint
(sample rate + duration) so a session is never applied to a different song
that merely shares the same filename.

All field parsing on restore is tolerant: malformed values fall back to the
AppState defaults instead of failing the load.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

from transcribe.analysis.tempo import (
    TempoSegment,
    TempoSettings,
    TimeSignature,
    key_by_name,
)
from transcribe.state import AppState, Marker

# v2 adds "tempo_changes" (mid-song BPM/time-signature/key sections); v1
# files without it still load as a single-section map.
SESSION_VERSION = 2
_MIN_SUPPORTED_VERSION = 1
SESSION_SUFFIX = ".songtranscribe.json"
_DURATION_TOLERANCE_SEC = 0.5


def session_path_for(audio_path: Path) -> Path:
    """Sidecar session path for an audio file (``song.wav`` -> ``song.wav.songtranscribe.json``)."""
    return Path(str(audio_path) + SESSION_SUFFIX)


def _finite_float(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _int_value(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def snapshot_session(state: AppState) -> dict[str, Any]:
    """Serialize the per-song session fields of ``state`` to a plain dict."""
    loop: dict[str, Any] | None = None
    if state.loop_start_sec is not None and state.loop_end_sec is not None:
        loop = {
            "start_sec": round(float(state.loop_start_sec), 3),
            "end_sec": round(float(state.loop_end_sec), 3),
            "enabled": bool(state.loop_enabled),
        }
    return {
        "version": SESSION_VERSION,
        "song": {
            "name": state.song.file_path.name if state.song.file_path else None,
            "sample_rate": int(state.song.sample_rate),
            "num_frames": int(state.song.num_frames),
            "channels": int(state.song.channels),
            "duration_sec": round(float(state.song.duration_sec), 3),
        },
        "speed": float(state.speed),
        "pitch_semitones": int(state.pitch_semitones),
        "pitch_cents": float(state.pitch_cents),
        "bpm": float(state.bpm),
        "time_signature": state.time_signature.name,
        "downbeat_sec": round(float(state.downbeat_sec), 3),
        "show_grid": bool(state.show_grid),
        "snap_mode": str(state.snap_mode),
        "key": state.musical_key.name if state.musical_key is not None else None,
        "tempo_changes": [
            {
                "start_sec": round(float(seg.start_sec), 3),
                "bpm": float(seg.bpm),
                "time_signature": seg.time_signature.name,
                "key": seg.key.name if seg.key is not None else None,
            }
            for seg in state.tempo_changes
        ],
        "playhead_sec": round(float(state.playhead_sec), 3),
        "loop": loop,
        "markers": [
            {"id": int(m.id), "time_sec": round(float(m.time_sec), 3), "label": str(m.label)}
            for m in state.markers
        ],
    }


def restore_session(state: AppState, data: dict[str, Any]) -> None:
    """Apply a session dict to ``state``, tolerating missing/malformed fields."""
    if not isinstance(data, dict) or not state.has_audio:
        return

    state.set_speed(_finite_float(data.get("speed"), state.speed))
    state.set_pitch(
        _int_value(data.get("pitch_semitones"), state.pitch_semitones),
        _finite_float(data.get("pitch_cents"), state.pitch_cents),
    )

    try:
        time_signature = TimeSignature.from_name(str(data.get("time_signature", "")))
    except (TypeError, ValueError):
        time_signature = state.time_signature
    state.apply_tempo_settings(
        TempoSettings(
            bpm=_finite_float(data.get("bpm"), state.bpm),
            time_signature=time_signature,
            downbeat_sec=_finite_float(data.get("downbeat_sec"), state.downbeat_sec),
            show_grid=bool(data.get("show_grid", state.show_grid)),
            snap_mode=str(data.get("snap_mode", state.snap_mode)),
        )
    )

    key_name = data.get("key")
    state.set_key(key_by_name(str(key_name)) if isinstance(key_name, str) else None)

    _restore_tempo_changes(state, data.get("tempo_changes"))

    _restore_markers(state, data.get("markers"))
    _restore_loop(state, data.get("loop"))
    state.set_playhead(_finite_float(data.get("playhead_sec"), state.playhead_sec))


def _restore_tempo_changes(state: AppState, raw: Any) -> None:
    """Rebuild the full tempo map: section 0 from the legacy single values
    (already applied above) plus any v2 mid-song change sections."""
    first = TempoSegment(
        start_sec=state.downbeat_sec,
        bpm=state.bpm,
        time_signature=state.time_signature,
        key=state.musical_key,
    )
    segments = [first]
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            start = entry.get("start_sec")
            if not isinstance(start, (int, float)) or not math.isfinite(float(start)):
                continue
            try:
                time_signature = TimeSignature.from_name(str(entry.get("time_signature", "")))
            except (TypeError, ValueError):
                time_signature = state.time_signature
            entry_key = entry.get("key")
            segments.append(
                TempoSegment(
                    start_sec=float(start),
                    bpm=_finite_float(entry.get("bpm"), state.bpm),
                    time_signature=time_signature,
                    key=key_by_name(str(entry_key)) if isinstance(entry_key, str) else None,
                )
            )
    state.set_tempo_segments(segments)


def _restore_markers(state: AppState, raw: Any) -> None:
    if not isinstance(raw, list):
        state.markers.clear()
        state._next_marker_id = 1
        return
    markers: list[Marker] = []
    used_ids: set[int] = set()
    next_id = 1
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        time_sec = entry.get("time_sec")
        if not isinstance(time_sec, (int, float)) or not math.isfinite(float(time_sec)):
            continue
        marker_id = _int_value(entry.get("id"), 0)
        if marker_id <= 0 or marker_id in used_ids:
            while next_id in used_ids:
                next_id += 1
            marker_id = next_id
        used_ids.add(marker_id)
        next_id = max(next_id, marker_id + 1)
        label = entry.get("label")
        markers.append(
            Marker(
                id=marker_id,
                time_sec=state.clamp_time(float(time_sec)),
                label=str(label) if isinstance(label, str) and label else f"M{marker_id}",
            )
        )
    markers.sort(key=lambda m: (m.time_sec, m.id))
    state.markers[:] = markers
    state._next_marker_id = (max(used_ids) + 1) if used_ids else 1


def _restore_loop(state: AppState, raw: Any) -> None:
    state.clear_loop()
    if not isinstance(raw, dict):
        return
    start = raw.get("start_sec")
    end = raw.get("end_sec")
    if not (
        isinstance(start, (int, float))
        and isinstance(end, (int, float))
        and math.isfinite(float(start))
        and math.isfinite(float(end))
        and float(end) > float(start)
    ):
        return
    try:
        state.set_loop_bounds(float(start), float(end))
    except ValueError:
        return
    if raw.get("enabled"):
        state.set_loop_enabled(True)


def write_session(audio_path: Path, data: dict[str, Any]) -> Path:
    """Atomically write ``data`` as the session sidecar next to ``audio_path``."""
    path = session_path_for(audio_path)
    tmp_path = path.with_name(path.name + ".tmp")
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp_path, path)
    return path


def _fingerprint_matches(data: dict[str, Any], sample_rate: int, duration_sec: float) -> bool:
    song = data.get("song")
    if song is None:
        return True  # hand-written/partial file without a fingerprint block
    if not isinstance(song, dict):
        return False
    stored_rate = song.get("sample_rate")
    if stored_rate is not None and _int_value(stored_rate, -1) != int(sample_rate):
        return False
    stored_duration = song.get("duration_sec")
    if stored_duration is not None:
        if abs(_finite_float(stored_duration, -1e9) - float(duration_sec)) > _DURATION_TOLERANCE_SEC:
            return False
    return True


def read_session(
    audio_path: Path, *, sample_rate: int, duration_sec: float
) -> dict[str, Any] | None:
    """Load the sidecar for ``audio_path`` matched to the given fingerprint.

    Returns None when no usable session exists (missing/corrupt file,
    unsupported version, or a song fingerprint that does not match).
    """
    path = session_path_for(audio_path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if version is not None and not (_MIN_SUPPORTED_VERSION <= _int_value(version, -1) <= SESSION_VERSION):
        return None
    if not _fingerprint_matches(data, sample_rate, duration_sec):
        return None
    return data
