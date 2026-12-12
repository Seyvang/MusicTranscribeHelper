"""Unit tests for transcribe.state."""

from __future__ import annotations

from pathlib import Path

import pytest

from transcribe.state import (
    MAX_SPEED,
    MIN_SPEED,
    PRECOMPILE_SPEEDS,
    SPEED_PRESETS,
    AppState,
    SongMetadata,
    active_sample_to_song_time,
    snap_speed,
    song_time_to_active_sample,
)


def test_time_sample_conversions() -> None:
    sr = 44100
    assert song_time_to_active_sample(2.0, sr, 1.0) == 88200
    assert song_time_to_active_sample(2.0, sr, 0.5) == 176400
    assert song_time_to_active_sample(2.0, sr, 1.5) == 58800
    assert song_time_to_active_sample(-1.0, sr, 1.0) == 0
    assert song_time_to_active_sample(10.0, sr, 1.0, max_samples=50000) == 50000

    assert active_sample_to_song_time(88200, sr, 1.0) == pytest.approx(2.0)
    assert active_sample_to_song_time(176400, sr, 0.5) == pytest.approx(2.0)
    assert active_sample_to_song_time(58800, sr, 1.5) == pytest.approx(2.0)
    assert active_sample_to_song_time(100000, sr, 1.0, duration_sec=1.5) == pytest.approx(1.5)


def test_time_conversion_validation() -> None:
    with pytest.raises(ValueError):
        song_time_to_active_sample(1.0, 0, 1.0)
    with pytest.raises(ValueError):
        song_time_to_active_sample(1.0, 44100, 0.0)
    with pytest.raises(ValueError):
        active_sample_to_song_time(0, 0, 1.0)
    with pytest.raises(ValueError):
        active_sample_to_song_time(0, 44100, -0.5)


def test_app_state_load_playhead_and_speed() -> None:
    state = AppState()
    assert not state.has_audio
    state.set_playing(True)
    assert not state.is_playing

    meta = SongMetadata(
        file_path=Path("song.wav"),
        sample_rate=44100,
        num_frames=441000,
        channels=2,
        duration_sec=10.0,
    )
    state.load_song(meta)
    assert state.has_audio
    assert state.playhead_sec == 0.0
    assert state.speed == 1.0

    assert state.set_playhead(4.5) == pytest.approx(4.5)
    assert state.set_playhead(-2.0) == pytest.approx(0.0)
    assert state.set_playhead(99.0) == pytest.approx(10.0)

    assert state.set_speed(0.1) == pytest.approx(MIN_SPEED)
    assert state.set_speed(2.5) == pytest.approx(MAX_SPEED)
    assert state.set_speed(0.75) == pytest.approx(0.75)

    # Non-preset speeds snap to the nearest preset.
    assert state.set_speed(0.60) == pytest.approx(0.50)
    assert state.set_speed(0.90) == pytest.approx(1.00)
    assert state.set_speed(0.40) == pytest.approx(0.50)
    assert state.set_speed(1.25) == pytest.approx(1.00)

    state.set_playing(True)
    assert state.is_playing


def test_speed_presets_and_precompile_set() -> None:
    assert SPEED_PRESETS == (0.25, 0.50, 0.75, 1.00)
    assert set(PRECOMPILE_SPEEDS) == {0.25, 0.50, 1.00}
    assert 0.75 not in PRECOMPILE_SPEEDS
    assert MIN_SPEED == pytest.approx(0.25)
    assert MAX_SPEED == pytest.approx(1.00)
    assert snap_speed(0.62) == pytest.approx(0.50)
    assert snap_speed(0.63) == pytest.approx(0.75)


def test_app_state_loop_waypoints() -> None:
    state = AppState()
    with pytest.raises(ValueError):
        state.set_loop_start(1.0)

    state.load_song(SongMetadata(sample_rate=44100, num_frames=441000, duration_sec=10.0))

    # Toggling loop on without bounds initializes [0.0, duration].
    assert state.set_loop_enabled(True) is True
    assert state.loop_start_sec == pytest.approx(0.0)
    assert state.loop_end_sec == pytest.approx(10.0)

    state.clear_loop()
    assert not state.loop_enabled
    assert state.loop_start_sec is None
    assert state.loop_end_sec is None

    state.set_playhead(2.0)
    assert state.set_loop_start() == pytest.approx(2.0)
    assert state.loop_end_sec == pytest.approx(10.0)

    state.set_playhead(6.0)
    assert state.set_loop_end() == pytest.approx(6.0)
    assert state.loop_start_sec == pytest.approx(2.0)

    # Setting reversed bounds orders them properly.
    a, b = state.set_loop_bounds(7.0, 3.0)
    assert (a, b) == pytest.approx((3.0, 7.0))

    # Setting A past B resets B to duration.
    state.set_loop_start(8.0)
    assert (state.loop_start_sec, state.loop_end_sec) == pytest.approx((8.0, 10.0))


def test_app_state_markers_and_loop_from_markers() -> None:
    state = AppState()
    state.load_song(SongMetadata(sample_rate=44100, num_frames=441000, duration_sec=10.0))

    m1 = state.drop_marker(5.0)
    m2 = state.drop_marker(1.5, label="Intro")
    m3 = state.drop_marker(8.0)

    assert [m.id for m in state.markers] == [m2.id, m1.id, m3.id]
    assert state.get_marker(m2.id).label == "Intro"

    a, b = state.set_loop_from_markers(m1.id, m2.id)
    assert (a, b) == pytest.approx((1.5, 5.0))

    # Duplicate timestamps or missing IDs raise ValueError.
    m4 = state.drop_marker(5.0)
    with pytest.raises(ValueError):
        state.set_loop_from_markers(m1.id, m4.id)
    with pytest.raises(ValueError):
        state.set_loop_from_markers(m1.id, 9999)

    assert state.remove_marker(m1.id) is True
    assert state.remove_marker(m1.id) is False
    state.clear_markers()
    assert state.markers == []
