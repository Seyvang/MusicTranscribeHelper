"""Per-song session persistence: sidecar save/restore matched by fingerprint."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

from transcribe.analysis.tempo import KeySignature, TempoSettings, TimeSignature
from transcribe.audio.engine import AudioEngine
from transcribe.audio.processor import PitchCoordinator, PitchSettings, StretchCoordinator
from transcribe.session import (
    read_session,
    restore_session,
    session_path_for,
    snapshot_session,
    write_session,
)
from transcribe.state import AppState, SongMetadata
from transcribe.ui.main_window import MainWindow


class FakeStream:
    def __init__(self, **_kwargs) -> None:
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        pass


def _state_with_session(audio_path: Path) -> AppState:
    state = AppState()
    state.load_song(
        SongMetadata(
            file_path=audio_path,
            sample_rate=44100,
            num_frames=441000,
            channels=2,
            duration_sec=10.0,
        )
    )
    state.set_speed(0.50)
    state.set_pitch(2, 25.0)
    state.apply_tempo_settings(
        TempoSettings(
            bpm=128.0,
            time_signature=TimeSignature(6, 8),
            downbeat_sec=1.25,
            show_grid=True,
            snap_mode="beat",
        )
    )
    state.set_key(KeySignature(6, "minor"))
    state.drop_marker(2.0, label="Intro")
    state.drop_marker(5.5)
    state.set_loop_bounds(2.0, 5.5)
    state.set_loop_enabled(True)
    state.set_playhead(3.25)
    return state


def test_session_path_is_sidecar_next_to_audio(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    assert session_path_for(audio) == tmp_path / "song.wav.songtranscribe.json"


def test_session_roundtrip_restores_all_fields(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    write_session(audio, snapshot_session(_state_with_session(audio)))

    data = read_session(audio, sample_rate=44100, duration_sec=10.0)
    assert data is not None
    assert data["speed"] == pytest.approx(0.50)
    assert data["pitch_semitones"] == 2
    assert data["key"] == "F# minor"
    assert data["markers"][0]["label"] == "Intro"

    fresh = AppState()
    fresh.load_song(
        SongMetadata(
            file_path=audio, sample_rate=44100, num_frames=441000, channels=2, duration_sec=10.0
        )
    )
    restore_session(fresh, data)
    assert fresh.speed == pytest.approx(0.50)
    assert (fresh.pitch_semitones, fresh.pitch_cents) == (2, 25.0)
    assert fresh.bpm == pytest.approx(128.0)
    assert fresh.time_signature.name == "6/8"
    assert fresh.downbeat_sec == pytest.approx(1.25)
    assert fresh.snap_mode == "beat"
    assert fresh.musical_key == KeySignature(6, "minor")
    assert fresh.effective_key().name == "G# minor"
    assert [m.label for m in fresh.markers] == ["Intro", "M2"]
    assert fresh.loop_start_sec == pytest.approx(2.0)
    assert fresh.loop_end_sec == pytest.approx(5.5)
    assert fresh.loop_enabled is True
    assert fresh.playhead_sec == pytest.approx(3.25)
    # New markers continue after the restored IDs.
    assert fresh.drop_marker(7.0).id == 3


def test_session_read_rejects_mismatch_corrupt_and_missing(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    assert read_session(audio, sample_rate=44100, duration_sec=10.0) is None

    write_session(audio, snapshot_session(_state_with_session(audio)))
    # A different song (different duration/sample rate) must not match.
    assert read_session(audio, sample_rate=44100, duration_sec=42.0) is None
    assert read_session(audio, sample_rate=22050, duration_sec=10.0) is None
    assert read_session(audio, sample_rate=44100, duration_sec=10.0) is not None

    session_path_for(audio).write_text("{not json", encoding="utf-8")
    assert read_session(audio, sample_rate=44100, duration_sec=10.0) is None

    data = snapshot_session(_state_with_session(audio))
    data["version"] = 999
    write_session(audio, data)
    assert read_session(audio, sample_rate=44100, duration_sec=10.0) is None


def test_restore_tolerates_malformed_fields(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    state = AppState()
    state.load_song(
        SongMetadata(
            file_path=audio, sample_rate=44100, num_frames=441000, channels=2, duration_sec=10.0
        )
    )
    restore_session(
        state,
        {
            "version": 1,
            "speed": "fast",
            "pitch_semitones": "high",
            "bpm": None,
            "time_signature": "banana",
            "key": 42,
            "markers": [{"time_sec": "soon"}, "junk", {"id": 7, "time_sec": 1.5}],
            "loop": {"start_sec": 9.0, "end_sec": 1.0, "enabled": True},
            "playhead_sec": "later",
        },
    )
    assert state.speed == pytest.approx(1.0)
    assert state.pitch_semitones == 0
    assert state.bpm == pytest.approx(120.0)
    assert state.musical_key is None
    assert state.has_valid_loop is False
    assert [m.id for m in state.markers] == [7]
    assert state.drop_marker(2.0).id == 8


def _write_wav(path: Path, seconds: float = 8.0, sr: int = 16000) -> Path:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.column_stack((tone, tone)).astype(np.float32)
    sf.write(str(path), audio, sr, subtype="FLOAT")
    return path


def _make_window(qtbot, tmp_path: Path) -> MainWindow:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "rubberband.exe").write_text("stub")
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    window = MainWindow(
        engine=engine,
        stretch_coordinator=StretchCoordinator(bin_dir=bin_dir),
        pitch_coordinator=PitchCoordinator(bin_dir=bin_dir),
    )
    qtbot.addWidget(window)
    return window


def test_main_window_saves_and_restores_song_session(qtbot, tmp_path: Path) -> None:
    window = _make_window(qtbot, tmp_path)
    wav_a = _write_wav(tmp_path / "song_a.wav")
    wav_b = _write_wav(tmp_path / "song_b.wav")
    sidecar_a = session_path_for(wav_a)

    def fake_pitch(y, sr, n_steps):
        return np.array(y, copy=True)

    def fake_stretch(y, sr, rate):
        out_len = int(round(y.shape[0] / rate))
        return np.zeros((out_len, 2), dtype=np.float32)

    with (
        patch("transcribe.audio.processor.pyrb.pitch_shift", side_effect=fake_pitch),
        patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=fake_stretch),
    ):
        assert window.open_file(wav_a) is True
        assert not sidecar_a.exists()

        # Make changes across every saved category.
        window.seek(1.0)
        window.drop_marker()
        window.seek(3.0)
        window.drop_marker()
        window.set_speed(0.50)
        qtbot.waitUntil(lambda: window.engine.speed == pytest.approx(0.50), timeout=5000)
        window.set_pitch_shift(2)
        qtbot.waitUntil(lambda: window.state.pitch_semitones == 2, timeout=5000)
        window.set_tempo_settings(
            TempoSettings(
                bpm=128.0,
                time_signature=TimeSignature(6, 8),
                downbeat_sec=0.5,
                show_grid=True,
                snap_mode="beat",
            )
        )
        window.set_musical_key(KeySignature(6, "minor"))
        window.seek(2.25)

        # Autosave (debounced) writes the sidecar next to song A.
        qtbot.waitUntil(lambda: sidecar_a.exists(), timeout=5000)
        saved = json.loads(sidecar_a.read_text(encoding="utf-8"))
        assert saved["speed"] == pytest.approx(0.50)
        assert saved["pitch_semitones"] == 2
        assert len(saved["markers"]) == 2

        # Opening another song flushes song A's session immediately.
        window._session_save_timer.stop()
        sidecar_a.unlink()
        assert window.open_file(wav_b) is True
        assert sidecar_a.exists()
        assert window.state.markers == []
        assert window.state.speed == pytest.approx(1.0)

        # Reopening song A restores markers/speed/pitch/tempo/key/downbeat.
        assert window.open_file(wav_a) is True
        assert [m.time_sec for m in window.state.markers] == pytest.approx([1.0, 3.0])
        assert window.state.speed == pytest.approx(0.50)
        assert window._speed_actions[0.50].isChecked()
        assert window.state.bpm == pytest.approx(128.0)
        assert window.state.time_signature.name == "6/8"
        assert window.state.downbeat_sec == pytest.approx(0.5)
        assert window.state.snap_mode == "beat"
        assert window.state.musical_key == KeySignature(6, "minor")
        assert window.state.playhead_sec == pytest.approx(2.25)
        assert window.timeline.grid_visible
        assert window.timeline.downbeat_anchor_value == pytest.approx(0.5)
        # Restored pitch is re-applied through the EQ -> pitch -> stretch chain.
        qtbot.waitUntil(lambda: window.state.pitch_semitones == 2, timeout=5000)
        qtbot.waitUntil(lambda: window.engine.speed == pytest.approx(0.50), timeout=5000)
        assert window.state.effective_key().name == "G# minor"
        assert window.tempo_panel.pitch_settings() == PitchSettings(2)

    window.close()
    # Closing flushed the (restored) session again without error.
    assert sidecar_a.exists()


def test_main_window_ignores_session_for_different_song(qtbot, tmp_path: Path) -> None:
    window = _make_window(qtbot, tmp_path)
    wav = _write_wav(tmp_path / "song.wav", seconds=8.0)

    def fake_stretch(y, sr, rate):
        out_len = int(round(y.shape[0] / rate))
        return np.zeros((out_len, 2), dtype=np.float32)

    with patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=fake_stretch):
        assert window.open_file(wav) is True
        window.seek(1.0)
        window.drop_marker()
        window.set_speed(0.50)
        window._flush_session_save()
        assert session_path_for(wav).exists()

        # Tamper with the fingerprint: same filename, different song. A fresh
        # window (no in-memory session for the file) must ignore it.
        sidecar = session_path_for(wav)
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        data["song"]["duration_sec"] = 999.0
        sidecar.write_text(json.dumps(data), encoding="utf-8")

        fresh_window = _make_window(qtbot, tmp_path)
        assert fresh_window.open_file(wav) is True
        assert fresh_window.state.markers == []
        assert fresh_window.state.speed == pytest.approx(1.0)
        assert fresh_window.state.pitch_semitones == 0
        fresh_window.close()

    window.close()
