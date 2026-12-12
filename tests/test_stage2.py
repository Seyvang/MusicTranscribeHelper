"""Stage 2 tests: tempo grid/key logic, pitch shifting, panel, timeline, wiring."""

from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QCoreApplication

from transcribe.analysis.tempo import (
    KeySignature,
    TapTempo,
    TempoSettings,
    TimeSignature,
)
from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio import processor as processor_module
from transcribe.audio.engine import AudioEngine
from transcribe.audio.processor import (
    PitchCoordinator,
    PitchSettings,
    PitchShiftError,
    StretchCoordinator,
    pitch_shift_audio,
)
from transcribe.state import AppState, SongMetadata
from transcribe.ui.main_window import MainWindow
from transcribe.ui.tempo_panel import TempoPanel
from transcribe.ui.timeline_widget import TimelineWidget


class FakeStream:
    def __init__(self, **_kwargs) -> None:
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        pass


def _write_wav(path: Path, seconds: float = 8.0, sr: int = 16000) -> Path:
    t = np.arange(int(sr * seconds), dtype=np.float64) / sr
    tone = (0.4 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.column_stack((tone, tone)).astype(np.float32)
    sf.write(str(path), audio, sr, subtype="FLOAT")
    return path


def _make_window(qtbot, tmp_path: Path) -> tuple[MainWindow, Path, Path]:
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
    return window, bin_dir, _write_wav(tmp_path / "long_tone.wav")


# --- pure tempo/key logic ---


def test_time_signature_durations() -> None:
    sig44 = TimeSignature(4, 4)
    assert sig44.beat_duration_sec(120.0) == pytest.approx(0.5)
    assert sig44.bar_duration_sec(120.0) == pytest.approx(2.0)
    assert TimeSignature(6, 8).bar_duration_sec(120.0) == pytest.approx(1.5)
    assert TimeSignature(3, 4).bar_duration_sec(60.0) == pytest.approx(3.0)
    assert TimeSignature.from_name("12/8").name == "12/8"
    with pytest.raises(ValueError):
        TimeSignature(4, 3)


def test_tempo_grid_positions_and_bar_beat() -> None:
    settings = TempoSettings(
        bpm=120.0, time_signature=TimeSignature(4, 4), downbeat_sec=0.5
    )
    assert settings.bar_times_in(0.0, 8.0) == pytest.approx([0.5, 2.5, 4.5, 6.5])
    assert settings.beat_times_in(0.0, 1.5) == pytest.approx([0.0, 0.5, 1.0, 1.5])
    assert settings.bar_beat_at(0.5) == (1, 1)
    assert settings.bar_beat_at(2.4) == (1, 4)
    assert settings.bar_beat_at(2.5) == (2, 1)


def test_tempo_snap_and_clamps() -> None:
    settings = TempoSettings(bpm=120.0, downbeat_sec=0.0)
    assert settings.snap_time(1.24, "beat") == pytest.approx(1.0)
    assert settings.snap_time(1.26, "beat") == pytest.approx(1.5)
    assert settings.snap_time(2.6, "bar") == pytest.approx(2.0)
    assert settings.snap_time(1.24, "off") == pytest.approx(1.24)
    assert TempoSettings(bpm=9999.0).bpm == pytest.approx(300.0)
    assert TempoSettings(bpm=1.0).bpm == pytest.approx(20.0)


def test_tap_tempo_rolling_average_and_reset() -> None:
    tap = TapTempo()
    assert tap.tap(100.0) is None
    assert tap.tap(100.5) == pytest.approx(120.0)
    assert tap.tap(101.0) == pytest.approx(120.0)
    # A long gap resets the average; a fresh pair re-locks.
    assert tap.tap(110.0) is None
    assert tap.tap(110.25) == pytest.approx(240.0)


def test_key_signature_scale_and_transpose() -> None:
    key = KeySignature(root_pc=6, mode="minor")  # F#
    assert key.name == "F# minor"
    assert key.scale_note_names == ("F#", "G#", "A", "B", "C#", "D", "E")
    assert key.transposed(2).name == "G# minor"
    assert KeySignature(0, "major").scale_note_names == ("C", "D", "E", "F", "G", "A", "B")


def test_app_state_tempo_key_pitch_and_snap() -> None:
    state = AppState()
    state.load_song(SongMetadata(sample_rate=44100, num_frames=441000, duration_sec=10.0))
    assert state.bpm == pytest.approx(120.0)
    assert state.set_bpm(9999.0) == pytest.approx(300.0)
    state.set_bpm(120.0)
    assert state.set_time_signature("6/8").name == "6/8"
    state.set_time_signature(TimeSignature(4, 4))

    state.set_key(KeySignature(0, "major"))
    assert state.set_pitch(99, 999.0) == (12, 100.0)
    assert state.set_pitch(2, 0.0) == (2, 0.0)
    assert state.pitch_total_semitones == pytest.approx(2.0)
    assert state.effective_key().name == "D major"

    # Loop-point snapping follows snap_mode; off keeps exact times.
    state.set_playhead(1.24)
    state.set_loop_start()
    assert state.loop_start_sec == pytest.approx(1.24)
    state.set_snap_mode("beat")
    state.set_playhead(1.24)
    state.set_loop_start()
    assert state.loop_start_sec == pytest.approx(1.0)
    state.set_loop_end(2.26)
    assert state.loop_end_sec == pytest.approx(2.5)

    # load_song resets the musical state.
    state.load_song(SongMetadata(sample_rate=44100, num_frames=441000, duration_sec=10.0))
    assert state.musical_key is None
    assert state.pitch_semitones == 0
    assert state.snap_mode == "off"
    assert state.downbeat_sec == pytest.approx(0.0)


# --- pitch shifting processor ---


def test_pitch_shift_audio_passthrough_and_mocked_call(tmp_path: Path) -> None:
    audio = np.ones((1000, 2), dtype=np.float32) * 0.5

    with patch("transcribe.audio.processor.pyrb.pitch_shift") as mock_rb:
        out = pitch_shift_audio(audio, 44100, PitchSettings())
        assert out is audio
        mock_rb.assert_not_called()

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")
    fake = np.ones((1000, 2), dtype=np.float64) * 0.25
    with patch("transcribe.audio.processor.pyrb.pitch_shift", return_value=fake) as mock_rb:
        out = pitch_shift_audio(audio, 44100, PitchSettings(2, 50.0), bin_dir=bin_dir)
        mock_rb.assert_called_once()
        args, kwargs = mock_rb.call_args
        assert args[2] == pytest.approx(2.5)  # semitones + cents/100
        assert kwargs == {}
        assert out.dtype == np.float32
        assert out.flags["C_CONTIGUOUS"]


def test_pitch_shift_audio_missing_rubberband(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = np.ones((200, 2), dtype=np.float32)
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setattr("transcribe.audio.processor.shutil.which", lambda _name: None)
    with pytest.raises(PitchShiftError):
        pitch_shift_audio(audio, 44100, PitchSettings(2), bin_dir=empty_bin)


def test_pitch_settings_clamps_and_description() -> None:
    settings = PitchSettings(99, 999.0)
    assert (settings.semitones, settings.cents) == (12, 100.0)
    assert settings.total_semitones == pytest.approx(13.0)
    assert PitchSettings().is_zero
    assert PitchSettings().description == "original pitch"
    assert PitchSettings(2, 50.0).description == "+2 st +50 cents"
    assert PitchSettings(-3).description == "-3 st"


def test_pitch_coordinator_sync_passthrough_and_failure(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")
    coord = PitchCoordinator(bin_dir=bin_dir)
    audio = np.ones((300, 2), dtype=np.float32)

    ready: list[tuple[object, int]] = []
    coord.pitch_ready.connect(lambda s, buf: ready.append((s, buf.shape[0])))
    coord.request_pitch(audio, 44100, PitchSettings())
    assert ready == [(PitchSettings(), 300)]

    monkeypatch.setattr("transcribe.audio.processor.shutil.which", lambda _name: None)
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    failing = PitchCoordinator(bin_dir=empty_bin)
    failures: list[tuple[object, str]] = []
    failing.pitch_failed.connect(lambda s, msg: failures.append((s, msg)))
    failing.request_pitch(audio, 44100, PitchSettings(2))
    assert failing.wait_for_done(5000)
    QCoreApplication.processEvents()
    assert len(failures) == 1
    assert "rubberband" in failures[0][1].lower()


def test_pitch_coordinator_supersedes_stale_requests(qtbot, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")
    coord = PitchCoordinator(bin_dir=bin_dir)
    audio = np.ones((300, 2), dtype=np.float32)
    ready: list[object] = []
    coord.pitch_ready.connect(lambda s, _buf: ready.append(s))

    def slow_pitch(y, sr, n_steps):
        time.sleep(0.05)
        return np.array(y, copy=True)

    with patch("transcribe.audio.processor.pyrb.pitch_shift", side_effect=slow_pitch):
        coord.request_pitch(audio, 44100, PitchSettings(2))
        coord.request_pitch(audio, 44100, PitchSettings(3))
        assert coord.wait_for_done(5000)
        QCoreApplication.processEvents()

    assert ready == [PitchSettings(3)]


# --- TempoPanel ---


def test_tempo_panel_tap_bpm_key_and_pitch(qtbot) -> None:
    panel = TempoPanel()
    qtbot.addWidget(panel)
    assert not panel.bpm_spin.isEnabled()
    panel.set_controls_enabled(True)
    assert panel.bpm_spin.isEnabled()

    section_events: list[tuple] = []
    panel.sections_changed.connect(
        lambda segs, show_grid, snap: section_events.append((segs, show_grid, snap))
    )
    assert panel.tap_tempo(100.0) is None
    assert panel.tap_tempo(100.4) == pytest.approx(150.0)
    assert section_events and section_events[-1][0][0].bpm == pytest.approx(150.0)
    assert panel.tap_label.text().startswith("Tapped 150")

    idx = panel.time_signature_combo.findData("6/8")
    panel.time_signature_combo.setCurrentIndex(idx)
    assert panel.duration_label.text().startswith("Beat 0.40")
    assert "Bar 1.20" in panel.duration_label.text()

    # Section-start button anchors the active section at the playhead (0.0);
    # the +1 Beat nudge then shifts it by one beat (0.40 s at 150 BPM).
    events_before = len(section_events)
    panel.set_downbeat_button.click()
    assert len(section_events) > events_before
    panel.nudge_downbeat_forward_button.click()
    assert panel.sections()[0].start_sec == pytest.approx(0.4)

    panel.set_downbeat(2.5)
    assert "00:02.50" in panel.downbeat_label.text()
    panel.set_playhead_position(3.7)  # 150 BPM 6/8: bar = 1.2 s after the anchor
    assert "Bar 2 Beat 1" in panel.playhead_label.text()

    panel.key_combo.setCurrentIndex(panel.key_combo.findData("F# minor"))
    assert section_events[-1][0][0].key == KeySignature(6, "minor")
    assert "F# G# A B C# D E" in panel.scale_label.text()

    pitches: list[PitchSettings] = []
    panel.pitch_changed.connect(pitches.append)
    panel.pitch_spin.setValue(2)
    assert pitches[-1].semitones == 2
    assert panel.transposed_label.text().startswith("Heard as: G# minor")

    panel.reset_pitch()
    assert pitches[-1].is_zero
    assert panel.transposed_label.text() == "Heard in F# minor"


# --- TimelineWidget grid ---


def test_timeline_tempo_grid_downbeats_and_drag(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(900, 300)
    sr = 16000
    audio = np.zeros((sr * 8, 2), dtype=np.float32)
    widget.set_waveform(PeakPyramid(audio, sr))
    assert not widget.grid_visible
    assert widget.downbeat_anchor_value is None

    settings = TempoSettings(
        bpm=120.0, time_signature=TimeSignature(4, 4), downbeat_sec=0.5, show_grid=True
    )
    widget.set_tempo_grid(settings)
    app_events = QCoreApplication.processEvents()
    assert app_events is None
    assert widget.grid_visible
    assert widget.downbeat_anchor_value == pytest.approx(0.5)
    # Bold downbeat lines at every bar; beat lines exclude the bar positions.
    assert widget.grid_bar_positions == pytest.approx([0.5, 2.5, 4.5, 6.5])
    assert 0.5 not in widget.grid_beat_positions
    assert 1.0 in widget.grid_beat_positions
    # Bar numbers are shown while only a few bars fill the view.
    visible_labels = [label for label in widget._bar_labels if label.isVisible()]
    assert len(visible_labels) == len(widget.grid_bar_positions)

    dragged: list[float] = []
    widget.downbeat_changed.connect(dragged.append)
    widget._downbeat_anchor.setValue(1.25)
    widget._downbeat_anchor.sigPositionChanged.emit(widget._downbeat_anchor)
    assert dragged[-1] == pytest.approx(1.25)

    widget.set_tempo_grid(None)
    assert not widget.grid_visible
    assert widget.grid_bar_positions == []
    assert widget.downbeat_anchor_value is None


# --- MainWindow wiring ---


def test_main_window_tempo_grid_downbeat_and_snap(qtbot, tmp_path: Path) -> None:
    window, _bin_dir, wav_path = _make_window(qtbot, tmp_path)
    assert window.open_file(wav_path) is True
    assert window.tempo_panel.bpm_spin.isEnabled()

    # The grid is off by default; enabling it draws the 120 BPM 4/4 downbeats.
    assert not window.timeline.grid_visible
    assert not window.state.show_grid
    window.set_tempo_settings(
        TempoSettings(bpm=120.0, time_signature=TimeSignature(4, 4), downbeat_sec=0.0,
                      show_grid=True, snap_mode="off")
    )
    assert window.timeline.grid_visible
    assert window.timeline.downbeat_anchor_value == pytest.approx(0.0)
    assert window.timeline.grid_bar_positions == pytest.approx([0.0, 2.0, 4.0, 6.0, 8.0])

    # Tap tempo (injected timestamps) drives state + panel.
    assert window.tap_tempo(100.0) is None
    assert window.tap_tempo(100.4) == pytest.approx(150.0)
    assert window.state.bpm == pytest.approx(150.0)

    # Downbeat button/hotkey path anchors Beat 1 at the playhead.
    window.seek(1.5)
    window.set_downbeat_at_playhead()
    assert window.state.downbeat_sec == pytest.approx(1.5)
    assert window.timeline.downbeat_anchor_value == pytest.approx(1.5)
    assert "00:01.50" in window.tempo_panel.downbeat_label.text()

    # Dragging the timeline anchor moves state + panel too.
    window.timeline._downbeat_anchor.setValue(0.75)
    window.timeline._downbeat_anchor.sigPositionChanged.emit(window.timeline._downbeat_anchor)
    assert window.state.downbeat_sec == pytest.approx(0.75)

    # Beat snapping applies when setting A/B at the playhead.
    window.set_tempo_settings(
        TempoSettings(bpm=120.0, time_signature=TimeSignature(4, 4), downbeat_sec=0.0,
                      show_grid=True, snap_mode="beat")
    )
    window.seek(1.24)
    window.set_loop_a()
    assert window.state.loop_start_sec == pytest.approx(1.0)
    window.seek(2.26)
    window.set_loop_b()
    assert window.state.loop_end_sec == pytest.approx(2.5)

    window.close()


def test_main_window_pitch_shift_pipeline(qtbot, tmp_path: Path) -> None:
    window, _bin_dir, wav_path = _make_window(qtbot, tmp_path)

    pitch_calls: list[float] = []

    def fake_pitch(y, sr, n_steps):
        pitch_calls.append(float(n_steps))
        return np.array(y, copy=True)

    def fake_stretch(y, sr, rate):
        out_len = int(round(y.shape[0] / rate))
        return np.zeros((out_len, 2), dtype=np.float32)

    with (
        patch("transcribe.audio.processor.pyrb.pitch_shift", side_effect=fake_pitch),
        patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=fake_stretch),
    ):
        assert window.open_file(wav_path) is True
        # No pitch shift at load: rubberband pitch path untouched.
        assert pitch_calls == []

        window.set_musical_key(KeySignature(0, "major"))
        window.set_pitch_shift(2)
        qtbot.waitUntil(lambda: window.state.pitch_semitones == 2, timeout=5000)
        assert pitch_calls == [2.0]
        assert window.state.effective_key().name == "D major"
        assert window._pitch_settings.semitones == 2

        # A later EQ change re-applies the pitch shift to the new EQ mix.
        assert window.apply_eq_preset("Isolate Bass") is True
        qtbot.waitUntil(lambda: len(pitch_calls) >= 2, timeout=5000)
        assert pitch_calls[-1] == pytest.approx(2.0)

        # Reset returns to the original pitch without touching rubberband.
        calls_before_reset = len(pitch_calls)
        window.set_pitch_shift(0)
        qtbot.waitUntil(lambda: window.state.pitch_semitones == 0, timeout=5000)
        assert len(pitch_calls) == calls_before_reset
        assert window.state.effective_key().name == "C major"

    window.close()


def test_tempo_panel_is_separate_popup_toggled_from_tempo_menu(
    qtbot, stereo_sine_wav: Path
) -> None:
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    window = MainWindow(
        engine=engine,
        stretch_coordinator=StretchCoordinator(bin_dir=Path("bin")),
        pitch_coordinator=PitchCoordinator(bin_dir=Path("bin")),
    )
    qtbot.addWidget(window)

    menu_titles = [a.text().replace("&", "") for a in window.menuBar().actions()]
    assert menu_titles == ["File", "View", "Speed", "Tempo", "EQ"]
    assert window.centralWidget().layout().indexOf(window.tempo_panel) == -1
    assert not window._tempo_panel_action.isChecked()
    assert not window.tempo_panel.isVisible()

    window._tempo_panel_action.trigger()
    qtbot.waitUntil(lambda: window.tempo_panel.isVisible(), timeout=3000)
    assert window._tempo_panel_action.isChecked()

    window.tempo_panel.close()
    qtbot.waitUntil(lambda: not window._tempo_panel_action.isChecked(), timeout=3000)
    assert not window.tempo_panel.isVisible()

    # Loading a file enables the (hidden) popup's controls; grid stays off
    # until the user enables it in the panel.
    assert window.open_file(stereo_sine_wav) is True
    assert window.tempo_panel.bpm_spin.isEnabled()
    assert not window.timeline.grid_visible
    assert not window.tempo_panel.show_grid_checkbox.isChecked()
    window.tempo_panel.show_grid_checkbox.setChecked(True)
    assert window.timeline.grid_visible
    assert window.state.show_grid

    window._tempo_panel_action.trigger()
    qtbot.waitUntil(lambda: window.tempo_panel.isVisible(), timeout=3000)
    window.close()
    assert not window.tempo_panel.isVisible()
