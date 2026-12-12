"""Multi-section tempo maps: piecewise grid, state APIs, session v2, panel, wiring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from transcribe.analysis.tempo import (
    KeySignature,
    TempoMap,
    TempoSegment,
    TempoSettings,
    TimeSignature,
)
from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio.engine import AudioEngine
from transcribe.audio.processor import PitchCoordinator, StretchCoordinator
from transcribe.session import read_session, restore_session, session_path_for, snapshot_session
from transcribe.state import AppState, SongMetadata
from transcribe.ui.main_window import MainWindow
from transcribe.ui.tempo_panel import TempoPanel, _CustomTimeSignatureDialog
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


def _three_section_map() -> TempoMap:
    return TempoMap(
        [
            TempoSegment(0.0, 120.0, TimeSignature(4, 4), KeySignature(0, "major")),
            TempoSegment(4.0, 60.0, TimeSignature(3, 4), KeySignature(6, "minor")),
            TempoSegment(10.0, 180.0, TimeSignature(6, 8)),  # key inherited
        ]
    )


def test_tempo_map_piecewise_grid_and_keys() -> None:
    tempo_map = _three_section_map()
    # Bars: 2 s apart at 120 BPM 4/4, 3 s at 60 BPM 3/4, 1 s at 180 BPM 6/8.
    assert tempo_map.bar_times_in(0.0, 16.0) == pytest.approx(
        [0.0, 2.0, 4.0, 7.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    )
    # Beats slow down in section 2 (1 s beats) and tighten in section 3 (~0.33 s).
    assert tempo_map.beat_times_in(3.5, 5.5) == pytest.approx([3.5, 4.0, 5.0])
    assert 10.0 + 1 / 3 in tempo_map.beat_times_in(10.0, 11.0)

    assert tempo_map.bar_beat_at(4.0) == (3, 1)  # boundary is a downbeat
    assert tempo_map.bar_beat_at(9.9) == (4, 3)
    assert tempo_map.bar_beat_at(10.0) == (5, 1)
    assert tempo_map.bar_index_at(10.0) == 4

    assert tempo_map.effective_key_at(2.0).name == "C major"
    assert tempo_map.effective_key_at(9.0).name == "F# minor"
    assert tempo_map.effective_key_at(12.0).name == "F# minor"  # inherited

    assert tempo_map.snap_time(4.4, "beat") == pytest.approx(4.0)
    assert tempo_map.snap_time(5.2, "bar") == pytest.approx(4.0)
    assert tempo_map.snap_time(10.4, "beat") == pytest.approx(10.0 + 1 / 3)


def test_tempo_map_single_segment_matches_settings() -> None:
    settings = TempoSettings(bpm=120.0, downbeat_sec=0.5, show_grid=True)
    tempo_map = TempoMap.from_settings(settings)
    assert tempo_map.segments[0].start_sec == pytest.approx(0.5)
    assert tempo_map.bar_times_in(0.0, 8.0) == settings.bar_times_in(0.0, 8.0)
    assert TempoSettings().show_grid is False  # grid off by default


def test_app_state_tempo_sections() -> None:
    state = AppState()
    state.load_song(SongMetadata(sample_rate=44100, num_frames=882000, duration_sec=20.0))
    assert state.show_grid is False
    assert len(state.tempo_segments) == 1

    state.set_key(KeySignature(0, "major"))
    added = state.add_tempo_change(
        8.0, bpm=60.0, time_signature=TimeSignature(3, 4), key=KeySignature(6, "minor")
    )
    assert added.start_sec == pytest.approx(8.0)
    assert len(state.tempo_segments) == 2
    # Legacy single-value fields mirror section 0.
    assert state.bpm == pytest.approx(120.0)
    assert state.musical_key.name == "C major"

    assert state.segment_at(3.0).bpm == pytest.approx(120.0)
    assert state.segment_at(9.0).bpm == pytest.approx(60.0)
    assert state.effective_key_at(3.0).name == "C major"
    assert state.effective_key_at(9.0).name == "F# minor"
    state.set_pitch(2)
    assert state.effective_key_at(9.0).name == "G# minor"

    # A change with no overrides copies the sounding section (key inherited).
    state.add_tempo_change(14.0, bpm=180.0)
    assert state.segment_at(15.0).time_signature.name == "3/4"
    assert state.tempo_map.effective_key_at(15.0).name == "F# minor"

    assert state.move_tempo_segment(14.0, 12.0) is True
    assert state.segment_at(13.0).bpm == pytest.approx(180.0)
    assert state.remove_tempo_change(12.0) is True
    assert state.remove_tempo_change(99.0) is False
    assert len(state.tempo_segments) == 2


def test_session_v2_tempo_changes_roundtrip_and_v1_compat(tmp_path: Path) -> None:
    audio = tmp_path / "song.wav"
    meta = SongMetadata(
        file_path=audio, sample_rate=44100, num_frames=882000, channels=2, duration_sec=20.0
    )
    state = AppState()
    state.load_song(meta)
    state.set_key(KeySignature(0, "major"))
    state.add_tempo_change(
        8.0, bpm=60.0, time_signature=TimeSignature(3, 4), key=KeySignature(6, "minor")
    )
    state.set_show_grid(True)
    data = snapshot_session(state)
    assert data["version"] == 2
    assert data["tempo_changes"] == [
        {"start_sec": 8.0, "bpm": 60.0, "time_signature": "3/4", "key": "F# minor"}
    ]

    fresh = AppState()
    fresh.load_song(meta)
    restore_session(fresh, data)
    assert len(fresh.tempo_segments) == 2
    assert fresh.segment_at(9.0).bpm == pytest.approx(60.0)
    assert fresh.effective_key_at(9.0).name == "F# minor"
    assert fresh.show_grid is True

    # v1 files (no tempo_changes) still load as a single section.
    v1 = {k: v for k, v in data.items() if k != "tempo_changes"}
    v1["version"] = 1
    legacy = AppState()
    legacy.load_song(meta)
    restore_session(legacy, v1)
    assert len(legacy.tempo_segments) == 1
    assert legacy.bpm == pytest.approx(120.0)


def test_timeline_grid_across_tempo_change(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(900, 300)
    sr = 16000
    audio = np.zeros((sr * 16, 2), dtype=np.float32)
    widget.set_waveform(PeakPyramid(audio, sr))
    widget.set_tempo_grid(_three_section_map())

    assert widget.grid_visible
    assert widget.downbeat_anchor_value == pytest.approx(0.0)
    assert widget.grid_bar_positions == pytest.approx(
        [0.0, 2.0, 4.0, 7.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]
    )
    assert 1.0 in widget.grid_beat_positions  # 120 BPM section beats
    assert 5.0 in widget.grid_beat_positions  # 60 BPM section beats
    assert any(abs(pos - (10.0 + 1 / 3)) < 1e-6 for pos in widget.grid_beat_positions)
    assert 4.0 not in widget.grid_beat_positions  # boundary shown as downbeat

    labels = [label for label in widget._bar_labels if label.isVisible()]
    assert len(labels) == len(widget.grid_bar_positions)
    by_x = {round(label.pos().x(), 3): label.textItem.toPlainText() for label in labels}
    assert by_x[10.0] == "5"  # global bar numbering continues across sections


def test_tempo_panel_sections_add_edit_remove(qtbot) -> None:
    panel = TempoPanel()
    qtbot.addWidget(panel)
    panel.set_controls_enabled(True)
    assert panel.sections_list.count() == 1
    assert not panel.show_grid_checkbox.isChecked()

    seeks: list[float] = []
    panel.section_seek_requested.connect(seeks.append)

    # Add a section at the playhead; it copies the sounding section's values.
    panel.set_playhead_position(4.0)
    panel.add_section_button.click()
    assert len(panel.sections()) == 2
    assert panel.sections()[1].start_sec == pytest.approx(4.0)
    assert panel.sections_list.count() == 2
    assert panel.active_section_index() == 1

    # Controls now edit section 2 only.
    panel.bpm_spin.setValue(60.0)
    panel.time_signature_combo.setCurrentIndex(panel.time_signature_combo.findData("3/4"))
    panel.key_combo.setCurrentIndex(panel.key_combo.findData("F# minor"))
    assert panel.sections()[1].bpm == pytest.approx(60.0)
    assert panel.sections()[1].time_signature.name == "3/4"
    assert panel.sections()[1].key == KeySignature(6, "minor")
    assert panel.sections()[0].bpm == pytest.approx(120.0)
    assert panel.sections()[0].time_signature.name == "4/4"

    # Moving the playhead back reactivates section 0 in the controls.
    panel.set_playhead_position(1.0)
    assert panel.active_section_index() == 0
    assert panel.bpm_spin.value() == pytest.approx(120.0)
    assert panel.key() is None

    # Clicking a section row seeks to it.
    panel.sections_list.setCurrentRow(1)
    assert seeks[-1] == pytest.approx(4.0)

    # Removing the selected section leaves the original single section.
    panel.remove_section_button.click()
    assert len(panel.sections()) == 1
    assert panel.sections()[0].bpm == pytest.approx(120.0)

    # Removing the only section resets it to defaults.
    panel.bpm_spin.setValue(90.0)
    panel.remove_section_button.click()
    assert len(panel.sections()) == 1
    assert panel.sections()[0].bpm == pytest.approx(120.0)


def _write_wav(path: Path, seconds: float = 16.0, sr: int = 16000) -> Path:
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


def test_main_window_multiple_tempos_and_keys(qtbot, tmp_path: Path) -> None:
    window = _make_window(qtbot, tmp_path)
    wav = _write_wav(tmp_path / "long.wav")

    assert window.open_file(wav) is True
    assert not window.state.show_grid  # off by default
    assert not window.timeline.grid_visible

    window.tempo_panel.show_grid_checkbox.setChecked(True)
    assert window.timeline.grid_visible
    assert window.timeline.grid_bar_positions == pytest.approx(
        [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
    )

    # Add a tempo/key change at 4 s and edit it via the panel controls.
    window.seek(4.0)
    window.tempo_panel.add_section_button.click()
    assert len(window.state.tempo_segments) == 2
    window.tempo_panel.bpm_spin.setValue(60.0)
    window.tempo_panel.time_signature_combo.setCurrentIndex(
        window.tempo_panel.time_signature_combo.findData("3/4")
    )
    window.tempo_panel.key_combo.setCurrentIndex(
        window.tempo_panel.key_combo.findData("F# minor")
    )

    assert window.state.segment_at(5.0).bpm == pytest.approx(60.0)
    assert window.state.segment_at(5.0).time_signature.name == "3/4"
    assert window.state.effective_key_at(5.0).name == "F# minor"
    assert window.state.segment_at(1.0).bpm == pytest.approx(120.0)
    # Grid spacing changes after the boundary: 3 s bars at 60 BPM 3/4.
    assert window.timeline.grid_bar_positions == pytest.approx(
        [0.0, 2.0, 4.0, 7.0, 10.0, 13.0, 16.0]
    )
    assert "Bar 3 Beat 1" in window.tempo_panel.playhead_label.text() or window.state.bar_beat_at(4.0) == (3, 1)

    # Panel controls follow the playhead between sections.
    window.seek(1.0)
    assert window.tempo_panel.bpm_spin.value() == pytest.approx(120.0)
    assert window.tempo_panel.key() is None
    window.seek(5.0)
    assert window.tempo_panel.bpm_spin.value() == pytest.approx(60.0)
    assert window.tempo_panel.key() == KeySignature(6, "minor")

    # Sections persist per-song and restore on reopen.
    window._flush_session_save()
    saved = json.loads(session_path_for(wav).read_text(encoding="utf-8"))
    assert saved["tempo_changes"] == [
        {"start_sec": 4.0, "bpm": 60.0, "time_signature": "3/4", "key": "F# minor"}
    ]
    assert window.open_file(wav) is True
    assert len(window.state.tempo_segments) == 2
    assert window.state.segment_at(5.0).bpm == pytest.approx(60.0)
    assert window.state.show_grid is True
    assert window.timeline.grid_visible

    window.close()


# --- Custom time signatures ---


def test_custom_time_signature_dialog(qtbot) -> None:
    dialog = _CustomTimeSignatureDialog(TimeSignature(4, 4))
    qtbot.addWidget(dialog)
    dialog._numerator_spin.setValue(7)
    dialog._denominator_combo.setCurrentIndex(dialog._denominator_combo.findData(8))
    assert dialog.time_signature() == TimeSignature(7, 8)
    assert "7/8" in dialog._preview_label.text()


def test_tempo_panel_custom_time_signatures(qtbot) -> None:
    panel = TempoPanel()
    qtbot.addWidget(panel)
    panel.set_controls_enabled(True)
    assert panel.add_custom_signature_button.isEnabled()
    assert panel.custom_time_signatures() == ()

    assert panel.add_custom_time_signature(TimeSignature(11, 8)) is True
    assert panel.time_signature_combo.findData("11/8") >= 0
    assert panel.time_signature_combo.currentText() == "11/8"
    assert panel.sections()[0].time_signature.name == "11/8"
    assert panel.custom_time_signatures() == (TimeSignature(11, 8),)

    # Duplicates just reselect; invalid names are rejected.
    assert panel.add_custom_time_signature("11/8") is True
    assert panel.custom_time_signatures() == (TimeSignature(11, 8),)
    assert panel.add_custom_time_signature("banana") is False

    # A segment carrying an unknown signature auto-adds it to the combo.
    panel.set_sections([TempoSegment(0.0, 100.0, TimeSignature(13, 8))], show_grid=True)
    assert panel.time_signature_combo.findData("13/8") >= 0
    assert TimeSignature(13, 8) in panel.custom_time_signatures()
    assert panel.time_signature_combo.currentText() == "13/8"

    # Replacing the custom list must not edit the active segment or emit.
    events: list[tuple] = []
    panel.sections_changed.connect(lambda segs, g, n: events.append((segs, g, n)))
    panel.set_custom_time_signatures([TimeSignature(11, 8)])
    assert events == []
    assert panel.sections()[0].time_signature.name == "13/8"
    assert panel.time_signature_combo.currentText() == "13/8"
    assert TimeSignature(11, 8) in panel.custom_time_signatures()


def test_main_window_custom_time_signature_persists(qtbot, tmp_path: Path) -> None:
    window = _make_window(qtbot, tmp_path)
    wav = _write_wav(tmp_path / "custom.wav")

    assert window.open_file(wav) is True
    assert window.tempo_panel.add_custom_time_signature(TimeSignature(11, 8)) is True
    assert window.state.segment_at(0.0).time_signature.name == "11/8"
    assert window.state.tempo_segments[0].bar_sec == pytest.approx(2.75)  # 5.5 quarters @120

    window._flush_session_save()
    saved = json.loads(session_path_for(wav).read_text(encoding="utf-8"))
    assert saved["custom_time_signatures"] == ["11/8"]
    assert saved["time_signature"] == "11/8"

    assert window.open_file(wav) is True
    assert window.state.segment_at(0.0).time_signature.name == "11/8"
    assert window.tempo_panel.custom_time_signatures() == (TimeSignature(11, 8),)
    assert window.tempo_panel.time_signature_combo.findData("11/8") >= 0

    window.close()
