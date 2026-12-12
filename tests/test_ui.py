"""Unit tests for Stage 1 PySide6 UI components."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import Qt

from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio.engine import AudioEngine
from transcribe.audio.processor import StretchCoordinator
from transcribe.state import Marker
from transcribe.ui.main_window import MainWindow
from transcribe.ui.timeline_widget import TimelineWidget
from transcribe.ui.transport_bar import TransportBar, format_time


class FakeStream:
    def __init__(self, **_kwargs) -> None:
        self.active = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False


def test_format_time() -> None:
    assert format_time(None) == "--:--.--"
    assert format_time(-1.0) == "--:--.--"
    assert format_time(0.0) == "00:00.00"
    assert format_time(65.5) == "01:05.50"


def test_timeline_widget_waveform_loop_and_markers(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(800, 300)

    sr = 16000
    audio = np.random.default_rng(42).uniform(-0.8, 0.8, (sr * 2, 2)).astype(np.float32)
    pyramid = PeakPyramid(audio, sr)
    widget.set_waveform(pyramid)

    widget.set_playhead(1.25)
    assert widget._playhead.value() == pytest.approx(1.25)

    widget.set_loop_region(0.5, 1.5, enabled=True)
    assert widget._loop_region.isVisible()
    assert widget._loop_region.getRegion() == pytest.approx((0.5, 1.5))

    widget.set_loop_region(None, None, enabled=False)
    assert not widget._loop_region.isVisible()

    markers = [Marker(id=1, time_sec=0.3, label="M1"), Marker(id=2, time_sec=1.1, label="M2")]
    widget.set_markers(markers)
    assert len(widget._marker_lines) == 2

    widget.remove_marker(1)
    assert list(widget._marker_lines.keys()) == [2]
    widget.clear_markers()
    assert widget._marker_lines == {}


def test_transport_bar_controls_and_marker_selection(qtbot) -> None:
    bar = TransportBar()
    qtbot.addWidget(bar)
    assert not bar.play_button.isEnabled()
    bar.set_controls_enabled(True)
    assert bar.play_button.isEnabled()

    assert not hasattr(bar, "speed_slider")
    assert not hasattr(bar, "preset_buttons")
    assert not hasattr(bar, "speed_value_label")

    loop_states: list[bool] = []
    bar.loop_toggled.connect(loop_states.append)
    bar.loop_toggle_button.click()
    assert loop_states == [True]

    markers = [Marker(id=10, time_sec=0.5, label="M1"), Marker(id=20, time_sec=1.5, label="M2")]
    bar.set_markers(markers)
    assert bar.marker_list.count() == 2
    assert not bar.loop_markers_button.isEnabled()

    # Select 2 markers -> enables "Set Loop from 2 Markers"
    bar.marker_list.item(0).setSelected(True)
    bar.marker_list.item(1).setSelected(True)
    assert bar.loop_markers_button.isEnabled()

    paired: list[tuple[int, int]] = []
    bar.loop_from_markers_clicked.connect(lambda a, b: paired.append((a, b)))
    bar.loop_markers_button.click()
    assert paired == [(10, 20)]

    activated: list[int] = []
    bar.marker_activated.connect(activated.append)
    bar.marker_list.itemDoubleClicked.emit(bar.marker_list.item(0))
    assert activated == [10]


def test_main_window_end_to_end_flow(qtbot, stereo_sine_wav: Path, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    coord = StretchCoordinator(bin_dir=bin_dir)
    window = MainWindow(engine=engine, stretch_coordinator=coord)
    qtbot.addWidget(window)

    assert window.open_file(stereo_sine_wav) is True
    assert window.state.has_audio
    assert window.state.song.duration_sec == pytest.approx(2.0)

    # Play / Pause preserves playhead
    window.toggle_play_pause()
    assert window.state.is_playing
    assert window.engine.is_playing
    window.toggle_play_pause()
    assert not window.state.is_playing

    # Seek and drop markers, then set A/B loop from markers
    window.seek(0.40)
    window.drop_marker()
    window.seek(1.20)
    window.drop_marker()
    assert len(window.state.markers) == 2

    m1, m2 = window.state.markers
    window.set_loop_from_markers(m1.id, m2.id)
    window.toggle_loop()
    assert window.state.loop_enabled
    assert (window.state.loop_start_sec, window.state.loop_end_sec) == pytest.approx((0.40, 1.20))
    assert window.timeline._loop_region.isVisible()

    # Set A and B directly at playhead
    window.seek(0.25)
    window.set_loop_a()
    window.seek(1.50)
    window.set_loop_b()
    assert (window.state.loop_start_sec, window.state.loop_end_sec) == pytest.approx((0.25, 1.50))

    # Speed change triggers background stretch and swaps active audio buffer
    def fake_stretch(y, sr, rate):
        out_len = int(round(y.shape[0] / rate))
        return np.zeros((out_len, 2), dtype=np.float32)

    with patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=fake_stretch):
        window.set_speed(0.50)
        qtbot.waitUntil(lambda: window.engine.speed == pytest.approx(0.50), timeout=3000)

    assert window.state.speed == pytest.approx(0.50)
    assert window.engine.get_song_time() == pytest.approx(1.50)

    # Nudge playhead
    window.nudge_playhead(-0.50)
    assert window.state.playhead_sec == pytest.approx(1.00)

    # Stretch failure reverts state/Speed menu speed to engine speed
    window._on_stretch_failed(0.75, "rubberband missing")
    assert window.state.speed == pytest.approx(0.50)
    assert window._speed_actions[0.50].isChecked()
    assert not window._speed_actions[0.75].isChecked()

    window.close()


def test_loop_changes_during_playback_and_edge_cases(
    qtbot, stereo_sine_wav: Path, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    engine = AudioEngine(blocksize=64, stream_factory=lambda **kw: FakeStream(**kw))
    coord = StretchCoordinator(bin_dir=bin_dir)
    window = MainWindow(engine=engine, stretch_coordinator=coord)
    qtbot.addWidget(window)

    # Controls disabled until audio loads
    assert not window.transport.play_button.isEnabled()
    assert window.open_file(stereo_sine_wav) is True
    assert window.transport.play_button.isEnabled()

    # Start playing and simulate audio callbacks while modifying loop
    window.play()
    assert window.state.is_playing

    out = np.zeros((64, 2), dtype=np.float32)
    engine.fill_output(out)
    window.set_loop_a()
    engine.fill_output(out)
    window.seek(1.0)
    window.set_loop_b()
    window.toggle_loop()
    assert window.state.loop_enabled

    # Live preview and collapsed region drag snap back to valid MIN_LOOP_DURATION_SEC
    window._on_timeline_loop_preview(0.4, 1.2)
    assert window.engine.loop_sample_bounds == (
        int(0.4 * window.state.song.sample_rate),
        int(1.2 * window.state.song.sample_rate),
    )

    window.timeline._loop_region.setRegion((0.9, 0.9))
    window.timeline._loop_region.sigRegionChangeFinished.emit(window.timeline._loop_region)
    assert window.state.loop_end_sec > window.state.loop_start_sec
    assert window.timeline._loop_region.getRegion()[1] > window.timeline._loop_region.getRegion()[0]

    # Clear loop while playing
    window.clear_loop()
    assert not window.state.loop_enabled
    assert not window.timeline._loop_region.isVisible()

    # Poll timer detects end of playback safely on GUI thread
    engine.seek_song_time(1.999)
    engine.fill_output(np.zeros((512, 2), dtype=np.float32))
    assert not engine.is_playing
    window._on_poll_timer()
    assert not window.state.is_playing

    # Timeline set_playhead respects active drag
    window.timeline._playhead.moving = True
    window.timeline._playhead.setValue(0.33)
    window.timeline.set_playhead(1.50)
    assert window.timeline._playhead.value() == pytest.approx(0.33)
    window.timeline._playhead.moving = False

    # Audio device failure on play does not crash
    failing_engine = AudioEngine(stream_factory=lambda **_kw: (_ for _ in ()).throw(RuntimeError("No device")))
    w2 = MainWindow(engine=failing_engine, stretch_coordinator=StretchCoordinator(bin_dir=bin_dir))
    qtbot.addWidget(w2)
    assert w2.open_file(stereo_sine_wav) is True
    w2.play()
    assert not w2.state.is_playing

    w2.close()
    window.close()


def test_timeline_drag_signals_and_shortcuts(qtbot, stereo_sine_wav: Path, tmp_path: Path) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    sr = 16000
    audio = np.zeros((sr * 2, 2), dtype=np.float32)
    widget.set_waveform(PeakPyramid(audio, sr))
    widget.set_loop_region(0.2, 1.2, enabled=True)

    seeked: list[float] = []
    widget.playhead_seeked.connect(seeked.append)
    widget._playhead.setValue(0.8)
    assert seeked[-1] == pytest.approx(0.8)

    loop_dragged: list[tuple[float, float]] = []
    widget.loop_region_changed.connect(lambda a, b: loop_dragged.append((a, b)))
    widget._loop_region.setRegion((0.4, 1.4))
    widget._loop_region.sigRegionChangeFinished.emit(widget._loop_region)
    assert loop_dragged[-1] == pytest.approx((0.4, 1.4))

    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    coord = StretchCoordinator(bin_dir=tmp_path)
    window = MainWindow(engine=engine, stretch_coordinator=coord)
    qtbot.addWidget(window)
    assert window.open_file(stereo_sine_wav) is True

    # Verify shortcuts are wired
    shortcut_keys = {sc.key().toString(): sc for sc in window._shortcuts}
    shortcut_keys["Space"].activated.emit()
    assert window.state.is_playing
    shortcut_keys["Space"].activated.emit()
    assert not window.state.is_playing

    window.seek(0.5)
    shortcut_keys["S"].activated.emit()
    assert len(window.state.markers) == 1
    shortcut_keys["A"].activated.emit()
    window.seek(1.5)
    shortcut_keys["B"].activated.emit()
    shortcut_keys["L"].activated.emit()
    assert window.state.loop_enabled
    assert (window.state.loop_start_sec, window.state.loop_end_sec) == pytest.approx((0.5, 1.5))

    window.close()


def test_speed_menu_presets_precompile_on_load_and_lazy_075(
    qtbot, stereo_sine_wav: Path, tmp_path: Path
) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    coord = StretchCoordinator(bin_dir=bin_dir)
    window = MainWindow(engine=engine, stretch_coordinator=coord)
    qtbot.addWidget(window)

    # Speed dropdown sits next to View; actions disabled until audio loads.
    menu_titles = [a.text().replace("&", "") for a in window.menuBar().actions()]
    assert menu_titles.index("View") + 1 == menu_titles.index("Speed")
    assert [a.text() for a in window.speed_menu.actions()] == [
        "0.25x",
        "0.50x",
        "0.75x",
        "1.00x",
    ]
    assert all(not a.isEnabled() for a in window._speed_actions.values())
    assert window._speed_actions[1.00].isChecked()

    rates: list[float] = []

    def fake_stretch(y, sr, rate):
        rates.append(float(rate))
        out_len = int(round(y.shape[0] / rate))
        return np.zeros((out_len, 2), dtype=np.float32)

    with patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=fake_stretch):
        assert window.open_file(stereo_sine_wav) is True
        qtbot.waitUntil(
            lambda: {0.25, 0.50, 1.00}.issubset(set(coord.cached_speeds)), timeout=5000
        )

        # Only 0.50/0.25 were rendered at load (1.00 aliases the source);
        # 0.75 stays uncompiled until first selected.
        assert set(rates) == {0.50, 0.25}
        assert 0.75 not in coord.cached_speeds
        assert all(a.isEnabled() for a in window._speed_actions.values())

        # Cached presets switch instantly without re-rendering.
        window.set_speed(0.50)
        assert window.engine.speed == pytest.approx(0.50)
        assert rates.count(0.50) == 1
        assert window._speed_actions[0.50].isChecked()

        # 0.75 compiles lazily on first use, then is cached.
        window.set_speed(0.75)
        qtbot.waitUntil(lambda: window.engine.speed == pytest.approx(0.75), timeout=5000)
        assert 0.75 in rates
        assert coord.has_cached(0.75)

        # Menu action triggers the same preset switch (cache hit).
        window._speed_actions[0.25].trigger()
        assert window.engine.speed == pytest.approx(0.25)
        assert window._speed_actions[0.25].isChecked()
        assert rates.count(0.25) == 1

        window._speed_actions[1.00].trigger()
        assert window.engine.speed == pytest.approx(1.00)

    window.close()
