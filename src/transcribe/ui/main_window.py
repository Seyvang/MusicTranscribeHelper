"""Main application window connecting UI, state, time-stretching, and audio engine."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio.engine import AudioEngine
from transcribe.audio.loader import AudioLoadError, load_audio
from transcribe.audio.processor import StretchCoordinator, find_rubberband_executable
from transcribe.audio.tracks import TrackBuffer, TrackSet
from transcribe.state import AppState, SongMetadata
from transcribe.ui.timeline_widget import TimelineWidget
from transcribe.ui.transport_bar import TransportBar

AUDIO_FILE_FILTER = (
    "Audio Files (*.wav *.flac *.ogg *.mp3 *.m4a *.aac *.aiff *.aif);;"
    "All Files (*.*)"
)


class MainWindow(QMainWindow):
    """Primary desktop window for Stage 1 Core Player."""

    def __init__(
        self,
        engine: AudioEngine | None = None,
        stretch_coordinator: StretchCoordinator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SongTranscribe")
        self.resize(1100, 620)

        self.state = AppState()
        self.tracks = TrackSet()
        self.pyramid: PeakPyramid | None = None

        self.engine = engine or AudioEngine()
        self.stretch_coordinator = stretch_coordinator or StretchCoordinator(self)

        self.stretch_coordinator.stretch_started.connect(self._on_stretch_started)
        self.stretch_coordinator.stretch_ready.connect(self._on_stretch_ready)
        self.stretch_coordinator.stretch_failed.connect(self._on_stretch_failed)

        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.timeline = TimelineWidget(self)
        self.transport = TransportBar(self)
        layout.addWidget(self.timeline, stretch=1)
        layout.addWidget(self.transport)

        self._setup_menu_and_shortcuts()
        self._connect_ui_signals()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(30)
        self._poll_timer.timeout.connect(self._on_poll_timer)

        self._pending_slider_speed: float | None = None
        self._speed_debounce_timer = QTimer(self)
        self._speed_debounce_timer.setSingleShot(True)
        self._speed_debounce_timer.setInterval(120)
        self._speed_debounce_timer.timeout.connect(self._flush_debounced_speed)

        rb_path = find_rubberband_executable()
        if rb_path is None:
            self.statusBar().showMessage(
                "Ready (rubberband not found: 1.00x playback available; place rubberband.exe in bin/ for time-stretch)"
            )
        else:
            self.statusBar().showMessage(f"Ready (rubberband: {rb_path})")

    def _setup_menu_and_shortcuts(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.open_action = QAction("&Open Audio...", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.triggered.connect(self.open_file_dialog)
        file_menu.addAction(self.open_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        toolbar = self.addToolBar("File")
        toolbar.setMovable(False)
        toolbar.addAction(self.open_action)

        self._shortcuts: list[QShortcut] = []
        shortcut_specs = [
            (Qt.Key.Key_Space, self.toggle_play_pause),
            (Qt.Key.Key_S, self.drop_marker),
            (Qt.Key.Key_A, self.set_loop_a),
            (Qt.Key.Key_B, self.set_loop_b),
            (Qt.Key.Key_L, self.toggle_loop),
            (Qt.Key.Key_Left, lambda: self.nudge_playhead(-2.0)),
            (Qt.Key.Key_Right, lambda: self.nudge_playhead(2.0)),
            (Qt.Modifier.SHIFT | Qt.Key.Key_Left, lambda: self.nudge_playhead(-10.0)),
            (Qt.Modifier.SHIFT | Qt.Key.Key_Right, lambda: self.nudge_playhead(10.0)),
        ]
        for key, handler in shortcut_specs:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.ApplicationShortcut)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

    def _connect_ui_signals(self) -> None:
        self.timeline.playhead_seeked.connect(self.seek)
        self.timeline.loop_region_preview.connect(self._on_timeline_loop_preview)
        self.timeline.loop_region_changed.connect(self._on_timeline_loop_dragged)
        self.timeline.marker_clicked.connect(self.jump_to_marker)

        self.transport.play_pause_clicked.connect(self.toggle_play_pause)
        self.transport.stop_clicked.connect(self.stop)
        self.transport.speed_changed.connect(self._on_transport_speed_changed)
        self.transport.set_loop_a_clicked.connect(self.set_loop_a)
        self.transport.set_loop_b_clicked.connect(self.set_loop_b)
        self.transport.loop_toggled.connect(self.set_loop_enabled)
        self.transport.clear_loop_clicked.connect(self.clear_loop)
        self.transport.drop_marker_clicked.connect(self.drop_marker)
        self.transport.marker_activated.connect(self.jump_to_marker)
        self.transport.delete_marker_clicked.connect(self.delete_marker)
        self.transport.clear_markers_clicked.connect(self.clear_markers)
        self.transport.loop_from_markers_clicked.connect(self.set_loop_from_markers)

    def open_file_dialog(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            "",
            AUDIO_FILE_FILTER,
        )
        if path_str:
            self.open_file(path_str)

    def open_file(self, path: str | Path) -> bool:
        """Load an audio file, build peak pyramid, and initialize engine/UI."""
        try:
            loaded = load_audio(path)
        except AudioLoadError as exc:
            QMessageBox.warning(self, "Failed to Open Audio", str(exc))
            return False

        self.engine.pause()
        self._poll_timer.stop()
        self._speed_debounce_timer.stop()
        self._pending_slider_speed = None
        self.stretch_coordinator.cancel_pending()

        self.tracks.clear()
        self.tracks.add_track(TrackBuffer(name="Master", audio=loaded.audio))
        master_mix = self.tracks.mix()

        self.pyramid = PeakPyramid(master_mix, loaded.sample_rate)
        self.state.load_song(
            SongMetadata(
                file_path=loaded.file_path,
                sample_rate=loaded.sample_rate,
                num_frames=loaded.num_frames,
                channels=loaded.channels,
                duration_sec=loaded.duration_sec,
            )
        )
        self.engine.load_buffer(
            master_mix,
            sample_rate=loaded.sample_rate,
            duration_sec=loaded.duration_sec,
        )

        self.timeline.set_waveform(self.pyramid)
        self.transport.set_controls_enabled(True)
        self.transport.set_playing(False)
        self.transport.set_speed(self.state.speed)
        self.transport.set_stretching(False)
        self.transport.set_time(0.0, self.state.song.duration_sec)
        self.transport.set_loop_state(None, None, False)
        self.transport.set_markers([])

        self.setWindowTitle(f"SongTranscribe — {loaded.file_path.name}")
        self.statusBar().showMessage(
            f"Loaded {loaded.file_path.name} ({loaded.sample_rate} Hz, {loaded.duration_sec:.2f}s)"
        )
        return True

    def toggle_play_pause(self) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if not self.state.has_audio:
            return
        self.engine.seek_song_time(self.state.playhead_sec)
        try:
            self.engine.play()
        except Exception as exc:
            self.state.set_playing(False)
            self.transport.set_playing(False)
            self.statusBar().showMessage(f"Audio output error: {exc}", 6000)
            return
        self.state.set_playing(True)
        self.transport.set_playing(True)
        self._poll_timer.start()

    def pause(self) -> None:
        self.engine.pause()
        self._poll_timer.stop()
        if self.state.has_audio:
            self.state.set_playhead(self.engine.get_song_time())
        self.state.set_playing(False)
        self.transport.set_playing(False)
        self._sync_playhead_ui()

    def stop(self) -> None:
        self.engine.stop()
        self._poll_timer.stop()
        self.state.set_playing(False)
        target = (
            self.state.loop_start_sec
            if self.state.loop_enabled and self.state.loop_start_sec is not None
            else 0.0
        )
        self.state.set_playhead(target)
        self.transport.set_playing(False)
        self._sync_playhead_ui()

    def seek(self, time_sec: float) -> None:
        if not self.state.has_audio:
            return
        clamped = self.state.set_playhead(time_sec)
        self.engine.seek_song_time(clamped)
        self._sync_playhead_ui()

    def nudge_playhead(self, delta_sec: float) -> None:
        if not self.state.has_audio:
            return
        base_time = self.engine.get_song_time() if self.state.is_playing else self.state.playhead_sec
        self.seek(base_time + delta_sec)

    def _on_transport_speed_changed(self, speed: float) -> None:
        if self.transport.speed_slider.isSliderDown():
            if not self.state.has_audio:
                return
            clamped = self.state.set_speed(speed)
            self._pending_slider_speed = clamped
            self._speed_debounce_timer.start()
            return
        self._speed_debounce_timer.stop()
        self._pending_slider_speed = None
        self.set_speed(speed)

    def _flush_debounced_speed(self) -> None:
        if self._pending_slider_speed is not None:
            speed = self._pending_slider_speed
            self._pending_slider_speed = None
            self.set_speed(speed)

    def set_speed(self, speed: float) -> None:
        if not self.state.has_audio:
            self.transport.set_speed(self.state.speed)
            return
        clamped = self.state.set_speed(speed)
        self.transport.set_speed(clamped)
        master_mix = self.tracks.mix()
        self.stretch_coordinator.request_stretch(
            master_mix,
            self.state.song.sample_rate,
            clamped,
        )

    def set_loop_a(self) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        self.state.set_loop_start()
        self._sync_loop_state()

    def set_loop_b(self) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        self.state.set_loop_end()
        self._sync_loop_state()

    def set_loop_enabled(self, enabled: bool) -> None:
        if not self.state.has_audio:
            self.transport.set_loop_state(None, None, False)
            return
        self.state.set_loop_enabled(enabled)
        self._sync_loop_state()

    def toggle_loop(self) -> None:
        self.set_loop_enabled(not self.state.loop_enabled)

    def clear_loop(self) -> None:
        self.state.clear_loop()
        self._sync_loop_state()

    def _on_timeline_loop_preview(self, start_sec: float, end_sec: float) -> None:
        if not self.state.has_audio:
            return
        self.state.set_loop_bounds(start_sec, end_sec)
        self.engine.set_loop(
            self.state.loop_enabled,
            self.state.loop_start_sec,
            self.state.loop_end_sec,
        )
        self.transport.set_loop_state(
            self.state.loop_start_sec,
            self.state.loop_end_sec,
            self.state.loop_enabled,
        )

    def _on_timeline_loop_dragged(self, start_sec: float, end_sec: float) -> None:
        if not self.state.has_audio:
            return
        self.state.set_loop_bounds(start_sec, end_sec)
        self._sync_loop_state()

    def drop_marker(self) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        self.state.drop_marker()
        self._sync_markers_ui()

    def jump_to_marker(self, marker_id: int) -> None:
        marker = self.state.get_marker(marker_id)
        if marker is not None:
            self.seek(marker.time_sec)

    def delete_marker(self, marker_id: int) -> None:
        if self.state.remove_marker(marker_id):
            self._sync_markers_ui()

    def clear_markers(self) -> None:
        self.state.clear_markers()
        self._sync_markers_ui()

    def set_loop_from_markers(self, marker_id_a: int, marker_id_b: int) -> None:
        if not self.state.has_audio:
            return
        try:
            self.state.set_loop_from_markers(marker_id_a, marker_id_b)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 4000)
            return
        self._sync_loop_state()

    def _sync_playhead_ui(self) -> None:
        self.timeline.set_playhead(self.state.playhead_sec)
        self.transport.set_time(self.state.playhead_sec, self.state.song.duration_sec)

    def _sync_loop_state(self) -> None:
        self.engine.set_loop(
            self.state.loop_enabled,
            self.state.loop_start_sec,
            self.state.loop_end_sec,
        )
        self.timeline.set_loop_region(
            self.state.loop_start_sec,
            self.state.loop_end_sec,
            self.state.loop_enabled,
        )
        self.transport.set_loop_state(
            self.state.loop_start_sec,
            self.state.loop_end_sec,
            self.state.loop_enabled,
        )

    def _sync_markers_ui(self) -> None:
        self.timeline.set_markers(self.state.markers)
        self.transport.set_markers(self.state.markers)

    def _on_poll_timer(self) -> None:
        if not self.state.is_playing:
            return
        if not self.engine.is_playing:
            self._on_playback_ended()
            return
        self.state.set_playhead(self.engine.get_song_time())
        self._sync_playhead_ui()

    def _on_playback_ended(self) -> None:
        self._poll_timer.stop()
        self.state.set_playing(False)
        self.state.set_playhead(self.state.song.duration_sec)
        self.transport.set_playing(False)
        self._sync_playhead_ui()

    def _on_stretch_started(self, speed: float) -> None:
        self.transport.set_stretching(True)
        self.statusBar().showMessage(f"Time-stretching audio to {speed:.2f}x...")

    def _on_stretch_ready(self, speed: float, audio: object) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        self.engine.set_active_audio(audio, speed=speed, song_time=self.state.playhead_sec)
        self.transport.set_stretching(False)
        self.statusBar().showMessage(f"Playback speed: {speed:.2f}x", 3000)

    def _on_stretch_failed(self, speed: float, error_msg: str) -> None:
        actual_speed = self.engine.speed
        self.state.set_speed(actual_speed)
        self.transport.set_speed(actual_speed)
        self.transport.set_stretching(False, "Stretch failed")
        self.statusBar().showMessage(error_msg, 6000)

    def closeEvent(self, event: object) -> None:
        self._poll_timer.stop()
        self._speed_debounce_timer.stop()
        self.stretch_coordinator.cancel_pending()
        self.engine.close()
        self.stretch_coordinator.wait_for_done(2000)
        super().closeEvent(event)
