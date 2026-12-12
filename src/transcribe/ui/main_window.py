"""Main application window connecting UI, state, time-stretching, and audio engine."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

import numpy as np

from transcribe.analysis.spectrogram import analyze_range, analyze_window, midi_to_freq, midi_to_name
from transcribe.analysis.tempo import (
    KeySignature,
    TempoSegment,
    TempoSettings,
    TimeSignature,
)
from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio.engine import AudioEngine
from transcribe.audio.eq import EqCoordinator, EqSettings
from transcribe.audio.loader import AudioLoadError, load_audio
from transcribe.audio.processor import (
    PitchCoordinator,
    PitchSettings,
    StretchCoordinator,
    find_rubberband_executable,
)
from transcribe.audio.tracks import TrackBuffer, TrackSet
from transcribe.session import read_session, restore_session, snapshot_session, write_session
from transcribe.state import (
    DEFAULT_SPEED,
    PRECOMPILE_SPEEDS,
    SPEED_PRESETS,
    AppState,
    SongMetadata,
)
from transcribe.ui.eq_panel import EqPanel
from transcribe.ui.piano_widget import PianoSpectrogramWidget
from transcribe.ui.tempo_panel import TempoPanel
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
        eq_coordinator: EqCoordinator | None = None,
        pitch_coordinator: PitchCoordinator | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("SongTranscribe")
        self.resize(1100, 800)

        self.state = AppState()
        self.tracks = TrackSet()
        self.pyramid: PeakPyramid | None = None
        self._master_audio: np.ndarray | None = None
        self._eq_mix: np.ndarray | None = None
        self._pitch_mix: np.ndarray | None = None
        self._analysis_audio: np.ndarray | None = None
        self._current_mix: np.ndarray | None = None
        self._precompiling = False
        self._precompile_failures: list[tuple[float, str]] = []
        self._eq_settings = EqSettings()
        self._pitch_settings = PitchSettings()
        self._spectrogram_poll_count = 0

        self.engine = engine or AudioEngine()
        self.stretch_coordinator = stretch_coordinator or StretchCoordinator(self)
        self.eq_coordinator = eq_coordinator or EqCoordinator(self)
        self.pitch_coordinator = pitch_coordinator or PitchCoordinator(self)

        self.stretch_coordinator.stretch_started.connect(self._on_stretch_started)
        self.stretch_coordinator.stretch_ready.connect(self._on_stretch_ready)
        self.stretch_coordinator.stretch_failed.connect(self._on_stretch_failed)
        self.stretch_coordinator.precompile_started.connect(self._on_precompile_started)
        self.stretch_coordinator.precompile_failed.connect(self._on_precompile_failed)
        self.stretch_coordinator.precompile_finished.connect(self._on_precompile_finished)
        self.eq_coordinator.eq_started.connect(self._on_eq_started)
        self.eq_coordinator.eq_ready.connect(self._on_eq_ready)
        self.eq_coordinator.eq_failed.connect(self._on_eq_failed)
        self.pitch_coordinator.pitch_started.connect(self._on_pitch_started)
        self.pitch_coordinator.pitch_ready.connect(self._on_pitch_ready)
        self.pitch_coordinator.pitch_failed.connect(self._on_pitch_failed)

        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.timeline = TimelineWidget(self)
        self.piano_spectrogram = PianoSpectrogramWidget(self)
        self.eq_panel = EqPanel()
        self.eq_panel.setWindowFlags(Qt.WindowType.Window)
        self.eq_panel.setWindowTitle("EQ Isolation")
        self.eq_panel.resize(720, 230)
        self.tempo_panel = TempoPanel()
        self.tempo_panel.setWindowFlags(Qt.WindowType.Window)
        self.tempo_panel.setWindowTitle("Tempo, Key & Pitch")
        self.tempo_panel.resize(720, 360)
        self.transport = TransportBar(self)
        layout.addWidget(self.timeline, stretch=1)
        layout.addWidget(self.piano_spectrogram)
        layout.addWidget(self.transport)

        self._setup_menu_and_shortcuts()
        self._connect_ui_signals()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(30)
        self._poll_timer.timeout.connect(self._on_poll_timer)

        self._pending_eq_settings: EqSettings | None = None
        self._eq_debounce_timer = QTimer(self)
        self._eq_debounce_timer.setSingleShot(True)
        self._eq_debounce_timer.setInterval(180)
        self._eq_debounce_timer.timeout.connect(self._flush_debounced_eq)

        self._pending_pitch_settings: PitchSettings | None = None
        self._pitch_debounce_timer = QTimer(self)
        self._pitch_debounce_timer.setSingleShot(True)
        self._pitch_debounce_timer.setInterval(180)
        self._pitch_debounce_timer.timeout.connect(self._flush_debounced_pitch)

        # Per-song session autosave (debounced; also flushed on close/open).
        self._session_save_timer = QTimer(self)
        self._session_save_timer.setSingleShot(True)
        self._session_save_timer.setInterval(400)
        self._session_save_timer.timeout.connect(self._save_current_session)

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

        view_menu = self.menuBar().addMenu("&View")
        self._piano_action = QAction("Piano Spectrogram", self)
        self._piano_action.setCheckable(True)
        self._piano_action.setChecked(True)
        self._piano_action.toggled.connect(self.piano_spectrogram.setVisible)
        view_menu.addAction(self._piano_action)

        self.speed_menu = self.menuBar().addMenu("&Speed")
        self.speed_menu.setToolTipsVisible(True)
        self._speed_action_group = QActionGroup(self)
        self._speed_action_group.setExclusive(True)
        self._speed_actions: dict[float, QAction] = {}
        for preset in SPEED_PRESETS:
            action = QAction(f"{preset:.2f}x", self)
            action.setCheckable(True)
            action.setToolTip("Precompiled at load" if preset in PRECOMPILE_SPEEDS else "Compiled on first use")
            action.triggered.connect(lambda _checked=False, s=preset: self.set_speed(s))
            self._speed_action_group.addAction(action)
            self.speed_menu.addAction(action)
            self._speed_actions[preset] = action
        self._sync_speed_menu(DEFAULT_SPEED)
        self._set_speed_actions_enabled(False)

        self.tempo_menu = self.menuBar().addMenu("&Tempo")
        self._tempo_panel_action = QAction("Tempo, Key & Pitch Panel", self)
        self._tempo_panel_action.setCheckable(True)
        self._tempo_panel_action.setChecked(False)
        self._tempo_panel_action.toggled.connect(self.tempo_panel.setVisible)
        self.tempo_menu.addAction(self._tempo_panel_action)

        self.eq_menu = self.menuBar().addMenu("&EQ")
        self._eq_panel_action = QAction("EQ Isolation Panel", self)
        self._eq_panel_action.setCheckable(True)
        self._eq_panel_action.setChecked(False)
        self._eq_panel_action.toggled.connect(self.eq_panel.setVisible)
        self.eq_menu.addAction(self._eq_panel_action)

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
            (Qt.Key.Key_T, self.tap_tempo),
            (Qt.Key.Key_D, self.set_downbeat_at_playhead),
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
        self.timeline.downbeat_changed.connect(self._on_timeline_downbeat_changed)

        self.transport.play_pause_clicked.connect(self.toggle_play_pause)
        self.transport.stop_clicked.connect(self.stop)
        self.transport.set_loop_a_clicked.connect(self.set_loop_a)
        self.transport.set_loop_b_clicked.connect(self.set_loop_b)
        self.transport.loop_toggled.connect(self.set_loop_enabled)
        self.transport.clear_loop_clicked.connect(self.clear_loop)
        self.transport.drop_marker_clicked.connect(self.drop_marker)
        self.transport.marker_activated.connect(self.jump_to_marker)
        self.transport.delete_marker_clicked.connect(self.delete_marker)
        self.transport.clear_markers_clicked.connect(self.clear_markers)
        self.transport.loop_from_markers_clicked.connect(self.set_loop_from_markers)

        self.eq_panel.settings_changed.connect(self._on_eq_settings_changed)
        self.eq_panel.preset_selected.connect(self._on_eq_preset_selected)
        self.eq_panel.visibility_changed.connect(self._on_eq_panel_visibility_changed)

        self.tempo_panel.sections_changed.connect(self._on_tempo_sections_changed)
        self.tempo_panel.section_seek_requested.connect(self.seek)
        self.tempo_panel.pitch_changed.connect(self._on_pitch_settings_changed)
        self.tempo_panel.visibility_changed.connect(self._on_tempo_panel_visibility_changed)
        self.piano_spectrogram.top_n_changed.connect(
            lambda _n: self.piano_spectrogram.refresh_peaks()
        )
        self.piano_spectrogram.use_loop_region_toggled.connect(
            lambda _checked: self._refresh_spectrogram()
        )
        self.piano_spectrogram.note_selected.connect(self._on_piano_note_selected)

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

        # Persist the previous song's session before resetting any state.
        self._flush_session_save()

        self.engine.pause()
        self._poll_timer.stop()
        self._eq_debounce_timer.stop()
        self._pending_eq_settings = None
        self._pitch_debounce_timer.stop()
        self._pending_pitch_settings = None
        self._pitch_settings = PitchSettings()
        self.stretch_coordinator.cancel_pending()
        self.stretch_coordinator.clear_cache()
        self.eq_coordinator.cancel_pending()
        self.pitch_coordinator.cancel_pending()
        self._current_mix = None
        self._precompiling = False
        self._precompile_failures = []

        self._master_audio = np.ascontiguousarray(loaded.audio, dtype=np.float32)
        self._analysis_audio = self._master_audio
        self._eq_mix = self._master_audio
        self._pitch_mix = self._master_audio
        self.tracks.clear()
        self.tracks.add_track(TrackBuffer(name="Master", audio=self._master_audio))
        master_mix = self._master_audio
        self._current_mix = master_mix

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
        self.eq_panel.set_controls_enabled(True)
        self.eq_panel.set_settings(self._eq_settings, emit_signal=False)
        self.tempo_panel.set_controls_enabled(True)
        self.tempo_panel.set_custom_time_signatures(())
        self.tempo_panel.set_sections(
            self.state.tempo_segments,
            show_grid=self.state.show_grid,
            snap_mode=self.state.snap_mode,
            emit_signal=False,
        )
        self.tempo_panel.set_pitch_settings(self._pitch_settings, emit_signal=False)
        self.tempo_panel.set_playhead_position(0.0)
        self._sync_tempo_grid_to_timeline()
        self.piano_spectrogram.clear()
        self.transport.set_controls_enabled(True)
        self.transport.set_playing(False)
        self._sync_speed_menu(self.state.speed)
        self._set_speed_actions_enabled(True)
        self.transport.set_time(0.0, self.state.song.duration_sec)
        self.transport.set_loop_state(None, None, False)
        self.transport.set_markers([])

        restored_summary = self._restore_saved_session()

        self.setWindowTitle(f"SongTranscribe — {loaded.file_path.name}")
        loaded_message = (
            f"Loaded {loaded.file_path.name} ({loaded.sample_rate} Hz, {loaded.duration_sec:.2f}s)"
        )
        if restored_summary:
            loaded_message += f" — restored session: {restored_summary}"
        self.statusBar().showMessage(loaded_message)
        self._request_eq(self._eq_settings)
        self._refresh_spectrogram()
        return True

    # --- Per-song session persistence (sidecar JSON next to the audio file) ---

    def _schedule_session_save(self) -> None:
        """Debounce an autosave of the current song's session."""
        if self.state.has_audio and self.state.song.file_path is not None:
            self._session_save_timer.start()

    def _save_current_session(self) -> None:
        if not self.state.has_audio or self.state.song.file_path is None:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        data = snapshot_session(self.state)
        # Persist the latest requested pitch (applied or still debounced).
        pitch = self._pending_pitch_settings or self._pitch_settings
        data["pitch_semitones"] = pitch.semitones
        data["pitch_cents"] = pitch.cents
        data["custom_time_signatures"] = [
            ts.name for ts in self.tempo_panel.custom_time_signatures()
        ]
        try:
            write_session(self.state.song.file_path, data)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save session for this song: {exc}", 6000)

    def _flush_session_save(self) -> None:
        self._session_save_timer.stop()
        self._save_current_session()

    def _restore_saved_session(self) -> str | None:
        """Restore the sidecar session matched to the just-loaded song, if any."""
        audio_path = self.state.song.file_path
        if audio_path is None:
            return None
        data = read_session(
            audio_path,
            sample_rate=self.state.song.sample_rate,
            duration_sec=self.state.song.duration_sec,
        )
        if data is None:
            return None
        restore_session(self.state, data)

        raw_customs = data.get("custom_time_signatures")
        if isinstance(raw_customs, list):
            parsed_customs: list[TimeSignature] = []
            for name in raw_customs:
                try:
                    parsed_customs.append(TimeSignature.from_name(str(name)))
                except (TypeError, ValueError):
                    continue
            self.tempo_panel.set_custom_time_signatures(parsed_customs)

        self._pitch_settings = PitchSettings(
            semitones=self.state.pitch_semitones, cents=self.state.pitch_cents
        )
        self.tempo_panel.set_sections(
            self.state.tempo_segments,
            show_grid=self.state.show_grid,
            snap_mode=self.state.snap_mode,
            emit_signal=False,
        )
        self.tempo_panel.set_pitch_settings(self._pitch_settings, emit_signal=False)
        self._sync_tempo_grid_to_timeline()
        self._sync_speed_menu(self.state.speed)
        self._sync_markers_ui()
        self._sync_loop_state()
        if self.state.playhead_sec > 0.0:
            self.seek(self.state.playhead_sec)
        else:
            self._sync_playhead_ui()

        parts = [f"{len(self.state.markers)} marker(s)", f"{self.state.speed:.2f}x"]
        if not self._pitch_settings.is_zero:
            parts.append(self._pitch_settings.description)
        if self.state.musical_key is not None:
            parts.append(self.state.musical_key.name)
        return ", ".join(parts)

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
        self._refresh_spectrogram()
        self._schedule_session_save()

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
        self._refresh_spectrogram()
        self._schedule_session_save()

    def seek(self, time_sec: float) -> None:
        if not self.state.has_audio:
            return
        clamped = self.state.set_playhead(time_sec)
        self.engine.seek_song_time(clamped)
        self._sync_playhead_ui()
        if not self.state.is_playing:
            self._refresh_spectrogram()
        self._schedule_session_save()

    def nudge_playhead(self, delta_sec: float) -> None:
        if not self.state.has_audio:
            return
        base_time = self.engine.get_song_time() if self.state.is_playing else self.state.playhead_sec
        self.seek(base_time + delta_sec)

    def set_speed(self, speed: float) -> None:
        """Switch to a speed preset (snapped via AppState), using the cache when hit."""
        if not self.state.has_audio:
            self._sync_speed_menu(self.state.speed)
            return
        clamped = self.state.set_speed(speed)
        self._sync_speed_menu(clamped)
        source = self._current_mix
        if source is None:
            source = self.tracks.mix()
            self._current_mix = source
        self.stretch_coordinator.request_stretch(
            source,
            self.state.song.sample_rate,
            clamped,
        )
        self._schedule_session_save()

    def _sync_speed_menu(self, speed: float) -> None:
        if not hasattr(self, "_speed_actions") or not self._speed_actions:
            return
        nearest = min(self._speed_actions, key=lambda preset: abs(preset - speed))
        self._speed_action_group.blockSignals(True)
        try:
            self._speed_actions[nearest].setChecked(True)
        finally:
            self._speed_action_group.blockSignals(False)

    def _set_speed_actions_enabled(self, enabled: bool) -> None:
        if not hasattr(self, "_speed_actions"):
            return
        for action in self._speed_actions.values():
            action.setEnabled(enabled)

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
        self.state.set_loop_bounds(start_sec, end_sec, snap=True)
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
        self._schedule_session_save()

    def _on_timeline_loop_dragged(self, start_sec: float, end_sec: float) -> None:
        if not self.state.has_audio:
            return
        self.state.set_loop_bounds(start_sec, end_sec, snap=True)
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
        self.tempo_panel.set_playhead_position(self.state.playhead_sec)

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
        if self.piano_spectrogram.use_loop_region:
            self._refresh_spectrogram()
        self._schedule_session_save()

    def _sync_markers_ui(self) -> None:
        self.timeline.set_markers(self.state.markers)
        self.transport.set_markers(self.state.markers)
        self._schedule_session_save()

    # --- Stage 3 EQ isolation ---

    def apply_eq_settings(self, settings: EqSettings) -> None:
        """Apply EQ settings immediately (cancels any debounced slider change)."""
        self._eq_debounce_timer.stop()
        self._pending_eq_settings = None
        self.eq_panel.set_settings(settings, emit_signal=False)
        self._request_eq(settings)

    def apply_eq_preset(self, name: str) -> bool:
        """Apply a named EQ preset immediately; False when the name is unknown."""
        return self.eq_panel.apply_preset(name)

    def _on_eq_settings_changed(self, settings: object) -> None:
        if not isinstance(settings, EqSettings) or not self.state.has_audio:
            return
        self._pending_eq_settings = settings
        self._eq_debounce_timer.start()

    def _on_eq_preset_selected(self, _name: str) -> None:
        self._eq_debounce_timer.stop()
        pending = self._pending_eq_settings
        self._pending_eq_settings = None
        self._request_eq(pending if pending is not None else self.eq_panel.settings())

    def _flush_debounced_eq(self) -> None:
        pending = self._pending_eq_settings
        self._pending_eq_settings = None
        if pending is not None:
            self._request_eq(pending)

    def _request_eq(self, settings: EqSettings) -> None:
        if not self.state.has_audio or self._master_audio is None:
            return
        self.eq_coordinator.request_eq(
            self._master_audio, self.state.song.sample_rate, settings
        )

    def _on_eq_panel_visibility_changed(self, visible: bool) -> None:
        if not hasattr(self, "_eq_panel_action"):
            return
        self._eq_panel_action.blockSignals(True)
        try:
            self._eq_panel_action.setChecked(bool(visible))
        finally:
            self._eq_panel_action.blockSignals(False)

    def _on_eq_started(self, _settings: object) -> None:
        self.statusBar().showMessage("Applying EQ isolation...")

    def _on_eq_ready(
        self, settings: object, bass: object, mid: object, treble: object
    ) -> None:
        if not self.state.has_audio or self._master_audio is None:
            return
        if not isinstance(settings, EqSettings):
            return
        self._eq_settings = settings
        sr = self.state.song.sample_rate

        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())

        if settings.is_flat:
            self.tracks.clear()
            self.tracks.add_track(TrackBuffer(name="Master", audio=self._master_audio))
            self.timeline.set_band_waveforms(None)
            label = "Flat (EQ bypassed)"
        else:
            bands = (
                np.ascontiguousarray(np.asarray(bass, dtype=np.float32)),
                np.ascontiguousarray(np.asarray(mid, dtype=np.float32)),
                np.ascontiguousarray(np.asarray(treble, dtype=np.float32)),
            )
            gains = settings.effective_linear_gains()
            self.tracks.clear()
            for name, band, gain, muted, solo in zip(
                ("Bass", "Mid", "Treble"), bands, gains, settings.muted, settings.solo
            ):
                self.tracks.add_track(
                    TrackBuffer(name=name, audio=band, gain=gain, mute=muted, solo=solo)
                )
            self.timeline.set_band_waveforms(
                {
                    name: PeakPyramid(band, sr)
                    for name, band in zip(("Bass", "Mid", "Treble"), bands)
                }
            )
            label = (
                f"EQ: Bass {settings.gains_db[0]:+.0f} dB / "
                f"Mid {settings.gains_db[1]:+.0f} dB / Treble {settings.gains_db[2]:+.0f} dB"
            )

        mix = self.tracks.mix()
        self._eq_mix = mix
        self.statusBar().showMessage(label, 3000)
        # Pitch sits between EQ and time-stretch: re-apply the current pitch
        # shift to the new mix, and _on_pitch_ready re-applies the speed and
        # precompiles (the stretch cache invalidates on the new source).
        # Zero pitch shift resolves synchronously, preserving the old flow.
        self._request_pitch(self._pitch_settings)

    def _on_eq_failed(self, _settings: object, error_msg: str) -> None:
        self.eq_panel.set_settings(self._eq_settings, emit_signal=False)
        self.statusBar().showMessage(f"EQ failed: {error_msg}", 6000)

    # --- Stage 2 tempo grid, key & pitch shift ---

    def set_tempo_settings(self, settings: TempoSettings) -> None:
        """Apply tempo grid settings immediately (BPM, signature, downbeat, snap)."""
        if not isinstance(settings, TempoSettings):
            return
        self.tempo_panel.set_tempo_settings(settings, emit_signal=False)
        self._apply_tempo_settings(settings)

    def set_musical_key(self, key: KeySignature | None) -> None:
        """Define (or clear) the song's key for display/scale reference."""
        self.tempo_panel.set_key(key, emit_signal=False)
        self.state.set_key(key)
        self._schedule_session_save()

    def apply_pitch_settings(self, settings: PitchSettings) -> None:
        """Apply pitch settings immediately (cancels any debounced slider change)."""
        if not isinstance(settings, PitchSettings):
            return
        self._pitch_debounce_timer.stop()
        self._pending_pitch_settings = None
        self.tempo_panel.set_pitch_settings(settings, emit_signal=False)
        self._request_pitch(settings)

    def set_pitch_shift(self, semitones: int, cents: float = 0.0) -> None:
        """Pitch-shift by semitones/cents (-12..+12 st, ±100 cents), applied now."""
        self.apply_pitch_settings(PitchSettings(semitones=int(semitones), cents=float(cents)))

    def tap_tempo(self, timestamp: float | None = None) -> float | None:
        """Register a tap-tempo tap (button or ``T``); returns locked BPM if any."""
        if not self.state.has_audio:
            return None
        return self.tempo_panel.tap_tempo(timestamp)

    def set_downbeat_at_playhead(self) -> None:
        """Move the active section's start to the playhead (Beat 1 for section 0)."""
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
            self.tempo_panel.set_playhead_position(self.state.playhead_sec)
        self.tempo_panel.set_active_segment_start_at_playhead()
        start = self.state.segment_at(self.state.playhead_sec).start_sec
        label = "Downbeat (Beat 1)" if start == self.state.downbeat_sec else "Section start"
        self.statusBar().showMessage(f"{label} anchored at {start:.2f}s", 3000)

    def nudge_downbeat(self, beats: int) -> None:
        """Shift the active section's start by ``beats`` of its own beats."""
        if not self.state.has_audio:
            return
        self.tempo_panel.nudge_active_segment(int(beats))

    def _apply_tempo_settings(self, settings: TempoSettings) -> None:
        self.state.apply_tempo_settings(settings)
        self.tempo_panel.set_downbeat(self.state.downbeat_sec)
        self._sync_tempo_grid_to_timeline()

    def _sync_tempo_grid_to_timeline(self) -> None:
        self.timeline.set_tempo_grid(
            self.state.tempo_map if self.state.show_grid else None
        )
        self._schedule_session_save()

    def _on_tempo_sections_changed(
        self, segments: object, show_grid: object, snap_mode: object
    ) -> None:
        if not isinstance(segments, (list, tuple)) or not all(
            isinstance(seg, TempoSegment) for seg in segments
        ):
            return
        self.state.set_tempo_segments(list(segments))
        self.state.set_show_grid(bool(show_grid))
        self.state.set_snap_mode(str(snap_mode))
        self.tempo_panel.set_downbeat(self.state.downbeat_sec)
        self._sync_tempo_grid_to_timeline()

    def _on_timeline_downbeat_changed(self, downbeat_sec: float) -> None:
        if not self.state.has_audio:
            return
        self.state.set_downbeat(float(downbeat_sec))
        self.tempo_panel.set_downbeat(self.state.downbeat_sec)
        self._sync_tempo_grid_to_timeline()

    def _on_pitch_settings_changed(self, settings: object) -> None:
        if not isinstance(settings, PitchSettings) or not self.state.has_audio:
            return
        self._pending_pitch_settings = settings
        self._pitch_debounce_timer.start()

    def _flush_debounced_pitch(self) -> None:
        pending = self._pending_pitch_settings
        self._pending_pitch_settings = None
        if pending is not None:
            self._request_pitch(pending)

    def _request_pitch(self, settings: PitchSettings) -> None:
        if not self.state.has_audio or self._eq_mix is None:
            self._pitch_settings = settings
            self.state.set_pitch(settings.semitones, settings.cents)
            return
        self.pitch_coordinator.request_pitch(self._eq_mix, self.state.song.sample_rate, settings)

    def _on_tempo_panel_visibility_changed(self, visible: bool) -> None:
        if not hasattr(self, "_tempo_panel_action"):
            return
        self._tempo_panel_action.blockSignals(True)
        try:
            self._tempo_panel_action.setChecked(bool(visible))
        finally:
            self._tempo_panel_action.blockSignals(False)

    def _on_pitch_started(self, _settings: object) -> None:
        self.statusBar().showMessage("Pitch-shifting audio...")

    def _on_pitch_ready(self, settings: object, audio: object) -> None:
        if not self.state.has_audio or self._master_audio is None:
            return
        if not isinstance(settings, PitchSettings):
            return
        previous = self._pitch_settings
        self._pitch_settings = settings
        self.state.set_pitch(settings.semitones, settings.cents)
        sr = self.state.song.sample_rate

        pitched = np.ascontiguousarray(np.asarray(audio, dtype=np.float32))
        self._pitch_mix = pitched
        # Spectrogram analyzes the pitched (unstretched) mix, so piano peaks
        # reflect what is actually heard at the shifted pitch.
        self._analysis_audio = pitched
        self._current_mix = pitched
        # The pitched buffer is a new stretch source: adoption in the
        # coordinator clears the old speed cache. Re-apply the current speed
        # (0.75x is compiled lazily here), then precompile load-time presets.
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        if abs(self.state.speed - 1.0) < 1e-6:
            self.engine.set_active_audio(pitched, speed=1.0, song_time=self.state.playhead_sec)
        else:
            self.stretch_coordinator.request_stretch(pitched, sr, self.state.speed)
        self.stretch_coordinator.request_precompile(pitched, sr, PRECOMPILE_SPEEDS)
        if settings != previous:
            self.statusBar().showMessage(f"Pitch shift: {settings.description}", 3000)
        self._refresh_spectrogram()
        self._schedule_session_save()

    def _on_pitch_failed(self, _settings: object, error_msg: str) -> None:
        self.tempo_panel.set_pitch_settings(self._pitch_settings, emit_signal=False)
        self.statusBar().showMessage(f"Pitch shift failed: {error_msg}", 6000)
        self._schedule_session_save()

    # --- Stage 3 piano spectrogram ---

    def _refresh_spectrogram(self) -> None:
        audio = self._analysis_audio
        if not self.state.has_audio or audio is None or audio.size == 0:
            self.piano_spectrogram.clear()
            return
        sr = self.state.song.sample_rate
        if self.piano_spectrogram.use_loop_region and self.state.has_valid_loop:
            spectrum = analyze_range(
                audio,
                sr,
                float(self.state.loop_start_sec or 0.0),
                float(self.state.loop_end_sec or 0.0),
            )
        else:
            center = (
                self.engine.get_song_time() if self.state.is_playing else self.state.playhead_sec
            )
            spectrum = analyze_window(audio, sr, center)
        self.piano_spectrogram.set_spectrum(spectrum)

    def _on_piano_note_selected(self, midi: int) -> None:
        self.statusBar().showMessage(
            f"{midi_to_name(midi)} — MIDI {midi}, {midi_to_freq(midi):.1f} Hz", 4000
        )

    def _on_poll_timer(self) -> None:
        if not self.state.is_playing:
            return
        if not self.engine.is_playing:
            self._on_playback_ended()
            return
        self.state.set_playhead(self.engine.get_song_time())
        self._sync_playhead_ui()
        self._spectrogram_poll_count += 1
        if self._spectrogram_poll_count % 20 == 0:
            self._refresh_spectrogram()

    def _on_playback_ended(self) -> None:
        self._poll_timer.stop()
        self.state.set_playing(False)
        self.state.set_playhead(self.state.song.duration_sec)
        self.transport.set_playing(False)
        self._sync_playhead_ui()

    def _on_stretch_started(self, speed: float) -> None:
        self.statusBar().showMessage(f"Time-stretching audio to {speed:.2f}x...")

    def _on_stretch_ready(self, speed: float, audio: object) -> None:
        if not self.state.has_audio:
            return
        if self.state.is_playing:
            self.state.set_playhead(self.engine.get_song_time())
        self.engine.set_active_audio(audio, speed=speed, song_time=self.state.playhead_sec)
        self.statusBar().showMessage(f"Playback speed: {speed:.2f}x", 3000)

    def _on_stretch_failed(self, speed: float, error_msg: str) -> None:
        actual_speed = self.engine.speed
        self.state.set_speed(actual_speed)
        self._sync_speed_menu(actual_speed)
        self.statusBar().showMessage(error_msg, 6000)
        self._schedule_session_save()

    def _on_precompile_started(self, speeds: object) -> None:
        self._precompiling = True
        self._precompile_failures = []
        try:
            labels = ", ".join(f"{float(s):.2f}x" for s in speeds)  # type: ignore[arg-type]
        except TypeError:
            labels = ""
        if labels:
            self.statusBar().showMessage(f"Precompiling speeds {labels}...")

    def _on_precompile_failed(self, speed: float, error_msg: str) -> None:
        self._precompile_failures.append((float(speed), error_msg))

    def _on_precompile_finished(self) -> None:
        was_precompiling = self._precompiling
        self._precompiling = False
        if not was_precompiling and not self._precompile_failures:
            return
        if self._precompile_failures:
            speeds = ", ".join(f"{s:.2f}x" for s, _msg in self._precompile_failures)
            first_msg = self._precompile_failures[0][1]
            self._precompile_failures = []
            self.statusBar().showMessage(
                f"Speed precompile failed ({speeds}): {first_msg}", 6000
            )
        else:
            labels = ", ".join(f"{s:.2f}x" for s in PRECOMPILE_SPEEDS)
            self.statusBar().showMessage(f"Playback speeds ready: {labels}", 3000)

    def closeEvent(self, event: object) -> None:
        self._poll_timer.stop()
        self._flush_session_save()
        self.eq_panel.close()
        self.tempo_panel.close()
        self._eq_debounce_timer.stop()
        self._pitch_debounce_timer.stop()
        self.stretch_coordinator.cancel_pending()
        self.eq_coordinator.cancel_pending()
        self.pitch_coordinator.cancel_pending()
        self.engine.close()
        self.stretch_coordinator.wait_for_done(2000)
        self.eq_coordinator.wait_for_done(2000)
        self.pitch_coordinator.wait_for_done(2000)
        super().closeEvent(event)
