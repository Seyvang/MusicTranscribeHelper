"""Stage 2 tempo/key/pitch panel: tap tempo, BPM, sections, key, and pitch shift.

Shown as a separate top-level popup window (see MainWindow), mirroring the
Stage 3 EQ panel: ``visibility_changed`` lets the Tempo menu action stay in
sync when the popup is closed with its own close button.

The song is a list of tempo sections (``TempoSegment``), each with its own
BPM, time signature, and key. The BPM/time-signature/key controls always edit
the section sounding at the playhead; the section list shows every change
point, can add a new section at the playhead, remove the selected one, and
seek to a section when its row is clicked. The beat/bar grid overlay is off
until explicitly enabled here.
"""

from __future__ import annotations

import math
from dataclasses import replace

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from transcribe.analysis.tempo import (
    KEY_SIGNATURES,
    MAX_BPM,
    MIN_BPM,
    SNAP_BAR,
    SNAP_BEAT,
    SNAP_OFF,
    TIME_SIGNATURE_PRESETS,
    KeySignature,
    TapTempo,
    TempoMap,
    TempoSegment,
    TempoSettings,
    TimeSignature,
    key_by_name,
)
from transcribe.audio.processor import PitchSettings
from transcribe.ui.transport_bar import format_time

NOT_SET_LABEL = "Not set"
DEFAULT_TIME_SIGNATURE_NAME = TimeSignature().name
_DENOMINATOR_CHOICES = (1, 2, 4, 8, 16)


class _CustomTimeSignatureDialog(QDialog):
    """Pick a numerator (1–32) and denominator for a custom time signature."""

    def __init__(self, initial: TimeSignature, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Custom Time Signature")
        self.setModal(True)

        layout = QVBoxLayout(self)
        numerator_row = QHBoxLayout()
        numerator_row.addWidget(QLabel("Beats per bar (numerator):"))
        self._numerator_spin = QSpinBox(self)
        self._numerator_spin.setRange(1, 32)
        self._numerator_spin.setValue(initial.numerator)
        self._numerator_spin.valueChanged.connect(lambda _v: self._refresh_preview())
        numerator_row.addWidget(self._numerator_spin)
        numerator_row.addStretch(1)
        layout.addLayout(numerator_row)

        denominator_row = QHBoxLayout()
        denominator_row.addWidget(QLabel("Beat unit (denominator):"))
        self._denominator_combo = QComboBox(self)
        for denominator in _DENOMINATOR_CHOICES:
            self._denominator_combo.addItem(str(denominator), denominator)
        self._denominator_combo.setCurrentIndex(
            max(0, _DENOMINATOR_CHOICES.index(initial.denominator))
            if initial.denominator in _DENOMINATOR_CHOICES
            else 0
        )
        self._denominator_combo.currentIndexChanged.connect(lambda _i: self._refresh_preview())
        denominator_row.addWidget(self._denominator_combo)
        denominator_row.addStretch(1)
        layout.addLayout(denominator_row)

        self._preview_label = QLabel("", self)
        self._preview_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        layout.addWidget(self._preview_label)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        self._preview_label.setText(f"Time signature: {self.time_signature().name}")

    def time_signature(self) -> TimeSignature:
        """The signature described by the dialog controls."""
        return TimeSignature(
            numerator=self._numerator_spin.value(),
            denominator=int(self._denominator_combo.currentData()),
        )


class TempoPanel(QGroupBox):
    """Tap/manual BPM, tempo sections, grid/snap, key, and pitch controls."""

    sections_changed = Signal(object, bool, str)
    pitch_changed = Signal(object)
    section_seek_requested = Signal(float)
    visibility_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Tempo, Key & Pitch", parent)
        self._syncing = False
        self._segments: list[TempoSegment] = [TempoSegment()]
        self._custom_signatures: list[TimeSignature] = []
        self._show_grid = False  # grid overlay off by default
        self._snap_mode = SNAP_OFF
        self._active_index = 0
        self._pitch_settings = PitchSettings()
        self._tap_tempo = TapTempo()
        self._playhead_sec = 0.0

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        # --- Tap tempo + manual BPM (edits the section at the playhead) ---
        bpm_row = QHBoxLayout()
        self.tap_button = QPushButton("Tap Tempo (T)", self)
        self.tap_button.setMinimumWidth(130)
        self.tap_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tap_button.clicked.connect(lambda _checked=False: self.tap_tempo())
        bpm_row.addWidget(self.tap_button)
        self.bpm_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.bpm_slider.setRange(int(MIN_BPM * 10), int(MAX_BPM * 10))
        self.bpm_slider.setSingleStep(1)
        self.bpm_slider.setPageStep(10)
        self.bpm_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.bpm_slider.valueChanged.connect(self._on_bpm_slider_changed)
        bpm_row.addWidget(self.bpm_slider, stretch=1)
        self.bpm_spin = QDoubleSpinBox(self)
        self.bpm_spin.setRange(MIN_BPM, MAX_BPM)
        self.bpm_spin.setDecimals(1)
        self.bpm_spin.setSingleStep(0.5)
        self.bpm_spin.setSuffix(" BPM")
        self.bpm_spin.setMaximumWidth(110)
        self.bpm_spin.valueChanged.connect(self._on_bpm_spin_changed)
        bpm_row.addWidget(self.bpm_spin)
        root.addLayout(bpm_row)

        self.tap_label = QLabel("Tap the beat (or press T) to measure tempo", self)
        self.tap_label.setStyleSheet("font-family: monospace; color: #8D99AE;")
        root.addWidget(self.tap_label)

        # --- Time signature ---
        sig_row = QHBoxLayout()
        sig_row.addWidget(QLabel("Time signature:"))
        self.time_signature_combo = QComboBox(self)
        self.time_signature_combo.setMinimumWidth(90)
        self.time_signature_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for preset in TIME_SIGNATURE_PRESETS:
            self.time_signature_combo.addItem(preset.name, preset.name)
        self.time_signature_combo.currentIndexChanged.connect(self._on_time_signature_changed)
        sig_row.addWidget(self.time_signature_combo)
        self.add_custom_signature_button = QPushButton("+ Custom…", self)
        self.add_custom_signature_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_custom_signature_button.setToolTip("Add a custom time signature")
        self.add_custom_signature_button.clicked.connect(self._on_add_custom_time_signature_clicked)
        sig_row.addWidget(self.add_custom_signature_button)
        self.duration_label = QLabel("", self)
        self.duration_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        sig_row.addWidget(self.duration_label)
        sig_row.addStretch(1)
        root.addLayout(sig_row)

        # --- Active section start (downbeat for the first section) ---
        downbeat_row = QHBoxLayout()
        self.set_downbeat_button = QPushButton("Set Section Start at Playhead (D)", self)
        self.set_downbeat_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.set_downbeat_button.clicked.connect(
            lambda _checked=False: self.set_active_segment_start_at_playhead()
        )
        downbeat_row.addWidget(self.set_downbeat_button)
        self.nudge_downbeat_back_button = QPushButton("-1 Beat", self)
        self.nudge_downbeat_back_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nudge_downbeat_back_button.clicked.connect(
            lambda _checked=False: self.nudge_active_segment(-1)
        )
        downbeat_row.addWidget(self.nudge_downbeat_back_button)
        self.nudge_downbeat_forward_button = QPushButton("+1 Beat", self)
        self.nudge_downbeat_forward_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nudge_downbeat_forward_button.clicked.connect(
            lambda _checked=False: self.nudge_active_segment(1)
        )
        downbeat_row.addWidget(self.nudge_downbeat_forward_button)
        self.downbeat_label = QLabel("", self)
        self.downbeat_label.setStyleSheet("font-family: monospace;")
        downbeat_row.addWidget(self.downbeat_label)
        downbeat_row.addStretch(1)
        root.addLayout(downbeat_row)

        # --- Grid visibility + A/B snap ---
        grid_row = QHBoxLayout()
        self.show_grid_checkbox = QCheckBox("Show beat & bar grid on waveform", self)
        self.show_grid_checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.show_grid_checkbox.setChecked(False)
        self.show_grid_checkbox.toggled.connect(self._on_grid_options_changed)
        grid_row.addWidget(self.show_grid_checkbox)
        grid_row.addSpacing(12)
        grid_row.addWidget(QLabel("Snap A/B points:"))
        self.snap_combo = QComboBox(self)
        self.snap_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        for label, mode in (
            ("Off", SNAP_OFF),
            ("Beat", SNAP_BEAT),
            ("Bar (measure)", SNAP_BAR),
        ):
            self.snap_combo.addItem(label, mode)
        self.snap_combo.currentIndexChanged.connect(self._on_grid_options_changed)
        grid_row.addWidget(self.snap_combo)
        grid_row.addStretch(1)
        root.addLayout(grid_row)

        self.playhead_label = QLabel("", self)
        self.playhead_label.setStyleSheet("font-family: monospace; color: #8D99AE;")
        root.addWidget(self.playhead_label)

        # --- Tempo/key sections list ---
        sections_header = QHBoxLayout()
        sections_header.addWidget(QLabel("Tempo / key sections (click a row to jump there):"))
        self.add_section_button = QPushButton("Add at Playhead", self)
        self.add_section_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.add_section_button.clicked.connect(self._on_add_section_clicked)
        sections_header.addWidget(self.add_section_button)
        self.remove_section_button = QPushButton("Remove Selected", self)
        self.remove_section_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.remove_section_button.clicked.connect(self._on_remove_section_clicked)
        sections_header.addWidget(self.remove_section_button)
        sections_header.addStretch(1)
        root.addLayout(sections_header)

        self.sections_list = QListWidget(self)
        self.sections_list.setMaximumHeight(110)
        self.sections_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sections_list.currentRowChanged.connect(self._on_section_row_changed)
        self.sections_list.itemClicked.connect(
            lambda item: self._on_section_row_changed(self.sections_list.row(item))
        )
        root.addWidget(self.sections_list)

        separator = QFrame(self)
        separator.setFrameShape(QFrame.Shape.HLine)
        separator.setFrameShadow(QFrame.Shadow.Sunken)
        root.addWidget(separator)

        # --- Key signature (of the active section) ---
        key_row = QHBoxLayout()
        key_row.addWidget(QLabel("Key:"))
        self.key_combo = QComboBox(self)
        self.key_combo.setMinimumWidth(140)
        self.key_combo.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.key_combo.addItem(NOT_SET_LABEL, NOT_SET_LABEL)
        for key in KEY_SIGNATURES:
            self.key_combo.addItem(key.name, key.name)
        self.key_combo.currentIndexChanged.connect(self._on_key_changed)
        key_row.addWidget(self.key_combo)
        self.scale_label = QLabel("", self)
        self.scale_label.setStyleSheet("font-family: monospace;")
        key_row.addWidget(self.scale_label)
        key_row.addStretch(1)
        root.addLayout(key_row)

        # --- Pitch shift ---
        pitch_row = QHBoxLayout()
        pitch_row.addWidget(QLabel("Pitch shift:"))
        self.pitch_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.pitch_slider.setRange(-12, 12)
        self.pitch_slider.setSingleStep(1)
        self.pitch_slider.setPageStep(1)
        self.pitch_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.pitch_slider.valueChanged.connect(self._on_pitch_slider_changed)
        pitch_row.addWidget(self.pitch_slider, stretch=1)
        self.pitch_spin = QSpinBox(self)
        self.pitch_spin.setRange(-12, 12)
        self.pitch_spin.setSuffix(" st")
        self.pitch_spin.setMaximumWidth(80)
        self.pitch_spin.valueChanged.connect(self._on_pitch_spin_changed)
        pitch_row.addWidget(self.pitch_spin)
        self.pitch_label = QLabel("Original pitch (0 st)", self)
        self.pitch_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        self.pitch_label.setMinimumWidth(170)
        pitch_row.addWidget(self.pitch_label)
        root.addLayout(pitch_row)

        cents_row = QHBoxLayout()
        cents_row.addWidget(QLabel("Fine-tune:"))
        self.cents_slider = QSlider(Qt.Orientation.Horizontal, self)
        self.cents_slider.setRange(-100, 100)
        self.cents_slider.setSingleStep(1)
        self.cents_slider.setPageStep(10)
        self.cents_slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.cents_slider.valueChanged.connect(self._on_pitch_slider_changed)
        cents_row.addWidget(self.cents_slider, stretch=1)
        self.cents_spin = QSpinBox(self)
        self.cents_spin.setRange(-100, 100)
        self.cents_spin.setSuffix(" cents")
        self.cents_spin.setMaximumWidth(100)
        self.cents_spin.valueChanged.connect(self._on_pitch_spin_changed)
        cents_row.addWidget(self.cents_spin)
        self.reset_pitch_button = QPushButton("Reset Pitch", self)
        self.reset_pitch_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_pitch_button.clicked.connect(lambda _checked=False: self.reset_pitch())
        cents_row.addWidget(self.reset_pitch_button)
        root.addLayout(cents_row)

        self.transposed_label = QLabel("", self)
        self.transposed_label.setStyleSheet("font-family: monospace; color: #FFCA3A;")
        root.addWidget(self.transposed_label)

        self._sync_widgets_to_active()
        self._apply_pitch_to_widgets(self._pitch_settings)
        self._refresh_sections_list()
        self._refresh_derived_labels()
        self.set_controls_enabled(False)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override name
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt override name
        super().hideEvent(event)
        self.visibility_changed.emit(False)

    # --- public state accessors ---

    def sections(self) -> tuple[TempoSegment, ...]:
        """The full tempo map as a tuple of sections (section 0 first)."""
        return tuple(self._segments)

    def active_segment(self) -> TempoSegment:
        """The section sounding at the playhead (the one being edited)."""
        return self._segments[self._active_index]

    def active_section_index(self) -> int:
        return self._active_index

    def tempo_map(self) -> TempoMap:
        return TempoMap(self._segments)

    def tempo_settings(self) -> TempoSettings:
        """Section-0 settings snapshot (legacy single-section view)."""
        first = self._segments[0]
        return TempoSettings(
            bpm=first.bpm,
            time_signature=first.time_signature,
            downbeat_sec=first.start_sec,
            show_grid=self._show_grid,
            snap_mode=self._snap_mode,
        )

    def current_tempo_settings(self) -> TempoSettings:
        """Active section as a TempoSettings snapshot."""
        active = self.active_segment()
        return TempoSettings(
            bpm=active.bpm,
            time_signature=active.time_signature,
            downbeat_sec=active.start_sec,
            show_grid=self._show_grid,
            snap_mode=self._snap_mode,
        )

    def set_tempo_settings(self, settings: TempoSettings, emit_signal: bool = False) -> None:
        """Replace section 0 (and grid/snap options), preserving later sections."""
        first = self._segments[0]
        self._segments[0] = TempoSegment(
            start_sec=settings.downbeat_sec,
            bpm=settings.bpm,
            time_signature=settings.time_signature,
            key=first.key,
        )
        self._show_grid = settings.show_grid
        self._snap_mode = settings.snap_mode
        self._sanitize_segments()
        self._syncing = True
        try:
            self._sync_widgets_to_active()
            self.show_grid_checkbox.setChecked(self._show_grid)
            self._select_snap(self._snap_mode)
        finally:
            self._syncing = False
        self._refresh_sections_list()
        self._refresh_derived_labels()
        if emit_signal:
            self._emit_sections()

    def set_sections(
        self,
        segments: list[TempoSegment] | tuple[TempoSegment, ...],
        show_grid: bool = False,
        snap_mode: str = SNAP_OFF,
        emit_signal: bool = False,
    ) -> None:
        """Replace the whole tempo map (optionally notifying listeners)."""
        self._segments = list(TempoMap(segments).segments)
        self._show_grid = bool(show_grid)
        self._snap_mode = snap_mode if snap_mode in (SNAP_OFF, SNAP_BEAT, SNAP_BAR) else SNAP_OFF
        self._recompute_active_index()
        self._syncing = True
        try:
            self._sync_widgets_to_active()
            self.show_grid_checkbox.setChecked(self._show_grid)
            self._select_snap(self._snap_mode)
        finally:
            self._syncing = False
        self._refresh_sections_list()
        self._refresh_derived_labels()
        if emit_signal:
            self._emit_sections()

    def custom_time_signatures(self) -> tuple[TimeSignature, ...]:
        """User-added (non-preset) signatures currently in the combo."""
        return tuple(self._custom_signatures)

    def set_custom_time_signatures(
        self, signatures: list[TimeSignature] | tuple[TimeSignature, ...]
    ) -> None:
        """Replace the custom signature list (presets always stay in the combo)."""
        # Removing combo items fires currentIndexChanged; guard the whole
        # rebuild so it cannot edit the active segment mid-restore.
        self._syncing = True
        try:
            while self.time_signature_combo.count() > len(TIME_SIGNATURE_PRESETS):
                self.time_signature_combo.removeItem(self.time_signature_combo.count() - 1)
            self._custom_signatures = []
            for signature in signatures:
                if isinstance(signature, TimeSignature):
                    self._ensure_time_signature_in_combo(signature)
            self._sync_widgets_to_active()
        finally:
            self._syncing = False
        self._refresh_derived_labels()

    def add_custom_time_signature(
        self, signature: TimeSignature | str, *, select: bool = True
    ) -> bool:
        """Add a signature to the combo (selecting it for the active section).

        Returns False for invalid input; presets and duplicates simply get
        selected. Programmatic selection emits the usual section change.
        """
        try:
            parsed = (
                signature
                if isinstance(signature, TimeSignature)
                else TimeSignature.from_name(str(signature))
            )
        except (TypeError, ValueError):
            return False
        index = self._ensure_time_signature_in_combo(parsed)
        if select and not self._syncing:
            self.time_signature_combo.setCurrentIndex(index)
        return True

    def key(self) -> KeySignature | None:
        """Key of the active section (None = inherit previous / unset)."""
        return self.active_segment().key

    def set_key(self, key: KeySignature | None, emit_signal: bool = False) -> None:
        """Set section 0's key (optionally notifying listeners)."""
        self._segments[0] = replace(self._segments[0], key=key)
        if self._active_index == 0:
            self._syncing = True
            try:
                self._apply_key_to_widgets()
            finally:
                self._syncing = False
        self._refresh_sections_list()
        self._refresh_derived_labels()
        if emit_signal:
            self._emit_sections()

    def pitch_settings(self) -> PitchSettings:
        return self._pitch_settings

    def current_pitch_settings(self) -> PitchSettings:
        """PitchSettings described by the current widget positions."""
        return PitchSettings(semitones=self.pitch_spin.value(), cents=float(self.cents_spin.value()))

    def set_pitch_settings(self, settings: PitchSettings, emit_signal: bool = False) -> None:
        """Sync pitch controls to ``settings`` (optionally notifying listeners)."""
        self._pitch_settings = settings
        self._syncing = True
        try:
            self._apply_pitch_to_widgets(settings)
        finally:
            self._syncing = False
        self._refresh_derived_labels()
        if emit_signal:
            self.pitch_changed.emit(settings)

    def reset_pitch(self) -> None:
        """Return pitch shifting to the original key/pitch."""
        self.set_pitch_settings(PitchSettings(), emit_signal=True)

    def set_downbeat(self, downbeat_sec: float) -> None:
        """Move section 0's start (the Beat-1 anchor) without emitting changes."""
        self._segments[0] = replace(
            self._segments[0], start_sec=max(0.0, float(downbeat_sec))
        )
        self._sanitize_segments()
        self._refresh_sections_list()
        self._refresh_derived_labels()

    def set_playhead_position(self, time_sec: float) -> None:
        """Update the active section (by playhead) and Bar/Beat readout."""
        self._playhead_sec = max(0.0, float(time_sec))
        index = self.tempo_map().segment_index_at(self._playhead_sec)
        if index != self._active_index:
            self._active_index = index
            self._syncing = True
            try:
                self._sync_widgets_to_active()
            finally:
                self._syncing = False
            self._refresh_sections_list()
        self._refresh_derived_labels()

    def tap_tempo(self, timestamp: float | None = None) -> float | None:
        """Register one tap (button or ``T``); edits the active section's BPM."""
        bpm = self._tap_tempo.tap(timestamp)
        count = self._tap_tempo.tap_count
        if bpm is None:
            self.tap_label.setText(f"Tapped once ({count}) — tap again to lock tempo")
            return None
        self.tap_label.setText(f"Tapped {bpm:.1f} BPM ({count} taps)")
        self._syncing = True
        try:
            self.bpm_slider.setValue(int(round(bpm * 10)))
            self.bpm_spin.setValue(bpm)
        finally:
            self._syncing = False
        self._update_active_segment(bpm=bpm)
        return bpm

    def set_active_segment_start_at_playhead(self) -> bool:
        """Move the active section's start (Beat 1 for section 0) to the playhead."""
        if not math.isfinite(self._playhead_sec):
            return False
        for idx, seg in enumerate(self._segments):
            if idx != self._active_index and abs(seg.start_sec - self._playhead_sec) < 0.01:
                self._active_index = idx
                self._syncing = True
                try:
                    self._sync_widgets_to_active()
                finally:
                    self._syncing = False
                self._refresh_sections_list()
                self._refresh_derived_labels()
                return False
        active = self.active_segment()
        self._segments[self._active_index] = replace(
            active, start_sec=max(0.0, float(self._playhead_sec))
        )
        self._emit_sections()
        return True

    def nudge_active_segment(self, beats: int) -> None:
        """Shift the active section's start by ``beats`` of its own beats."""
        active = self.active_segment()
        self._segments[self._active_index] = replace(
            active, start_sec=max(0.0, active.start_sec + float(beats) * active.beat_sec)
        )
        self._emit_sections()

    def set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.tap_button,
            self.bpm_slider,
            self.bpm_spin,
            self.time_signature_combo,
            self.add_custom_signature_button,
            self.set_downbeat_button,
            self.nudge_downbeat_back_button,
            self.nudge_downbeat_forward_button,
            self.show_grid_checkbox,
            self.snap_combo,
            self.add_section_button,
            self.remove_section_button,
            self.sections_list,
            self.key_combo,
            self.pitch_slider,
            self.pitch_spin,
            self.cents_slider,
            self.cents_spin,
            self.reset_pitch_button,
        ):
            widget.setEnabled(enabled)

    # --- section bookkeeping ---

    def _sanitize_segments(self) -> None:
        self._segments = list(TempoMap(self._segments).segments)
        self._recompute_active_index()

    def _recompute_active_index(self) -> None:
        self._active_index = self.tempo_map().segment_index_at(self._playhead_sec)

    def _emit_sections(self) -> None:
        self._sanitize_segments()
        self._refresh_sections_list()
        self._refresh_derived_labels()
        self.sections_changed.emit(tuple(self._segments), self._show_grid, self._snap_mode)

    def _update_active_segment(self, **changes: object) -> None:
        self._segments[self._active_index] = replace(self._segments[self._active_index], **changes)
        self._emit_sections()

    def _on_add_section_clicked(self) -> None:
        start = float(self._playhead_sec)
        for idx, seg in enumerate(self._segments):
            if abs(seg.start_sec - start) < 0.05:
                self._active_index = idx
                self._syncing = True
                try:
                    self._sync_widgets_to_active()
                finally:
                    self._syncing = False
                self._refresh_sections_list()
                self._refresh_derived_labels()
                return
        active = self.active_segment()
        self._segments.append(
            TempoSegment(
                start_sec=start,
                bpm=active.bpm,
                time_signature=active.time_signature,
                key=active.key,
            )
        )
        self._emit_sections()

    def _on_remove_section_clicked(self) -> None:
        row = self.sections_list.currentRow()
        idx = row if 0 <= row < len(self._segments) else self._active_index
        if len(self._segments) == 1:
            # Removing the only section resets it to defaults (keeping its start).
            self._segments[0] = TempoSegment(start_sec=self._segments[0].start_sec)
            self._syncing = True
            try:
                self._sync_widgets_to_active()
            finally:
                self._syncing = False
            self._emit_sections()
            return
        del self._segments[idx]
        self._emit_sections()

    def _on_section_row_changed(self, row: int) -> None:
        if self._syncing or row < 0 or row >= len(self._segments):
            return
        self._active_index = row
        self._syncing = True
        try:
            self._sync_widgets_to_active()
        finally:
            self._syncing = False
        self._refresh_derived_labels()
        self.section_seek_requested.emit(float(self._segments[row].start_sec))

    def _refresh_sections_list(self) -> None:
        tempo_map = self.tempo_map()
        self._syncing = True
        try:
            self.sections_list.clear()
            for idx, seg in enumerate(self._segments):
                bar = tempo_map.bar_index_at(seg.start_sec) + 1
                key_text = seg.key.name if seg.key is not None else "key inherited"
                self.sections_list.addItem(
                    f"{idx + 1}. Bar {bar} @ {format_time(seg.start_sec)}"
                    f" — {seg.bpm:.1f} BPM {seg.time_signature.name} — {key_text}"
                )
            if self._segments:
                self.sections_list.setCurrentRow(self._active_index)
        finally:
            self._syncing = False

    # --- widget sync helpers ---

    def _selected_time_signature(self) -> TimeSignature:
        name = str(self.time_signature_combo.currentData() or DEFAULT_TIME_SIGNATURE_NAME)
        try:
            return TimeSignature.from_name(name)
        except ValueError:
            return TimeSignature()

    def _ensure_time_signature_in_combo(self, time_signature: TimeSignature) -> int:
        """Return the combo index for ``time_signature``, adding it if missing."""
        for idx in range(self.time_signature_combo.count()):
            if self.time_signature_combo.itemData(idx) == time_signature.name:
                return idx
        self.time_signature_combo.addItem(time_signature.name, time_signature.name)
        if (
            time_signature not in TIME_SIGNATURE_PRESETS
            and time_signature not in self._custom_signatures
        ):
            self._custom_signatures.append(time_signature)
        return self.time_signature_combo.count() - 1

    def _select_time_signature(self, time_signature: TimeSignature) -> None:
        self.time_signature_combo.setCurrentIndex(
            self._ensure_time_signature_in_combo(time_signature)
        )

    def _select_snap(self, mode: str) -> None:
        for idx in range(self.snap_combo.count()):
            if self.snap_combo.itemData(idx) == mode:
                self.snap_combo.setCurrentIndex(idx)
                return

    def _apply_key_to_widgets(self) -> None:
        key = self.active_segment().key
        target = key.name if key is not None else NOT_SET_LABEL
        for idx in range(self.key_combo.count()):
            if self.key_combo.itemData(idx) == target:
                self.key_combo.setCurrentIndex(idx)
                return

    def _sync_widgets_to_active(self) -> None:
        active = self.active_segment()
        self.bpm_slider.setValue(int(round(active.bpm * 10)))
        self.bpm_spin.setValue(active.bpm)
        self._select_time_signature(active.time_signature)
        self._apply_key_to_widgets()

    def _apply_pitch_to_widgets(self, settings: PitchSettings) -> None:
        self.pitch_slider.setValue(settings.semitones)
        self.pitch_spin.setValue(settings.semitones)
        self.cents_slider.setValue(int(round(settings.cents)))
        self.cents_spin.setValue(int(round(settings.cents)))

    def _refresh_derived_labels(self) -> None:
        active = self.active_segment()
        tempo_map = self.tempo_map()
        self.duration_label.setText(
            f"Beat {active.beat_sec:.2f} s | Bar {active.bar_sec:.2f} s"
        )
        if self._active_index == 0:
            self.downbeat_label.setText(f"Downbeat @ {format_time(active.start_sec)}")
        else:
            bar = tempo_map.bar_index_at(active.start_sec) + 1
            self.downbeat_label.setText(
                f"Section @ {format_time(active.start_sec)} (Bar {bar})"
            )
        bar, beat = tempo_map.bar_beat_at(self._playhead_sec)
        self.playhead_label.setText(
            f"Playhead: Bar {bar} Beat {beat} — {format_time(self._playhead_sec)}"
        )

        key = active.key
        if key is None:
            inherited = tempo_map.effective_key_at(self._playhead_sec)
            if inherited is not None:
                self.scale_label.setText(
                    f"Scale (inherited): {' '.join(inherited.scale_note_names)}"
                )
            else:
                self.scale_label.setText("Scale: not set — pick the song's key")
        else:
            self.scale_label.setText(f"Scale: {' '.join(key.scale_note_names)}")

        pitch = self._pitch_settings
        self.pitch_label.setText(
            "Original pitch (0 st)" if pitch.is_zero else pitch.description
        )
        effective = tempo_map.effective_key_at(self._playhead_sec)
        if effective is None:
            self.transposed_label.setText(
                "" if pitch.is_zero else f"Pitch shift: {pitch.description} (no key defined)"
            )
        elif pitch.is_zero:
            self.transposed_label.setText(f"Heard in {effective.name}")
        else:
            heard = effective.transposed(pitch.semitones)
            self.transposed_label.setText(
                f"Heard as: {heard.name} ({' '.join(heard.scale_note_names)})"
            )

    # --- change handlers ---

    def _on_bpm_slider_changed(self, _value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.bpm_spin.setValue(self.bpm_slider.value() / 10.0)
        finally:
            self._syncing = False
        self._update_active_segment(bpm=self.bpm_spin.value())

    def _on_bpm_spin_changed(self, _value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.bpm_slider.setValue(int(round(self.bpm_spin.value() * 10)))
        finally:
            self._syncing = False
        self._update_active_segment(bpm=self.bpm_spin.value())

    def _on_time_signature_changed(self, _index: int) -> None:
        if self._syncing:
            return
        self._update_active_segment(time_signature=self._selected_time_signature())

    def _on_add_custom_time_signature_clicked(self) -> None:
        dialog = _CustomTimeSignatureDialog(self._selected_time_signature(), parent=self)
        if dialog.exec():
            self.add_custom_time_signature(dialog.time_signature())

    def _on_grid_options_changed(self, *_args: object) -> None:
        if self._syncing:
            return
        self._show_grid = self.show_grid_checkbox.isChecked()
        self._snap_mode = str(self.snap_combo.currentData() or SNAP_OFF)
        self._emit_sections()

    def _on_key_changed(self, _index: int) -> None:
        if self._syncing:
            return
        name = str(self.key_combo.currentData() or NOT_SET_LABEL)
        key = None if name == NOT_SET_LABEL else key_by_name(name)
        self._update_active_segment(key=key)

    def _emit_pitch(self) -> None:
        self._pitch_settings = self.current_pitch_settings()
        self._refresh_derived_labels()
        self.pitch_changed.emit(self._pitch_settings)

    def _on_pitch_slider_changed(self, _value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.pitch_spin.setValue(self.pitch_slider.value())
            self.cents_spin.setValue(self.cents_slider.value())
        finally:
            self._syncing = False
        self._emit_pitch()

    def _on_pitch_spin_changed(self, _value: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.pitch_slider.setValue(self.pitch_spin.value())
            self.cents_slider.setValue(self.cents_spin.value())
        finally:
            self._syncing = False
        self._emit_pitch()
