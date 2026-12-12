"""Interactive Stage 3 EQ isolation panel: presets, crossovers, band controls."""

from __future__ import annotations

import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from transcribe.audio.eq import (
    BAND_NAMES,
    EQ_PRESETS,
    MAX_CROSSOVER_HZ,
    MAX_GAIN_DB,
    MIN_CROSSOVER_HZ,
    MIN_GAIN_DB,
    EqSettings,
    preset_by_name,
)

CUSTOM_PRESET_NAME = "Custom"
LOW_MIN_HZ, LOW_MAX_HZ = 40.0, 1000.0
HIGH_MIN_HZ, HIGH_MAX_HZ = 500.0, 12000.0
_LOG_STEPS = 1000


def _freq_to_slider(freq_hz: float, lo: float, hi: float) -> int:
    ratio = math.log(max(freq_hz, lo) / lo) / math.log(hi / lo)
    return int(round(min(1.0, max(0.0, ratio)) * _LOG_STEPS))


def _slider_to_freq(value: int, lo: float, hi: float) -> float:
    ratio = min(1.0, max(0.0, value / _LOG_STEPS))
    return lo * ((hi / lo) ** ratio)


def format_freq(hz: float) -> str:
    """Format a crossover readout, e.g. 250 Hz or 4.0 kHz."""
    return f"{hz / 1000.0:.2f} kHz" if hz >= 1000.0 else f"{hz:.0f} Hz"


class _BandRow:
    def __init__(self, name: str, parent: QWidget) -> None:
        self.slider = QSlider(Qt.Orientation.Horizontal, parent)
        self.slider.setRange(int(MIN_GAIN_DB * 10), int(MAX_GAIN_DB * 10))
        self.slider.setValue(0)
        self.slider.setSingleStep(1)
        self.slider.setPageStep(10)
        self.slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.value_label = QLabel("0.0 dB", parent)
        self.value_label.setMinimumWidth(64)
        self.value_label.setStyleSheet("font-family: monospace;")

        self.mute_button = QPushButton("Mute", parent)
        self.mute_button.setCheckable(True)
        self.mute_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.solo_button = QPushButton("Solo", parent)
        self.solo_button.setCheckable(True)
        self.solo_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def gain_db(self) -> float:
        return self.slider.value() / 10.0

    def set_gain_db(self, db: float) -> None:
        self.slider.setValue(int(round(db * 10)))
        self.value_label.setText(f"{db:+.1f} dB")


class EqPanel(QGroupBox):
    """Preset + crossover + per-band gain/mute/solo controls for Stage 3 EQ.

    Shown as a separate top-level popup window (see MainWindow), so it
    ``visibility_changed`` lets the EQ menu action stay in sync when the
    popup is closed with its own close button.
    """

    settings_changed = Signal(object)
    preset_selected = Signal(str)
    visibility_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("EQ Isolation (Bass / Mid / Treble)", parent)
        self._syncing = False
        self._settings = EqSettings()

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Preset:"))
        self.preset_combo = QComboBox(self)
        self.preset_combo.setMinimumWidth(200)
        for preset in EQ_PRESETS:
            self.preset_combo.addItem(preset.name)
        self.preset_combo.addItem(CUSTOM_PRESET_NAME)
        self.preset_combo.setCurrentText(EQ_PRESETS[0].name)
        self.preset_combo.currentTextChanged.connect(self._on_preset_changed)
        preset_row.addWidget(self.preset_combo)
        preset_row.addWidget(
            QLabel("Isolate/tame a frequency range (not individual instruments), then fine-tune below.")
        )
        preset_row.addStretch(1)
        root.addLayout(preset_row)

        crossover_grid = QGridLayout()
        crossover_grid.setHorizontalSpacing(8)
        crossover_grid.setVerticalSpacing(4)
        crossover_grid.addWidget(QLabel("Bass | Mid crossover:"), 0, 0)
        self.low_slider = self._make_log_slider()
        self.low_slider.valueChanged.connect(lambda _v: self._on_crossover_changed())
        crossover_grid.addWidget(self.low_slider, 0, 1)
        self.low_value_label = QLabel("250 Hz", self)
        self.low_value_label.setMinimumWidth(72)
        self.low_value_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        crossover_grid.addWidget(self.low_value_label, 0, 2)
        self.low_spin = self._make_freq_spin(LOW_MIN_HZ, LOW_MAX_HZ)
        self.low_spin.valueChanged.connect(self._on_low_spin_changed)
        crossover_grid.addWidget(self.low_spin, 0, 3)

        crossover_grid.addWidget(QLabel("Mid | Treble crossover:"), 1, 0)
        self.high_slider = self._make_log_slider()
        self.high_slider.valueChanged.connect(lambda _v: self._on_crossover_changed())
        crossover_grid.addWidget(self.high_slider, 1, 1)
        self.high_value_label = QLabel("4.00 kHz", self)
        self.high_value_label.setMinimumWidth(72)
        self.high_value_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        crossover_grid.addWidget(self.high_value_label, 1, 2)
        self.high_spin = self._make_freq_spin(HIGH_MIN_HZ, HIGH_MAX_HZ)
        self.high_spin.valueChanged.connect(self._on_high_spin_changed)
        crossover_grid.addWidget(self.high_spin, 1, 3)

        crossover_grid.setColumnStretch(1, 1)
        root.addLayout(crossover_grid)

        self._band_rows: list[_BandRow] = []
        for name in BAND_NAMES:
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{name}:"))
            band_row = _BandRow(name, self)
            band_row.slider.valueChanged.connect(self._on_band_control_changed)
            band_row.mute_button.toggled.connect(lambda _c: self._on_band_control_changed())
            band_row.solo_button.toggled.connect(lambda _c: self._on_band_control_changed())
            row.addWidget(band_row.slider, stretch=1)
            row.addWidget(band_row.value_label)
            row.addWidget(band_row.mute_button)
            row.addWidget(band_row.solo_button)
            root.addLayout(row)
            self._band_rows.append(band_row)

        self._apply_settings_to_widgets(self._settings)
        self.set_controls_enabled(False)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def hideEvent(self, event) -> None:
        super().hideEvent(event)
        self.visibility_changed.emit(False)

    def _make_log_slider(self) -> QSlider:
        slider = QSlider(Qt.Orientation.Horizontal, self)
        slider.setRange(0, _LOG_STEPS)
        slider.setSingleStep(1)
        slider.setPageStep(25)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return slider

    def _make_freq_spin(self, lo: float, hi: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox(self)
        spin.setRange(lo, hi)
        spin.setDecimals(0)
        spin.setSingleStep(10.0)
        spin.setSuffix(" Hz")
        spin.setMaximumWidth(110)
        spin.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        return spin

    def current_settings(self) -> EqSettings:
        """Settings described by the current widget positions."""
        low = _slider_to_freq(self.low_slider.value(), LOW_MIN_HZ, LOW_MAX_HZ)
        high = _slider_to_freq(self.high_slider.value(), HIGH_MIN_HZ, HIGH_MAX_HZ)
        if low >= high:
            high = min(HIGH_MAX_HZ, low * 1.8)
        return EqSettings(
            low_crossover_hz=low,
            high_crossover_hz=high,
            gains_db=tuple(row.gain_db() for row in self._band_rows),  # type: ignore[arg-type]
            muted=tuple(row.mute_button.isChecked() for row in self._band_rows),  # type: ignore[arg-type]
            solo=tuple(row.solo_button.isChecked() for row in self._band_rows),  # type: ignore[arg-type]
        )

    def settings(self) -> EqSettings:
        return self._settings

    def set_settings(self, settings: EqSettings, emit_signal: bool = False) -> None:
        """Sync every control to ``settings`` (optionally notifying listeners)."""
        self._settings = settings
        self._syncing = True
        try:
            self._apply_settings_to_widgets(settings)
            match = preset_by_name(self._matching_preset_name(settings))
            self.preset_combo.setCurrentText(match.name if match else CUSTOM_PRESET_NAME)
        finally:
            self._syncing = False
        if emit_signal:
            self.settings_changed.emit(settings)

    def apply_preset(self, name: str) -> bool:
        """Apply a named preset; returns False for unknown/'Custom' names."""
        preset = preset_by_name(name)
        if preset is None:
            return False
        self.set_settings(preset.settings, emit_signal=True)
        self.preset_selected.emit(name)
        return True

    def set_controls_enabled(self, enabled: bool) -> None:
        for widget in (
            self.preset_combo,
            self.low_slider,
            self.high_slider,
            self.low_spin,
            self.high_spin,
            *(w for row in self._band_rows for w in (row.slider, row.mute_button, row.solo_button)),
        ):
            widget.setEnabled(enabled)

    def _matching_preset_name(self, settings: EqSettings) -> str:
        for preset in EQ_PRESETS:
            if preset.settings == settings:
                return preset.name
        return CUSTOM_PRESET_NAME

    def _apply_settings_to_widgets(self, settings: EqSettings) -> None:
        self.low_slider.setValue(_freq_to_slider(settings.low_crossover_hz, LOW_MIN_HZ, LOW_MAX_HZ))
        self.high_slider.setValue(_freq_to_slider(settings.high_crossover_hz, HIGH_MIN_HZ, HIGH_MAX_HZ))
        self.low_spin.setValue(settings.low_crossover_hz)
        self.high_spin.setValue(settings.high_crossover_hz)
        self.low_value_label.setText(format_freq(settings.low_crossover_hz))
        self.high_value_label.setText(format_freq(settings.high_crossover_hz))
        for row, gain, muted, solo in zip(
            self._band_rows, settings.gains_db, settings.muted, settings.solo
        ):
            row.set_gain_db(gain)
            row.mute_button.setChecked(muted)
            row.solo_button.setChecked(solo)

    def _on_preset_changed(self, name: str) -> None:
        if self._syncing or name == CUSTOM_PRESET_NAME:
            return
        preset = preset_by_name(name)
        if preset is None:
            return
        self._syncing = True
        try:
            self._apply_settings_to_widgets(preset.settings)
        finally:
            self._syncing = False
        self._settings = preset.settings
        self.settings_changed.emit(preset.settings)
        self.preset_selected.emit(name)

    def _on_crossover_changed(self) -> None:
        if self._syncing:
            return
        low = _slider_to_freq(self.low_slider.value(), LOW_MIN_HZ, LOW_MAX_HZ)
        high = _slider_to_freq(self.high_slider.value(), HIGH_MIN_HZ, HIGH_MAX_HZ)
        if low >= high:
            high = min(HIGH_MAX_HZ, low * 1.8)
            self._syncing = True
            try:
                self.high_slider.setValue(_freq_to_slider(high, HIGH_MIN_HZ, HIGH_MAX_HZ))
            finally:
                self._syncing = False
        self._syncing = True
        try:
            self.low_spin.setValue(low)
            self.high_spin.setValue(high)
            self.low_value_label.setText(format_freq(low))
            self.high_value_label.setText(format_freq(high))
        finally:
            self._syncing = False
        self._mark_custom_and_emit()

    def _on_low_spin_changed(self, _value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.low_slider.setValue(
                _freq_to_slider(self.low_spin.value(), LOW_MIN_HZ, LOW_MAX_HZ)
            )
        finally:
            self._syncing = False
        self._on_crossover_changed()

    def _on_high_spin_changed(self, _value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            self.high_slider.setValue(
                _freq_to_slider(self.high_spin.value(), HIGH_MIN_HZ, HIGH_MAX_HZ)
            )
        finally:
            self._syncing = False
        self._on_crossover_changed()

    def _on_band_control_changed(self) -> None:
        if self._syncing:
            return
        for row in self._band_rows:
            row.value_label.setText(f"{row.gain_db():+.1f} dB")
        self._mark_custom_and_emit()

    def _mark_custom_and_emit(self) -> None:
        self._settings = self.current_settings()
        self._syncing = True
        try:
            if self.preset_combo.currentText() != CUSTOM_PRESET_NAME:
                self.preset_combo.setCurrentText(CUSTOM_PRESET_NAME)
        finally:
            self._syncing = False
        self.settings_changed.emit(self._settings)
