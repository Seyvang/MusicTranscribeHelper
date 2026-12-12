"""Stage 3 piano-key spectrogram: spectrum bars aligned above an 88-key piano."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from transcribe.analysis.spectrogram import (
    MIDI_HIGH,
    MIDI_LOW,
    NotePeak,
    NoteSpectrum,
    is_black_key,
    midi_to_freq,
    midi_to_name,
)

_WHITE_KEY_COUNT = sum(1 for m in range(MIDI_LOW, MIDI_HIGH + 1) if not is_black_key(m))


class _PianoCanvas(QWidget):
    """Paints per-semitone spectrum bars over a drawn 88-key keyboard."""

    note_clicked = Signal(int)
    note_hovered = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(150)
        self.setMouseTracking(True)
        self._spectrum: NoteSpectrum | None = None
        self._top_midis: set[int] = set()
        self._selected_midi: int | None = None
        self._hover_midi: int | None = None
        self._white_index: dict[int, int] = {}
        idx = 0
        for midi in range(MIDI_LOW, MIDI_HIGH + 1):
            if not is_black_key(midi):
                self._white_index[midi] = idx
                idx += 1

    def set_spectrum(
        self,
        spectrum: NoteSpectrum | None,
        top_peaks: list[NotePeak],
        selected_midi: int | None = None,
    ) -> None:
        self._spectrum = spectrum
        self._top_midis = {peak.midi for peak in top_peaks}
        if selected_midi is not None:
            self._selected_midi = selected_midi
        self.update()

    def clear(self) -> None:
        self._spectrum = None
        self._top_midis = set()
        self._selected_midi = None
        self._hover_midi = None
        self.update()

    @property
    def selected_midi(self) -> int | None:
        return self._selected_midi

    def select_note(self, midi: int | None) -> None:
        self._selected_midi = midi
        self.update()

    def _key_geometry(self, midi: int) -> tuple[float, float]:
        """(center_x, width) of a key's spectrum bar within the widget."""
        total_w = max(1.0, float(self.width()))
        white_w = total_w / _WHITE_KEY_COUNT
        if is_black_key(midi):
            prev_white = midi - 1
            center = (self._white_index.get(prev_white, 0) + 1) * white_w
            return center, white_w * 0.62
        center = (self._white_index[midi] + 0.5) * white_w
        return center, white_w * 0.86

    def _midi_at_x(self, x: float) -> int | None:
        best: int | None = None
        best_dist = float("inf")
        for midi in range(MIDI_LOW, MIDI_HIGH + 1):
            center, width = self._key_geometry(midi)
            dist = abs(x - center)
            if dist <= width / 2 and dist < best_dist:
                best = midi
                best_dist = dist
        return best

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            midi = self._midi_at_x(event.position().x())
            if midi is not None:
                self._selected_midi = midi
                self.note_clicked.emit(midi)
                self.update()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        midi = self._midi_at_x(event.position().x())
        if midi != self._hover_midi:
            self._hover_midi = midi
            if midi is not None:
                self.note_hovered.emit(midi)
            self.update()
        super().mouseMoveEvent(event)

    def paintEvent(self, event: object) -> None:
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
            width = float(self.width())
            height = float(self.height())
            keyboard_h = height * 0.38
            spectrum_bottom = height - keyboard_h
            painter.fillRect(0, 0, int(width), int(height), QColor("#161920"))

            # --- spectrum bars above the keys ---
            if self._spectrum is not None and not self._spectrum.is_silent:
                base_y = spectrum_bottom - 4
                top_y = 6.0
                max_h = max(8.0, base_y - top_y)
                for midi in range(MIDI_LOW, MIDI_HIGH + 1):
                    mag = self._spectrum.magnitude_for(midi)
                    if mag <= 0.003:
                        continue
                    center, bar_w = self._key_geometry(midi)
                    bar_h = max(2.0, mag * max_h)
                    x = center - bar_w / 2
                    if midi == self._selected_midi:
                        color = QColor("#52B788")
                    elif midi == self._hover_midi:
                        color = QColor("#FFCA3A")
                    elif midi in self._top_midis:
                        color = QColor("#FF9F1C")
                    elif is_black_key(midi):
                        color = QColor("#4EA8DE")
                    else:
                        color = QColor("#2E6E9E")
                    painter.fillRect(int(x), int(base_y - bar_h), max(1, int(bar_w)), int(bar_h), color)
                painter.setPen(QPen(QColor("#3A4152"), 1))
                painter.drawLine(0, int(base_y), int(width), int(base_y))
            else:
                painter.setPen(QColor("#8D99AE"))
                painter.setFont(QFont("sans-serif", 10))
                painter.drawText(
                    int(width // 2 - 130), int(spectrum_bottom * 0.55), "No audio analyzed — seek or press play"
                )

            # --- piano keyboard ---
            total_w = max(1.0, width)
            white_w = total_w / _WHITE_KEY_COUNT
            key_top = spectrum_bottom
            painter.setPen(QPen(QColor("#2B2F36"), 1))
            for midi, wi in self._white_index.items():
                x = wi * white_w
                fill = QColor("#EDEFF2")
                if midi == self._selected_midi:
                    fill = QColor("#B9E7C9")
                painter.fillRect(int(x), int(key_top), max(1, int(white_w)), int(keyboard_h), fill)
                painter.drawRect(int(x), int(key_top), max(1, int(white_w)), int(keyboard_h))
                if midi % 12 == 0:
                    painter.setPen(QColor("#5A6270"))
                    painter.drawText(int(x + 2), int(height - 4), midi_to_name(midi))
                    painter.setPen(QPen(QColor("#2B2F36"), 1))
            for midi in range(MIDI_LOW, MIDI_HIGH + 1):
                if not is_black_key(midi):
                    continue
                center, bar_w = self._key_geometry(midi)
                black_w = white_w * 0.62
                x = center - black_w / 2
                fill = QColor("#FF9F1C") if midi in self._top_midis and midi != self._selected_midi else QColor("#14161A")
                if midi == self._selected_midi:
                    fill = QColor("#52B788")
                painter.fillRect(int(x), int(key_top), max(1, int(black_w)), int(keyboard_h * 0.62), fill)
                painter.drawRect(int(x), int(key_top), max(1, int(black_w)), int(keyboard_h * 0.62))
        finally:
            painter.end()


class PianoSpectrogramWidget(QGroupBox):
    """Header controls + canvas for the piano-aligned spectrogram."""

    top_n_changed = Signal(int)
    use_loop_region_toggled = Signal(bool)
    note_selected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("Piano Spectrogram (A0–C8)", parent)
        self._last_peaks: list[NotePeak] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(4)

        header = QHBoxLayout()
        header.addWidget(QLabel("Highlight top:"))
        self.top_n_spin = QSpinBox(self)
        self.top_n_spin.setRange(1, 20)
        self.top_n_spin.setValue(8)
        self.top_n_spin.setSuffix(" notes")
        self.top_n_spin.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.top_n_spin.valueChanged.connect(lambda v: self.top_n_changed.emit(int(v)))
        header.addWidget(self.top_n_spin)

        self.use_loop_checkbox = QCheckBox("Average over A/B loop region", self)
        self.use_loop_checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.use_loop_checkbox.toggled.connect(self.use_loop_region_toggled)
        header.addWidget(self.use_loop_checkbox)
        header.addStretch(1)
        self.note_label = QLabel("Click a key to inspect its note", self)
        self.note_label.setStyleSheet("font-family: monospace; color: #8D99AE;")
        header.addWidget(self.note_label)
        root.addLayout(header)

        self.canvas = _PianoCanvas(self)
        self.canvas.note_clicked.connect(self._on_note_clicked)
        self.canvas.note_hovered.connect(self._on_note_hovered)
        root.addWidget(self.canvas)

        self.peaks_label = QLabel("", self)
        self.peaks_label.setStyleSheet("font-family: monospace; color: #FFCA3A;")
        root.addWidget(self.peaks_label)

    @property
    def top_n(self) -> int:
        return self.top_n_spin.value()

    def set_top_n(self, count: int) -> None:
        self.top_n_spin.setValue(max(1, min(20, int(count))))

    @property
    def use_loop_region(self) -> bool:
        return self.use_loop_checkbox.isChecked()

    def set_use_loop_region(self, enabled: bool) -> None:
        self.use_loop_checkbox.setChecked(bool(enabled))

    def set_spectrum(self, spectrum: NoteSpectrum | None) -> None:
        """Redraw bars/peaks from a freshly computed spectrum."""
        self._last_peaks = spectrum.top_peaks(self.top_n) if spectrum is not None else []
        self.canvas.set_spectrum(spectrum, self._last_peaks)
        if self._last_peaks:
            text = "  ".join(
                f"{p.name} ({p.freq_hz:.1f} Hz, {p.db_below_max:.0f} dB)" for p in self._last_peaks
            )
            self.peaks_label.setText(f"Top notes: {text}")
        elif spectrum is not None and spectrum.is_silent:
            self.peaks_label.setText("Top notes: (silence in analysis window)")
        else:
            self.peaks_label.setText("")

    def refresh_peaks(self) -> None:
        """Recompute displayed peaks after the top-N control changed."""
        spectrum = self.canvas._spectrum  # noqa: SLF001 - same module family
        self.set_spectrum(spectrum)

    def clear(self) -> None:
        self._last_peaks = []
        self.canvas.clear()
        self.peaks_label.setText("")
        self.note_label.setText("Click a key to inspect its note")

    def top_peaks(self) -> list[NotePeak]:
        return list(self._last_peaks)

    def _on_note_clicked(self, midi: int) -> None:
        self.note_label.setText(f"{midi_to_name(midi)} — MIDI {midi}, {midi_to_freq(midi):.1f} Hz")
        self.note_selected.emit(midi)

    def _on_note_hovered(self, midi: int) -> None:
        self.setToolTip(f"{midi_to_name(midi)} — {midi_to_freq(midi):.1f} Hz")
