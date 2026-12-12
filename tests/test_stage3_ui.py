"""Stage 3 UI tests: EQ panel, piano spectrogram, timeline bands, MainWindow wiring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from transcribe.analysis.spectrogram import analyze_window, midi_to_freq
from transcribe.analysis.waveform import PeakPyramid
from transcribe.audio.engine import AudioEngine
from transcribe.audio.eq import EqSettings
from transcribe.audio.processor import StretchCoordinator
from transcribe.ui.eq_panel import EqPanel, format_freq
from transcribe.ui.main_window import MainWindow
from transcribe.ui.piano_widget import PianoSpectrogramWidget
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


def test_format_freq() -> None:
    assert format_freq(250.0) == "250 Hz"
    assert format_freq(4000.0) == "4.00 kHz"


def test_eq_panel_preset_and_custom(qtbot) -> None:
    panel = EqPanel()
    qtbot.addWidget(panel)
    assert not panel.preset_combo.isEnabled()
    panel.set_controls_enabled(True)
    assert panel.preset_combo.isEnabled()

    seen: list[EqSettings] = []
    panel.settings_changed.connect(seen.append)

    panel.preset_combo.setCurrentText("Isolate Bass")
    assert seen, "preset selection should emit settings"
    assert seen[-1].muted == (False, True, True)
    assert panel.preset_combo.currentText() == "Isolate Bass"

    # Tweaking a gain marks the panel Custom and emits new settings.
    bass_row = panel._band_rows[0]
    bass_row.slider.setValue(60)  # +6.0 dB
    assert panel.preset_combo.currentText() == "Custom"
    assert panel.current_settings().gains_db[0] == pytest.approx(6.0)
    assert bass_row.value_label.text() == "+6.0 dB"

    # programmatic application syncs widgets
    panel.set_settings(EqSettings(gains_db=(0.0, 0.0, -12.0)), emit_signal=False)
    assert panel.preset_combo.currentText() == "Cut Treble"
    assert panel._band_rows[2].gain_db() == pytest.approx(-12.0)

    assert panel.apply_preset("Flat") is True
    assert panel.apply_preset("Nope") is False


def test_eq_panel_crossover_sliders(qtbot) -> None:
    panel = EqPanel()
    qtbot.addWidget(panel)
    panel.set_controls_enabled(True)
    seen: list[EqSettings] = []
    panel.settings_changed.connect(seen.append)

    panel.low_spin.setValue(500.0)
    assert seen[-1].low_crossover_hz == pytest.approx(500.0, abs=1.0)
    assert panel.low_value_label.text().startswith("50")
    assert panel.current_settings().low_crossover_hz < panel.current_settings().high_crossover_hz


def test_piano_widget_peaks_and_selection(qtbot) -> None:
    widget = PianoSpectrogramWidget()
    qtbot.addWidget(widget)
    widget.resize(900, 220)

    sr = 16000
    t = np.arange(sr, dtype=np.float64) / sr
    mono = 0.5 * np.sin(2.0 * np.pi * midi_to_freq(69) * t)
    audio = np.column_stack((mono, mono)).astype(np.float32)
    widget.set_spectrum(analyze_window(audio, sr, center_sec=0.5, window_sec=1.0))

    peaks = widget.top_peaks()
    assert peaks and peaks[0].midi == 69
    assert "A4" in widget.peaks_label.text()

    clicked: list[int] = []
    widget.note_selected.connect(clicked.append)
    widget.canvas._selected_midi = 60
    widget._on_note_clicked(60)
    assert clicked == [60]
    assert "C4" in widget.note_label.text()

    widget.clear()
    assert widget.top_peaks() == []


def test_timeline_band_rows(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(800, 300)
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float64) / sr
    audio = np.column_stack((0.5 * np.sin(2 * np.pi * 440 * t),) * 2).astype(np.float32)
    pyramid = PeakPyramid(audio, sr)
    widget.set_waveform(pyramid)
    assert not widget.band_plots_visible

    widget.set_band_waveforms({"Bass": pyramid, "Mid": pyramid, "Treble": pyramid})
    qtbot.waitUntil(lambda: widget.band_plots_visible, timeout=2000)
    assert len(widget._band_plots) == 3

    widget.set_band_waveforms(None)
    assert not widget.band_plots_visible


def test_main_window_eq_isolation_flow(qtbot, stereo_sine_wav: Path) -> None:
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    window = MainWindow(
        engine=engine, stretch_coordinator=StretchCoordinator(bin_dir=Path("bin"))
    )
    qtbot.addWidget(window)
    assert window.open_file(stereo_sine_wav) is True
    assert window.eq_panel.preset_combo.isEnabled()
    assert window.piano_spectrogram.top_peaks(), "spectrogram should analyze the 440 Hz tone at load"
    assert window.piano_spectrogram.top_peaks()[0].midi == 69

    # Applying an isolation preset swaps Master for Bass/Mid/Treble tracks.
    assert window.apply_eq_preset("Isolate Bass") is True
    qtbot.waitUntil(
        lambda: [t.name for t in window.tracks.tracks] == ["Bass", "Mid", "Treble"],
        timeout=5000,
    )
    qtbot.waitUntil(lambda: window.timeline.band_plots_visible, timeout=5000)

    # The 440 Hz tone is a mid, so isolating bass leaves near-silence.
    mix = window.tracks.mix()
    assert float(np.max(np.abs(mix))) < 0.05

    # Spectrogram analyzes the EQ'd mix: with mids muted the 440 Hz (A4)
    # peak is gone (remaining peaks are near-silence leakage artifacts).
    window.seek(1.0)
    assert 69 not in [peak.midi for peak in window.piano_spectrogram.top_peaks()]

    # Back to flat restores the master track, hides band rows, and the
    # spectrogram once again reports the 440 Hz tone.
    assert window.apply_eq_preset("Flat") is True
    qtbot.waitUntil(
        lambda: [t.name for t in window.tracks.tracks] == ["Master"], timeout=5000
    )
    window.seek(1.0)
    assert window.piano_spectrogram.top_peaks()[0].midi == 69
    window.close()


def test_eq_panel_is_separate_popup_toggled_from_eq_menu(
    qtbot, stereo_sine_wav: Path
) -> None:
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    window = MainWindow(engine=engine, stretch_coordinator=StretchCoordinator(bin_dir=Path("bin")))
    qtbot.addWidget(window)

    menu_titles = [a.text().replace("&", "") for a in window.menuBar().actions()]
    # Stage 2 adds the Tempo tab between Speed and EQ (same panel-popup style).
    assert menu_titles.index("Speed") + 1 == menu_titles.index("Tempo")
    assert menu_titles.index("Tempo") + 1 == menu_titles.index("EQ")

    # The panel lives in its own popup window, not the central layout.
    assert window.centralWidget().layout().indexOf(window.eq_panel) == -1
    assert not window._eq_panel_action.isChecked()
    assert not window.eq_panel.isVisible()

    window._eq_panel_action.trigger()
    qtbot.waitUntil(lambda: window.eq_panel.isVisible(), timeout=3000)
    assert window._eq_panel_action.isChecked()

    # Closing the popup via its close button unchecks the EQ menu action.
    window.eq_panel.close()
    qtbot.waitUntil(lambda: not window._eq_panel_action.isChecked(), timeout=3000)
    assert not window.eq_panel.isVisible()

    # Loading a file still enables the (hidden) popup's controls.
    assert window.open_file(stereo_sine_wav) is True
    assert window.eq_panel.preset_combo.isEnabled()

    window._eq_panel_action.trigger()
    qtbot.waitUntil(lambda: window.eq_panel.isVisible(), timeout=3000)
    window.close()
    assert not window.eq_panel.isVisible()
