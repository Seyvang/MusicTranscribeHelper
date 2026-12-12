"""Transport bar with playback, speed slider, A/B loop controls, and marker list."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from transcribe.state import DEFAULT_SPEED, MAX_SPEED, MIN_SPEED, Marker


def format_time(seconds: float | None) -> str:
    """Format seconds as MM:SS.cc for transport readouts."""
    if seconds is None or seconds < 0:
        return "--:--.--"
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


class TransportBar(QWidget):
    """Playback, speed, loop, and marker controls for Stage 1."""

    play_pause_clicked = Signal()
    stop_clicked = Signal()
    speed_changed = Signal(float)
    set_loop_a_clicked = Signal()
    set_loop_b_clicked = Signal()
    loop_toggled = Signal(bool)
    clear_loop_clicked = Signal()
    drop_marker_clicked = Signal()
    marker_activated = Signal(int)
    delete_marker_clicked = Signal(int)
    clear_markers_clicked = Signal()
    loop_from_markers_clicked = Signal(int, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._syncing_speed = False
        self._syncing_loop = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # Row 1: Playback & Time
        playback_row = QHBoxLayout()
        self.play_button = QPushButton("Play (Space)")
        self.play_button.setMinimumWidth(110)
        self.play_button.clicked.connect(self.play_pause_clicked)

        self.stop_button = QPushButton("Stop")
        self.stop_button.clicked.connect(self.stop_clicked)

        self.time_label = QLabel("00:00.00 / 00:00.00")
        self.time_label.setStyleSheet("font-family: monospace; font-size: 13px;")

        playback_row.addWidget(self.play_button)
        playback_row.addWidget(self.stop_button)
        playback_row.addSpacing(12)
        playback_row.addWidget(self.time_label)
        playback_row.addStretch(1)

        # Row 2: Speed Controls
        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Speed:"))

        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(int(round(MIN_SPEED * 100)), int(round(MAX_SPEED * 100)))
        self.speed_slider.setValue(int(round(DEFAULT_SPEED * 100)))
        self.speed_slider.setTickInterval(25)
        self.speed_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.speed_slider.valueChanged.connect(self._on_slider_changed)
        speed_row.addWidget(self.speed_slider, stretch=1)

        self.speed_value_label = QLabel("1.00x")
        self.speed_value_label.setMinimumWidth(52)
        self.speed_value_label.setStyleSheet("font-family: monospace; font-weight: bold;")
        speed_row.addWidget(self.speed_value_label)

        self.stretch_status_label = QLabel("")
        self.stretch_status_label.setMinimumWidth(90)
        speed_row.addWidget(self.stretch_status_label)

        self.preset_buttons: dict[float, QPushButton] = {}
        for preset in (0.50, 0.75, 1.00, 1.25):
            btn = QPushButton(f"{preset:.2f}x")
            btn.setMaximumWidth(56)
            btn.clicked.connect(lambda _checked=False, s=preset: self._select_preset(s))
            speed_row.addWidget(btn)
            self.preset_buttons[preset] = btn

        # Row 3: A/B Loop Controls
        loop_row = QHBoxLayout()
        self.set_a_button = QPushButton("Set A (A)")
        self.set_a_button.clicked.connect(self.set_loop_a_clicked)

        self.set_b_button = QPushButton("Set B (B)")
        self.set_b_button.clicked.connect(self.set_loop_b_clicked)

        self.loop_toggle_button = QPushButton("Loop Off (L)")
        self.loop_toggle_button.setCheckable(True)
        self.loop_toggle_button.toggled.connect(self._on_loop_toggled)

        self.clear_loop_button = QPushButton("Clear Loop")
        self.clear_loop_button.clicked.connect(self.clear_loop_clicked)

        self.loop_bounds_label = QLabel("A: --:--.--   B: --:--.--")
        self.loop_bounds_label.setStyleSheet("font-family: monospace;")

        loop_row.addWidget(self.set_a_button)
        loop_row.addWidget(self.set_b_button)
        loop_row.addWidget(self.loop_toggle_button)
        loop_row.addWidget(self.clear_loop_button)
        loop_row.addSpacing(12)
        loop_row.addWidget(self.loop_bounds_label)
        loop_row.addStretch(1)

        # Row 4: Markers
        marker_header = QHBoxLayout()
        self.drop_marker_button = QPushButton("Drop Marker (S)")
        self.drop_marker_button.clicked.connect(self.drop_marker_clicked)

        self.loop_markers_button = QPushButton("Set Loop from 2 Markers")
        self.loop_markers_button.setEnabled(False)
        self.loop_markers_button.clicked.connect(self._on_loop_from_markers)

        self.delete_marker_button = QPushButton("Delete Marker")
        self.delete_marker_button.setEnabled(False)
        self.delete_marker_button.clicked.connect(self._on_delete_selected_marker)

        self.clear_markers_button = QPushButton("Clear Markers")
        self.clear_markers_button.clicked.connect(self.clear_markers_clicked)

        marker_header.addWidget(QLabel("Markers:"))
        marker_header.addWidget(self.drop_marker_button)
        marker_header.addWidget(self.loop_markers_button)
        marker_header.addWidget(self.delete_marker_button)
        marker_header.addWidget(self.clear_markers_button)
        marker_header.addStretch(1)

        self.marker_list = QListWidget()
        self.marker_list.setMaximumHeight(110)
        self.marker_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.marker_list.itemDoubleClicked.connect(self._on_marker_item_activated)
        self.marker_list.itemSelectionChanged.connect(self._update_marker_buttons)

        root.addLayout(playback_row)
        root.addLayout(speed_row)
        root.addLayout(loop_row)
        root.addLayout(marker_header)
        root.addWidget(self.marker_list)

        # Keep Space / arrow keys dedicated to global transport shortcuts rather than focused buttons.
        for widget in (
            self.play_button,
            self.stop_button,
            self.speed_slider,
            self.set_a_button,
            self.set_b_button,
            self.loop_toggle_button,
            self.clear_loop_button,
            self.drop_marker_button,
            self.loop_markers_button,
            self.delete_marker_button,
            self.clear_markers_button,
            *self.preset_buttons.values(),
        ):
            widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self.set_controls_enabled(False)

    def set_controls_enabled(self, enabled: bool) -> None:
        """Enable or disable transport controls depending on whether audio is loaded."""
        for widget in (
            self.play_button,
            self.stop_button,
            self.speed_slider,
            self.set_a_button,
            self.set_b_button,
            self.loop_toggle_button,
            self.clear_loop_button,
            self.drop_marker_button,
            self.clear_markers_button,
            self.marker_list,
            *self.preset_buttons.values(),
        ):
            widget.setEnabled(enabled)
        if not enabled:
            self.loop_markers_button.setEnabled(False)
            self.delete_marker_button.setEnabled(False)
        else:
            self._update_marker_buttons()

    def set_playing(self, playing: bool) -> None:
        self.play_button.setText("Pause (Space)" if playing else "Play (Space)")

    def set_time(self, current_sec: float, duration_sec: float) -> None:
        self.time_label.setText(f"{format_time(current_sec)} / {format_time(duration_sec)}")

    def set_speed(self, speed: float) -> None:
        self._syncing_speed = True
        try:
            self.speed_slider.setValue(int(round(speed * 100)))
            self.speed_value_label.setText(f"{speed:.2f}x")
        finally:
            self._syncing_speed = False

    def set_stretching(self, active: bool, message: str = "") -> None:
        if active:
            self.stretch_status_label.setText("Stretching...")
        else:
            self.stretch_status_label.setText(message)

    def set_loop_state(
        self,
        start_sec: float | None,
        end_sec: float | None,
        enabled: bool,
    ) -> None:
        self._syncing_loop = True
        try:
            self.loop_toggle_button.setChecked(enabled)
            self.loop_toggle_button.setText("Loop On (L)" if enabled else "Loop Off (L)")
            self.loop_bounds_label.setText(
                f"A: {format_time(start_sec)}   B: {format_time(end_sec)}"
            )
        finally:
            self._syncing_loop = False

    def set_markers(self, markers: list[Marker]) -> None:
        self.marker_list.clear()
        for marker in markers:
            item = QListWidgetItem(f"{marker.label}  —  {format_time(marker.time_sec)}")
            item.setData(Qt.ItemDataRole.UserRole, marker.id)
            self.marker_list.addItem(item)
        self._update_marker_buttons()

    def _on_slider_changed(self, value: int) -> None:
        speed = value / 100.0
        self.speed_value_label.setText(f"{speed:.2f}x")
        if not self._syncing_speed:
            self.speed_changed.emit(speed)

    def _select_preset(self, speed: float) -> None:
        self.speed_slider.setValue(int(round(speed * 100)))

    def _on_loop_toggled(self, checked: bool) -> None:
        if not self._syncing_loop:
            self.loop_toggled.emit(checked)

    def _update_marker_buttons(self) -> None:
        selected = self.marker_list.selectedItems()
        self.delete_marker_button.setEnabled(len(selected) == 1)
        self.loop_markers_button.setEnabled(len(selected) == 2)

    def _on_marker_item_activated(self, item: QListWidgetItem) -> None:
        marker_id = item.data(Qt.ItemDataRole.UserRole)
        if marker_id is not None:
            self.marker_activated.emit(int(marker_id))

    def _on_delete_selected_marker(self) -> None:
        selected = self.marker_list.selectedItems()
        if len(selected) == 1:
            marker_id = selected[0].data(Qt.ItemDataRole.UserRole)
            if marker_id is not None:
                self.delete_marker_clicked.emit(int(marker_id))

    def _on_loop_from_markers(self) -> None:
        selected = self.marker_list.selectedItems()
        if len(selected) == 2:
            id_a = selected[0].data(Qt.ItemDataRole.UserRole)
            id_b = selected[1].data(Qt.ItemDataRole.UserRole)
            if id_a is not None and id_b is not None:
                self.loop_from_markers_clicked.emit(int(id_a), int(id_b))
