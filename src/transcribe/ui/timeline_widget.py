"""PyQtGraph waveform timeline with playhead, A/B loop region, and markers."""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from transcribe.analysis.tempo import TempoMap, TempoSettings
from transcribe.analysis.waveform import PeakPyramid
from transcribe.state import Marker

_MAX_GRID_LINES = 6000
_MAX_BAR_LABELS = 48


def _segment_xy(positions: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """NaN-separated vertical segment data (x, y) spanning the waveform height."""
    if not positions:
        empty = np.empty(0, dtype=np.float64)
        return empty, empty
    pos = np.asarray(positions, dtype=np.float64)
    xs = np.full(pos.size * 3 - 1, np.nan, dtype=np.float64)
    ys = np.full(pos.size * 3 - 1, np.nan, dtype=np.float64)
    xs[0::3] = pos
    xs[1::3] = pos
    ys[0::3] = -1.05
    ys[1::3] = 1.05
    return xs, ys


class TimelineWidget(QWidget):
    """Interactive waveform timeline displaying peaks, playhead, A/B loop, and markers."""

    playhead_seeked = Signal(float)
    loop_region_preview = Signal(float, float)
    loop_region_changed = Signal(float, float)
    marker_clicked = Signal(int)
    downbeat_changed = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pyramid: PeakPyramid | None = None
        self._duration_sec: float = 0.0
        self._syncing_ui = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._plot = pg.PlotWidget()
        self._plot.setBackground("#161920")
        self._plot.showGrid(x=True, y=False, alpha=0.2)
        self._plot.setMouseEnabled(x=True, y=False)
        self._plot.setMenuEnabled(False)
        self._plot.getPlotItem().hideButtons()
        self._plot.setLabel("bottom", "Time", units="s")
        self._plot.setYRange(-1.05, 1.05, padding=0)
        self._plot.getAxis("left").setTicks([])
        self._plot.getAxis("left").setWidth(12)
        layout.addWidget(self._plot)

        pen_wave = pg.mkPen(color="#4EA8DE", width=1)
        self._upper_curve = self._plot.plot([], [], pen=pen_wave)
        self._lower_curve = self._plot.plot([], [], pen=pen_wave)
        self._fill = pg.FillBetweenItem(
            self._upper_curve,
            self._lower_curve,
            brush=pg.mkBrush(78, 168, 222, 95),
        )
        self._plot.addItem(self._fill)

        self._loop_region = pg.LinearRegionItem(
            values=(0.0, 0.0),
            movable=True,
            brush=pg.mkBrush(82, 183, 136, 55),
            hoverBrush=pg.mkBrush(82, 183, 136, 85),
            pen=pg.mkPen(color="#52B788", width=1.5),
        )
        self._loop_region.setZValue(10)
        self._loop_region.hide()
        self._loop_region.sigRegionChanged.connect(self._on_region_changed)
        self._loop_region.sigRegionChangeFinished.connect(self._on_region_change_finished)
        self._plot.addItem(self._loop_region)

        self._playhead = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(color="#FF595E", width=2),
            hoverPen=pg.mkPen(color="#FF8589", width=3),
        )
        self._playhead.setZValue(30)
        self._playhead.sigPositionChanged.connect(self._on_playhead_dragged)
        self._plot.addItem(self._playhead)

        self._marker_lines: dict[int, pg.InfiniteLine] = {}

        # Stage 2 tempo grid: faint beat lines, bold orange downbeats (bar
        # lines) with bar numbers, and a draggable Beat-1 anchor line.
        self._tempo_map: TempoMap | None = None
        self._grid_beat_positions: list[float] = []
        self._grid_bar_positions: list[float] = []
        self._grid_items: list[tuple[object, object]] = [self._make_grid_items(self._plot)]
        self._downbeat_anchor = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(color="#FF9F1C", width=2.5),
            hoverPen=pg.mkPen(color="#FFB703", width=3.5),
            label="1 Downbeat",
            labelOpts={
                "position": 0.95,
                "color": "#FFB703",
                "fill": pg.mkBrush(22, 25, 32, 200),
            },
        )
        self._downbeat_anchor.setZValue(25)
        self._downbeat_anchor.hide()
        self._downbeat_anchor.sigPositionChanged.connect(self._on_downbeat_dragged)
        self._downbeat_anchor.sigPositionChangeFinished.connect(self._on_downbeat_dragged)
        self._plot.addItem(self._downbeat_anchor)

        self._bar_labels: list[pg.TextItem] = []
        for _ in range(_MAX_BAR_LABELS):
            label = pg.TextItem(
                "",
                color="#FFB703",
                anchor=(0.5, 1.0),
                fill=pg.mkBrush(22, 25, 32, 170),
            )
            label.setZValue(15)
            label.hide()
            self._plot.addItem(label)
            self._bar_labels.append(label)

        # Stage 3 stacked band rows (Bass/Mid/Treble), hidden until EQ splits exist.
        self._band_pyramids: dict[str, PeakPyramid] = {}
        self._band_plots: list[pg.PlotWidget] = []
        self._band_curves: list[tuple[object, object]] = []
        band_colors = ("#F4A259", "#4EA8DE", "#B388FF")
        for band_name, color in zip(("Bass", "Mid", "Treble"), band_colors):
            band_plot = pg.PlotWidget()
            band_plot.setBackground("#101318")
            band_plot.setMouseEnabled(x=True, y=False)
            band_plot.setMenuEnabled(False)
            band_plot.getPlotItem().hideButtons()
            band_plot.setLabel("left", band_name)
            band_plot.setYRange(-1.05, 1.05, padding=0)
            band_plot.getAxis("left").setWidth(38)
            band_plot.getAxis("bottom").setHeight(12)
            band_plot.setMinimumHeight(54)
            band_plot.setXLink(self._plot.getPlotItem().vb)
            pen = pg.mkPen(color=color, width=1)
            upper = band_plot.plot([], [], pen=pen)
            lower = band_plot.plot([], [], pen=pen)
            qcolor = QColor(color)
            fill = pg.FillBetweenItem(
                upper, lower, brush=pg.mkBrush(qcolor.red(), qcolor.green(), qcolor.blue(), 80)
            )
            band_plot.addItem(fill)
            self._grid_items.append(self._make_grid_items(band_plot))
            band_plot.hide()
            layout.addWidget(band_plot)
            self._band_plots.append(band_plot)
            self._band_curves.append((upper, lower))

        self._plot.sigXRangeChanged.connect(self._on_x_range_changed)
        self._plot.scene().sigMouseClicked.connect(self._on_scene_clicked)

    @property
    def plot_widget(self) -> pg.PlotWidget:
        return self._plot

    @property
    def band_plots_visible(self) -> bool:
        """True when the stacked Bass/Mid/Treble rows are shown."""
        return bool(self._band_plots) and not self._band_plots[0].isHidden()

    @staticmethod
    def _make_grid_items(plot: pg.PlotWidget) -> tuple[pg.PlotDataItem, pg.PlotDataItem]:
        beat_item = pg.PlotDataItem(
            [], [], pen=pg.mkPen(color=(255, 255, 255, 45), width=1), connect="finite"
        )
        beat_item.setZValue(5)
        downbeat_item = pg.PlotDataItem(
            [], [], pen=pg.mkPen(color="#FF9F1C", width=2), connect="finite"
        )
        downbeat_item.setZValue(6)
        plot.addItem(beat_item)
        plot.addItem(downbeat_item)
        return (beat_item, downbeat_item)

    @property
    def grid_visible(self) -> bool:
        """True when the beat/bar tempo grid is currently drawn."""
        return self._tempo_map is not None and self._duration_sec > 0.0

    @property
    def tempo_map(self) -> TempoMap | None:
        """The tempo map currently drawn, or None when the grid is hidden."""
        return self._tempo_map if self.grid_visible else None

    @property
    def downbeat_anchor_value(self) -> float | None:
        """Current Beat-1 anchor position, or None when the grid is hidden."""
        if not self.grid_visible:
            return None
        return float(self._downbeat_anchor.value())

    @property
    def grid_beat_positions(self) -> list[float]:
        """Beat line positions computed for the current view."""
        return list(self._grid_beat_positions)

    @property
    def grid_bar_positions(self) -> list[float]:
        """Downbeat (bar line) positions computed for the current view."""
        return list(self._grid_bar_positions)

    def set_tempo_grid(self, grid: TempoSettings | TempoMap | None) -> None:
        """Draw (or hide) the beat/bar grid for a tempo map on the waveform.

        Accepts a ``TempoMap`` (multi-section) or a single-section
        ``TempoSettings`` (hidden when its ``show_grid`` is False). Faint
        lines mark quarter-note beats; bold orange lines mark downbeats
        (bars), each labelled with its global bar number when few bars are
        visible; spacing changes at section boundaries. The orange Beat-1
        anchor line (first section's start) can be dragged to re-anchor.
        """
        tempo_map: TempoMap | None = None
        if isinstance(grid, TempoMap):
            tempo_map = grid
        elif isinstance(grid, TempoSettings) and grid.show_grid:
            tempo_map = TempoMap.from_settings(grid)
        self._tempo_map = tempo_map
        if self._tempo_map is None or self._duration_sec <= 0.0:
            self._clear_grid()
            return

        self._syncing_ui = True
        try:
            anchor = self._tempo_map.segments[0].start_sec
            anchor_pos = max(0.0, min(anchor, self._duration_sec))
            self._downbeat_anchor.setBounds((0.0, self._duration_sec))
            self._downbeat_anchor.setValue(anchor_pos)
        finally:
            self._syncing_ui = False
        self._downbeat_anchor.show()
        self._refresh_grid()

    def _clear_grid(self) -> None:
        self._grid_beat_positions = []
        self._grid_bar_positions = []
        self._downbeat_anchor.hide()
        for label in self._bar_labels:
            label.hide()
        empty_x, empty_y = _segment_xy([])
        for beat_item, downbeat_item in self._grid_items:
            beat_item.setData(empty_x, empty_y)  # type: ignore[attr-defined]
            downbeat_item.setData(empty_x, empty_y)  # type: ignore[attr-defined]

    def _refresh_grid(self) -> None:
        """Recompute beat/downbeat lines for the visible x-range only."""
        tempo_map = self._tempo_map
        if tempo_map is None or self._pyramid is None or self._duration_sec <= 0.0:
            return
        x_min, x_max = self._plot.viewRange()[0]
        if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_max <= x_min:
            return

        span = x_max - x_min
        min_beat_sec = min(seg.beat_sec for seg in tempo_map.segments)
        min_bar_sec = min(seg.bar_sec for seg in tempo_map.segments)
        beats: list[float] = []
        if span / min_beat_sec <= _MAX_GRID_LINES:
            beats = tempo_map.beat_times_in(x_min, x_max)
        bars: list[float] = []
        if span / min_bar_sec <= _MAX_GRID_LINES:
            bars = tempo_map.bar_times_in(x_min, x_max)

        # Drop beat lines that land on a (stronger) downbeat line.
        if bars:
            bar_keys = {round(pos, 4) for pos in bars}
            beats = [pos for pos in beats if round(pos, 4) not in bar_keys]

        self._grid_beat_positions = beats
        self._grid_bar_positions = bars
        beat_x, beat_y = _segment_xy(beats)
        bar_x, bar_y = _segment_xy(bars)
        for beat_item, downbeat_item in self._grid_items:
            beat_item.setData(beat_x, beat_y)  # type: ignore[attr-defined]
            downbeat_item.setData(bar_x, bar_y)  # type: ignore[attr-defined]

        # Bar numbers are only legible when a handful of bars are visible.
        show_labels = 0 < len(bars) <= _MAX_BAR_LABELS
        for idx, label in enumerate(self._bar_labels):
            if show_labels and idx < len(bars):
                label.setText(str(tempo_map.bar_index_at(bars[idx]) + 1))
                label.setPos(float(bars[idx]), 1.04)
                label.show()
            else:
                label.hide()

    def _on_downbeat_dragged(self) -> None:
        if self._syncing_ui or self._duration_sec <= 0.0:
            return
        pos = float(self._downbeat_anchor.value())
        if not math.isfinite(pos):
            return
        clamped = max(0.0, min(pos, self._duration_sec))
        self.downbeat_changed.emit(clamped)

    def set_band_waveforms(self, pyramids: dict[str, PeakPyramid] | None) -> None:
        """Show stacked per-band waveforms (keys Bass/Mid/Treble) or hide them."""
        if not pyramids:
            self._band_pyramids = {}
            for band_plot in self._band_plots:
                band_plot.hide()
            return
        ordered = [pyramids[name] for name in ("Bass", "Mid", "Treble") if name in pyramids]
        self._band_pyramids = {
            name: pyramids[name] for name in ("Bass", "Mid", "Treble") if name in pyramids
        }
        for band_plot, pyramid in zip(self._band_plots, ordered):
            band_plot.show()
            band_plot.setLimits(
                xMin=0.0,
                xMax=max(1e-6, pyramid.duration_sec),
                yMin=-1.1,
                yMax=1.1,
                minXRange=min(0.05, max(1e-6, pyramid.duration_sec)),
            )
        for band_plot in self._band_plots[len(ordered) :]:
            band_plot.hide()
        for idx in range(len(ordered)):
            self._refresh_band_waveform(idx, ordered[idx])

    def _refresh_band_waveform(self, idx: int, pyramid: PeakPyramid) -> None:
        upper, lower = self._band_curves[idx]
        x_min, x_max = self._band_plots[idx].viewRange()[0]
        if not (math.isfinite(x_min) and math.isfinite(x_max)):
            return
        target_bins = max(600, min(4000, self.width() * 2 if self.width() > 0 else 1200))
        times, mins, maxs = pyramid.query(x_min, x_max, target_bins=target_bins)
        upper.setData(times, maxs, connect="all")
        lower.setData(times, mins, connect="all")

    def set_waveform(self, pyramid: PeakPyramid | None) -> None:
        """Attach a new PeakPyramid and reset view bounds."""
        self._pyramid = pyramid
        self.clear_markers()
        self.set_band_waveforms(None)
        self.set_loop_region(None, None, enabled=False)
        self._tempo_map = None
        self._clear_grid()

        if pyramid is None or pyramid.num_frames == 0:
            self._duration_sec = 0.0
            self._upper_curve.setData([], [])
            self._lower_curve.setData([], [])
            self._playhead.setBounds((0.0, 0.0))
            self._playhead.setValue(0.0)
            self._plot.setLimits(xMin=0.0, xMax=1.0, yMin=-1.1, yMax=1.1, minXRange=0.05)
            self._plot.setXRange(0.0, 1.0, padding=0)
            return

        self._duration_sec = max(1e-6, pyramid.duration_sec)
        self._syncing_ui = True
        try:
            self._playhead.setBounds((0.0, self._duration_sec))
            self._playhead.setValue(0.0)
            self._loop_region.setBounds((0.0, self._duration_sec))
            self._plot.setLimits(
                xMin=0.0,
                xMax=self._duration_sec,
                yMin=-1.1,
                yMax=1.1,
                minXRange=min(0.05, self._duration_sec),
            )
            self._plot.setXRange(0.0, self._duration_sec, padding=0)
        finally:
            self._syncing_ui = False

        self._refresh_waveform()

    def set_playhead(self, time_sec: float) -> None:
        """Update the playhead cursor position without fighting active drags."""
        if not math.isfinite(time_sec) or getattr(self._playhead, "moving", False):
            return
        clamped = max(0.0, min(time_sec, self._duration_sec))
        self._syncing_ui = True
        try:
            self._playhead.setValue(clamped)
        finally:
            self._syncing_ui = False

    def _is_region_dragging(self) -> bool:
        if getattr(self._loop_region, "moving", False):
            return True
        return any(getattr(line, "moving", False) for line in self._loop_region.lines)

    def set_loop_region(
        self,
        start_sec: float | None,
        end_sec: float | None,
        enabled: bool,
    ) -> None:
        """Display or hide the A/B loop shaded region."""
        self._syncing_ui = True
        try:
            if (
                start_sec is None
                or end_sec is None
                or not math.isfinite(start_sec)
                or not math.isfinite(end_sec)
                or end_sec <= start_sec
            ):
                self._loop_region.hide()
                return

            if not self._is_region_dragging():
                self._loop_region.setRegion((start_sec, end_sec))

            if enabled:
                self._loop_region.setBrush(pg.mkBrush(82, 183, 136, 70))
                self._loop_region.setHoverBrush(pg.mkBrush(82, 183, 136, 95))
                border = pg.mkPen(color="#52B788", width=2)
            else:
                self._loop_region.setBrush(pg.mkBrush(160, 170, 185, 35))
                self._loop_region.setHoverBrush(pg.mkBrush(160, 170, 185, 55))
                border = pg.mkPen(color="#8D99AE", width=1, style=Qt.PenStyle.DashLine)

            for line in self._loop_region.lines:
                line.setPen(border)
            self._loop_region.show()
            self._loop_region.update()
        finally:
            self._syncing_ui = False

    def set_markers(self, markers: list[Marker]) -> None:
        """Synchronize displayed vertical marker lines with AppState markers."""
        self.clear_markers()
        for marker in markers:
            self.add_marker(marker)

    def add_marker(self, marker: Marker) -> None:
        """Add a single vertical marker line on the timeline."""
        if marker.id in self._marker_lines:
            self.remove_marker(marker.id)

        line = pg.InfiniteLine(
            pos=marker.time_sec,
            angle=90,
            movable=False,
            pen=pg.mkPen(color=QColor("#FFCA3A"), width=1.5, style=Qt.PenStyle.DashLine),
            label=marker.label,
            labelOpts={
                "position": 0.92,
                "color": "#FFCA3A",
                "fill": pg.mkBrush(22, 25, 32, 190),
            },
        )
        line.setZValue(20)
        line.sigClicked.connect(lambda _line, mid=marker.id: self.marker_clicked.emit(mid))
        self._plot.addItem(line)
        self._marker_lines[marker.id] = line

    def remove_marker(self, marker_id: int) -> None:
        """Remove a marker line by ID."""
        line = self._marker_lines.pop(marker_id, None)
        if line is not None:
            self._plot.removeItem(line)

    def clear_markers(self) -> None:
        """Remove all marker lines from the timeline."""
        for line in self._marker_lines.values():
            self._plot.removeItem(line)
        self._marker_lines.clear()

    def _on_x_range_changed(self, *_args: object) -> None:
        self._refresh_waveform()
        self._refresh_grid()
        for idx, name in enumerate(("Bass", "Mid", "Treble")):
            pyramid = self._band_pyramids.get(name)
            if pyramid is not None and not self._band_plots[idx].isHidden():
                self._refresh_band_waveform(idx, pyramid)

    def _refresh_waveform(self) -> None:
        if self._pyramid is None or self._pyramid.num_frames == 0:
            return
        view_range = self._plot.viewRange()
        x_min, x_max = view_range[0]
        if not (math.isfinite(x_min) and math.isfinite(x_max)):
            return
        target_bins = max(600, min(4000, self.width() * 2 if self.width() > 0 else 1200))
        times, mins, maxs = self._pyramid.query(x_min, x_max, target_bins=target_bins)
        self._upper_curve.setData(times, maxs, connect="all")
        self._lower_curve.setData(times, mins, connect="all")

    def _on_playhead_dragged(self) -> None:
        if self._syncing_ui:
            return
        pos = float(self._playhead.value())
        if not math.isfinite(pos):
            return
        clamped = max(0.0, min(pos, self._duration_sec))
        self.playhead_seeked.emit(clamped)

    def _clamped_region_bounds(self) -> tuple[float, float] | None:
        start, end = self._loop_region.getRegion()
        if not (math.isfinite(start) and math.isfinite(end)):
            return None
        a = max(0.0, min(float(start), self._duration_sec))
        b = max(0.0, min(float(end), self._duration_sec))
        return (min(a, b), max(a, b))

    def _on_region_changed(self) -> None:
        if self._syncing_ui:
            return
        bounds = self._clamped_region_bounds()
        if bounds is not None and bounds[1] > bounds[0]:
            self.loop_region_preview.emit(bounds[0], bounds[1])

    def _on_region_change_finished(self) -> None:
        if self._syncing_ui:
            return
        bounds = self._clamped_region_bounds()
        if bounds is not None and self._duration_sec > 0.0:
            self.loop_region_changed.emit(bounds[0], bounds[1])

    def _on_scene_clicked(self, event: object) -> None:
        if self._pyramid is None or self._duration_sec <= 0.0:
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        vb = self._plot.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(event.scenePos()):
            return
        # Avoid fighting with drags of loop region, loop handles, or playhead line.
        for item in self._plot.scene().items(event.scenePos()):
            if isinstance(item, (pg.InfiniteLine, pg.LinearRegionItem)):
                return
        mouse_point = vb.mapSceneToView(event.scenePos())
        x_val = float(mouse_point.x())
        if not math.isfinite(x_val):
            return
        target = max(0.0, min(x_val, self._duration_sec))
        self.set_playhead(target)
        self.playhead_seeked.emit(target)

    def resizeEvent(self, event: object) -> None:
        super().resizeEvent(event)
        self._refresh_waveform()
        self._refresh_grid()
        for idx, name in enumerate(("Bass", "Mid", "Treble")):
            pyramid = self._band_pyramids.get(name)
            if pyramid is not None and not self._band_plots[idx].isHidden():
                self._refresh_band_waveform(idx, pyramid)
