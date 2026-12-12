"""PyQtGraph waveform timeline with playhead, A/B loop region, and markers."""

from __future__ import annotations

import math

import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QVBoxLayout, QWidget

from transcribe.analysis.waveform import PeakPyramid
from transcribe.state import Marker


class TimelineWidget(QWidget):
    """Interactive waveform timeline displaying peaks, playhead, A/B loop, and markers."""

    playhead_seeked = Signal(float)
    loop_region_preview = Signal(float, float)
    loop_region_changed = Signal(float, float)
    marker_clicked = Signal(int)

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

        self._plot.sigXRangeChanged.connect(self._on_x_range_changed)
        self._plot.scene().sigMouseClicked.connect(self._on_scene_clicked)

    @property
    def plot_widget(self) -> pg.PlotWidget:
        return self._plot

    def set_waveform(self, pyramid: PeakPyramid | None) -> None:
        """Attach a new PeakPyramid and reset view bounds."""
        self._pyramid = pyramid
        self.clear_markers()
        self.set_loop_region(None, None, enabled=False)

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
