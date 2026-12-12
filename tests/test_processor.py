"""Unit tests for transcribe.audio.processor."""

from __future__ import annotations

import os
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PySide6.QtCore import QCoreApplication

from transcribe.audio import processor
from transcribe.audio.processor import (
    StretchCoordinator,
    TimeStretchError,
    ensure_rubberband_on_path,
    find_rubberband_executable,
    stretch_audio,
)


def test_find_and_ensure_rubberband_in_bin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "rubberband.exe"
    exe.write_text("stub")

    monkeypatch.setenv("PATH", "")
    assert find_rubberband_executable(bin_dir) == exe

    found = ensure_rubberband_on_path(bin_dir)
    assert found == exe
    assert str(bin_dir) in os.environ["PATH"].split(os.pathsep)


def test_stretch_audio_passthrough_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = np.ones((1000, 2), dtype=np.float32) * 0.25

    # 1.0x returns exact same object without calling rubberband
    with patch("transcribe.audio.processor.pyrb.time_stretch") as mock_rb:
        out = stretch_audio(audio, 44100, 1.0)
        assert out is audio
        mock_rb.assert_not_called()

    # Missing rubberband raises TimeStretchError
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setattr("transcribe.audio.processor.shutil.which", lambda _name: None)
    with pytest.raises(TimeStretchError):
        stretch_audio(audio, 44100, 0.75, bin_dir=empty_bin)


def test_stretch_audio_with_mocked_pyrubberband(tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    audio = np.ones((1000, 2), dtype=np.float32) * 0.5
    fake_stretched = np.ones((2000, 2), dtype=np.float64) * 0.5

    with patch("transcribe.audio.processor.pyrb.time_stretch", return_value=fake_stretched) as mock_rb:
        out = stretch_audio(audio, 44100, 0.5, bin_dir=bin_dir)
        mock_rb.assert_called_once()
        _, kwargs = mock_rb.call_args
        assert kwargs["rate"] == pytest.approx(0.5)
        assert out.dtype == np.float32
        assert out.shape == (2000, 2)
        assert out.flags["C_CONTIGUOUS"]


def test_stretch_coordinator_supersedes_stale_requests(qtbot, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    coord = StretchCoordinator(bin_dir=bin_dir)
    audio = np.ones((500, 2), dtype=np.float32)

    # 1.0x emits stretch_ready synchronously without worker
    ready_events: list[tuple[float, int]] = []
    coord.stretch_ready.connect(lambda spd, buf: ready_events.append((spd, buf.shape[0])))
    coord.request_stretch(audio, 44100, 1.0)
    assert ready_events == [(1.0, 500)]
    ready_events.clear()

    def slow_mock_stretch(y, sr, rate):
        time.sleep(0.05)
        out_len = int(round(y.shape[0] / rate))
        return np.ones((out_len, 2), dtype=np.float32)

    with patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=slow_mock_stretch):
        coord.request_stretch(audio, 44100, 0.5)
        coord.request_stretch(audio, 44100, 0.75)
        assert coord.wait_for_done(5000)
        QCoreApplication.processEvents()

    # Only the latest request (0.75x) should emit stretch_ready.
    assert len(ready_events) == 1
    assert ready_events[0][0] == pytest.approx(0.75)
    assert ready_events[0][1] == int(round(500 / 0.75))


def test_stretch_coordinator_failure_signal(qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_bin = tmp_path / "empty_bin"
    empty_bin.mkdir()
    monkeypatch.setattr(processor.shutil, "which", lambda _name: None)

    coord = StretchCoordinator(bin_dir=empty_bin)
    failures: list[tuple[float, str]] = []
    coord.stretch_failed.connect(lambda spd, msg: failures.append((spd, msg)))

    audio = np.ones((200, 2), dtype=np.float32)
    coord.request_stretch(audio, 44100, 0.5)
    assert coord.wait_for_done(5000)
    QCoreApplication.processEvents()

    assert len(failures) == 1
    assert failures[0][0] == pytest.approx(0.5)
    assert "rubberband" in failures[0][1].lower()


def test_stretch_coordinator_cancel_pending(qtbot, tmp_path: Path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "rubberband.exe").write_text("stub")

    coord = StretchCoordinator(bin_dir=bin_dir)
    ready: list[float] = []
    coord.stretch_ready.connect(lambda spd, _buf: ready.append(spd))

    def slow_stretch(y, sr, rate):
        time.sleep(0.05)
        return np.zeros((y.shape[0], 2), dtype=np.float32)

    with patch("transcribe.audio.processor.pyrb.time_stretch", side_effect=slow_stretch):
        coord.request_stretch(np.ones((200, 2), dtype=np.float32), 44100, 0.5)
        coord.cancel_pending()
        assert coord.wait_for_done(5000)
        QCoreApplication.processEvents()

    assert ready == []
