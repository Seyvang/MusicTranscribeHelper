"""Unit tests for transcribe.audio.engine."""

from __future__ import annotations

import threading

import numpy as np
import pytest

from transcribe.audio.engine import AudioEngine


class FakeStream:
    def __init__(self, samplerate, channels, dtype, blocksize, callback) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self.dtype = dtype
        self.blocksize = blocksize
        self.callback = callback
        self.active = False
        self.closed = False

    def start(self) -> None:
        self.active = True

    def stop(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False
        self.closed = True


def test_engine_sequential_playback_and_end_of_track() -> None:
    ended_calls: list[bool] = []
    streams: list[FakeStream] = []

    def factory(**kwargs):
        s = FakeStream(**kwargs)
        streams.append(s)
        return s

    engine = AudioEngine(
        blocksize=4,
        stream_factory=factory,
        on_playback_ended=lambda: ended_calls.append(True),
    )

    # 10 frames with distinct values 0..9
    buf = np.repeat(np.arange(10, dtype=np.float32)[:, None], 2, axis=1)
    engine.load_buffer(buf, sample_rate=10)
    engine.play()
    assert engine.is_playing
    assert len(streams) == 1 and streams[0].active

    out = np.zeros((4, 2), dtype=np.float32)
    engine._audio_callback(out, 4, None, None)
    np.testing.assert_allclose(out[:, 0], [0, 1, 2, 3])
    assert engine.frame_cursor == 4

    # Pause preserves exact cursor/song_time
    engine.pause()
    assert not engine.is_playing
    assert engine.get_song_time() == pytest.approx(0.4)
    silent = np.ones((4, 2), dtype=np.float32)
    engine._audio_callback(silent, 4, None, None)
    np.testing.assert_allclose(silent, 0.0)
    assert engine.frame_cursor == 4

    # Resume and hit end of track
    engine.play()
    engine._audio_callback(out, 4, None, None)
    np.testing.assert_allclose(out[:, 0], [4, 5, 6, 7])
    engine._audio_callback(out, 4, None, None)
    np.testing.assert_allclose(out[:, 0], [8, 9, 0, 0])
    assert not engine.is_playing
    assert ended_calls == [True]
    engine.close()
    assert streams[0].closed


def test_engine_zero_gap_ab_looping() -> None:
    streams: list[FakeStream] = []
    engine = AudioEngine(blocksize=4, stream_factory=lambda **kw: streams.append(FakeStream(**kw)) or streams[-1])

    # 100 frames at 100 Hz -> 1.00 sec
    buf = np.repeat(np.arange(100, dtype=np.float32)[:, None], 2, axis=1)
    engine.load_buffer(buf, sample_rate=100)

    # Loop [0.10s, 0.16s) -> samples [10, 16) (6 samples long)
    engine.set_loop(True, start_sec=0.10, end_sec=0.16)
    assert engine.loop_sample_bounds == (10, 16)

    engine.seek_song_time(0.14)  # cursor = 14
    engine.play()

    # Request 5 frames: should get [14, 15, 10, 11, 12] in ONE callback!
    out = np.zeros((5, 2), dtype=np.float32)
    ended = engine.fill_output(out)
    assert ended is False
    np.testing.assert_allclose(out[:, 0], [14, 15, 10, 11, 12])
    assert engine.frame_cursor == 13

    # Very short loop [10, 13) (3 frames) with 8-frame callback -> wraps multiple times cleanly
    engine.set_loop(True, start_sec=0.10, end_sec=0.13)
    engine.seek_song_time(0.11)  # cursor = 11
    out8 = np.zeros((8, 2), dtype=np.float32)
    engine.fill_output(out8)
    np.testing.assert_allclose(out8[:, 0], [11, 12, 10, 11, 12, 10, 11, 12])
    assert engine.frame_cursor == 10

    engine.stop()
    assert not engine.is_playing
    assert engine.frame_cursor == 10
    engine.close()


def test_engine_speed_swap_preserves_song_time_and_loop_bounds() -> None:
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    sr = 100
    buf_1x = np.zeros((200, 2), dtype=np.float32)  # 2.0s at 100Hz
    engine.load_buffer(buf_1x, sample_rate=sr)
    engine.set_loop(True, start_sec=0.50, end_sec=1.00)
    engine.seek_song_time(0.75)

    # Swap to 0.5x stretched buffer (400 frames)
    buf_half = np.ones((400, 2), dtype=np.float32)
    engine.set_active_audio(buf_half, speed=0.5)

    assert engine.speed == pytest.approx(0.5)
    assert engine.frame_cursor == 150  # 0.75 * 100 / 0.5
    assert engine.get_song_time() == pytest.approx(0.75)
    assert engine.loop_sample_bounds == (100, 200)  # [0.5s, 1.0s] * 100 / 0.5


def test_engine_clear_loop_and_toggle_preserve_bounds() -> None:
    engine = AudioEngine(stream_factory=lambda **kw: FakeStream(**kw))
    buf = np.zeros((200, 2), dtype=np.float32)
    engine.load_buffer(buf, sample_rate=100)

    engine.set_loop(True, 0.25, 0.75)
    assert engine.loop_sample_bounds == (25, 75)

    # Disabling without bounds preserves stored A/B bounds.
    engine.set_loop(False)
    assert engine.loop_sample_bounds == (25, 75)
    engine.set_loop(True)
    assert engine.loop_sample_bounds == (25, 75)

    # Clearing loop resets bounds to full track and clears stored seconds.
    engine.clear_loop()
    assert engine.loop_sample_bounds == (0, 200)
    engine.set_loop(True)
    assert engine.loop_sample_bounds == (0, 200)


def test_engine_concurrent_loop_changes_during_playback_and_stream_start_no_deadlock() -> None:
    class CallbackOnStartStream(FakeStream):
        def start(self) -> None:
            super().start()
            # Simulate PortAudio spawning/waiting on audio callback thread during start().
            t = threading.Thread(
                target=lambda: self.callback(np.zeros((4, 2), dtype=np.float32), 4, None, None)
            )
            t.start()
            t.join(timeout=2.0)
            assert not t.is_alive(), "Deadlock detected while starting stream!"

    engine = AudioEngine(blocksize=4, stream_factory=lambda **kw: CallbackOnStartStream(**kw))
    buf = np.repeat(np.arange(1000, dtype=np.float32)[:, None], 2, axis=1)
    engine.load_buffer(buf, sample_rate=100)
    engine.play()

    errors: list[Exception] = []
    stop_flag = threading.Event()

    def audio_worker() -> None:
        out = np.zeros((16, 2), dtype=np.float32)
        try:
            while not stop_flag.is_set():
                engine.fill_output(out)
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=audio_worker)
    worker.start()

    try:
        for i in range(100):
            a = (i % 5) * 0.5
            b = a + 0.4 + (i % 3) * 0.2
            engine.set_loop(i % 2 == 0, a, b)
            if i % 10 == 0:
                engine.clear_loop()
    finally:
        stop_flag.set()
        worker.join(timeout=2.0)

    assert not errors
    engine.close()


def test_engine_play_failure_and_mono_normalization() -> None:
    def failing_factory(**_kw):
        raise RuntimeError("No audio device")

    engine = AudioEngine(stream_factory=failing_factory)
    engine.load_buffer(np.ones((100, 2), dtype=np.float32), sample_rate=100)
    with pytest.raises(RuntimeError):
        engine.play()
    assert not engine.is_playing

    # Mono active audio buffer is normalized to stereo cleanly.
    mono = np.ones((200, 1), dtype=np.float32) * 0.5
    engine.set_active_audio(mono, speed=0.5, song_time=0.2)
    out = np.zeros((4, 2), dtype=np.float32)
    engine._is_playing = True
    engine.fill_output(out)
    np.testing.assert_allclose(out, 0.5)
