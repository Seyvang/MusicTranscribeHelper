"""Multi-resolution min/max waveform peak pyramid for responsive timeline zooming."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

DEFAULT_BLOCK_SIZES: tuple[int, ...] = (64, 256, 1024, 4096)


@dataclass(frozen=True, slots=True)
class PeakLevel:
    """Precomputed min/max peak arrays for a single block size."""

    block_size: int
    mins: np.ndarray
    maxs: np.ndarray

    @property
    def num_blocks(self) -> int:
        return int(self.mins.shape[0])


class PeakPyramid:
    """Multi-resolution min/max envelope cache over an audio buffer."""

    def __init__(
        self,
        audio: np.ndarray,
        sample_rate: int,
        block_sizes: tuple[int, ...] = DEFAULT_BLOCK_SIZES,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if not block_sizes:
            raise ValueError("block_sizes must be non-empty")

        arr = np.asarray(audio, dtype=np.float32)
        if arr.ndim == 1:
            frame_min = arr
            frame_max = arr
        elif arr.ndim == 2:
            frame_min = arr.min(axis=1)
            frame_max = arr.max(axis=1)
        else:
            raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

        self.sample_rate = int(sample_rate)
        self.num_frames = int(frame_min.shape[0])
        self.duration_sec = self.num_frames / self.sample_rate
        self.block_sizes = tuple(sorted(set(int(b) for b in block_sizes if b > 0)))
        if not self.block_sizes:
            raise ValueError("block_sizes must contain positive integers")

        self._frame_min = np.ascontiguousarray(frame_min, dtype=np.float32)
        self._frame_max = np.ascontiguousarray(frame_max, dtype=np.float32)
        self.levels: dict[int, PeakLevel] = {
            block_size: self._build_level(block_size) for block_size in self.block_sizes
        }

    def _build_level(self, block_size: int) -> PeakLevel:
        if self.num_frames == 0:
            empty = np.zeros(0, dtype=np.float32)
            return PeakLevel(block_size=block_size, mins=empty, maxs=empty)

        full_blocks = self.num_frames // block_size
        remainder = self.num_frames % block_size

        parts_min: list[np.ndarray] = []
        parts_max: list[np.ndarray] = []

        if full_blocks > 0:
            limit = full_blocks * block_size
            reshaped_min = self._frame_min[:limit].reshape(full_blocks, block_size)
            reshaped_max = self._frame_max[:limit].reshape(full_blocks, block_size)
            parts_min.append(reshaped_min.min(axis=1))
            parts_max.append(reshaped_max.max(axis=1))

        if remainder > 0:
            tail_start = full_blocks * block_size
            parts_min.append(np.array([self._frame_min[tail_start:].min()], dtype=np.float32))
            parts_max.append(np.array([self._frame_max[tail_start:].max()], dtype=np.float32))

        mins = np.concatenate(parts_min) if len(parts_min) > 1 else parts_min[0]
        maxs = np.concatenate(parts_max) if len(parts_max) > 1 else parts_max[0]
        return PeakLevel(
            block_size=block_size,
            mins=np.ascontiguousarray(mins, dtype=np.float32),
            maxs=np.ascontiguousarray(maxs, dtype=np.float32),
        )

    def select_level(self, start_sec: float, end_sec: float, target_bins: int = 1000) -> PeakLevel:
        """Select the coarsest pyramid level that still provides >= target_bins resolution."""
        if not math.isfinite(start_sec):
            start_sec = 0.0
        if not math.isfinite(end_sec):
            end_sec = self.duration_sec
        target = max(1, int(target_bins))
        start_sample = max(0, min(self.num_frames, int(start_sec * self.sample_rate)))
        end_sample = max(0, min(self.num_frames, int(np.ceil(end_sec * self.sample_rate))))
        visible_samples = max(1, end_sample - start_sample)

        ideal_block = visible_samples / target
        # Pick the largest block_size <= ideal_block, falling back to the finest level.
        chosen = self.block_sizes[0]
        for block_size in self.block_sizes:
            if block_size <= ideal_block:
                chosen = block_size
            else:
                break
        return self.levels[chosen]

    def query(
        self,
        start_sec: float,
        end_sec: float,
        target_bins: int = 1000,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (times_sec, mins, maxs) for the requested time window and target bin count."""
        if (
            self.num_frames == 0
            or not math.isfinite(start_sec)
            or not math.isfinite(end_sec)
            or end_sec <= start_sec
        ):
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty

        start_sample = max(0, int(np.floor(start_sec * self.sample_rate)))
        end_sample = min(self.num_frames, int(np.ceil(end_sec * self.sample_rate)))
        if end_sample <= start_sample:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty

        visible_samples = end_sample - start_sample
        finest_block = self.block_sizes[0]

        # When zoomed in very tightly, return sample-accurate values rather than coarse blocks.
        if visible_samples <= max(target_bins, finest_block * 2):
            times = np.arange(start_sample, end_sample, dtype=np.float64) / self.sample_rate
            return (
                times,
                self._frame_min[start_sample:end_sample],
                self._frame_max[start_sample:end_sample],
            )

        level = self.select_level(start_sec, end_sec, target_bins=target_bins)
        b = level.block_size
        start_block = max(0, start_sample // b)
        end_block = min(level.num_blocks, int(np.ceil(end_sample / b)))

        mins = level.mins[start_block:end_block]
        maxs = level.maxs[start_block:end_block]
        block_indices = np.arange(start_block, end_block, dtype=np.float64)
        times = ((block_indices + 0.5) * b) / self.sample_rate
        times = np.clip(times, 0.0, self.duration_sec)
        return times, mins, maxs
