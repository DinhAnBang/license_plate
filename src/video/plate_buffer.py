"""Rebuildable Top-K evidence buffer for tracked video vehicles."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..config import VideoPlateBufferConfig
from ..core.plate_quality import VideoPlateQualityMetrics
if TYPE_CHECKING:
    from .plate_stage import VideoPlateCandidate




_RELEASED_CROP = np.zeros((1, 1, 3), dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class VideoBufferedPlate:
    candidate: VideoPlateCandidate
    quality: VideoPlateQualityMetrics
    crop: np.ndarray

    def __post_init__(self) -> None:
        if (
            not isinstance(self.crop, np.ndarray)
            or self.crop.ndim != 3
            or self.crop.shape[2] != 3
            or self.crop.size == 0
        ):
            raise ValueError("crop must be a non-empty HxWx3 image")
        object.__setattr__(self, "crop", np.ascontiguousarray(self.crop.copy()))


def _without_crop(item: VideoBufferedPlate) -> VideoBufferedPlate:
    """Keep candidate and quality diagnostics while releasing unused pixels."""

    lightweight = object.__new__(VideoBufferedPlate)
    object.__setattr__(lightweight, "candidate", item.candidate)
    object.__setattr__(lightweight, "quality", item.quality)
    object.__setattr__(lightweight, "crop", _RELEASED_CROP)
    return lightweight


class VideoPlateBuffer:
    """Keep per-track evidence lazily and select Top-K crops with Tier-2 rescue."""

    def __init__(self, config: VideoPlateBufferConfig | None = None) -> None:
        self.config = config or VideoPlateBufferConfig()
        self._all: dict[int, list[VideoBufferedPlate]] = {}
        self._eligible: dict[int, list[VideoBufferedPlate]] = {}
        self._fallback: dict[int, list[VideoBufferedPlate]] = {}
        self._selected: dict[int, tuple[VideoBufferedPlate, ...]] = {}
        self._dirty: set[int] = set()

    @property
    def track_ids(self) -> tuple[int, ...]:
        return tuple(sorted(self._all))

    def add(self, item: VideoBufferedPlate) -> None:
        track_id = item.candidate.track_id
        previous = self._all.get(track_id, ())
        if previous and item.candidate.frame_index < previous[-1].candidate.frame_index:
            raise ValueError("out-of-order plate evidence for track")

        reason = self.rejection_reason(item)
        usable_fallback = reason is None or self._is_fallback_eligible(item)
        stored = item if usable_fallback else _without_crop(item)
        self._all.setdefault(track_id, []).append(stored)
        if reason is None:
            self._eligible.setdefault(track_id, []).append(item)
        if usable_fallback:
            self._fallback.setdefault(track_id, []).append(item)
        self._dirty.add(track_id)

    def all_candidates(self, track_id: int) -> tuple[VideoBufferedPlate, ...]:
        return tuple(self._all.get(track_id, ()))

    def selected(self, track_id: int) -> tuple[VideoBufferedPlate, ...]:
        if track_id in self._dirty:
            self._selected[track_id] = self._rebuild(track_id)
            self._dirty.discard(track_id)
        return self._selected.get(track_id, ())

    def eligible_count(self, track_id: int) -> int:
        return len(self._eligible.get(track_id, ()))

    def rejection_reason(self, item: VideoBufferedPlate) -> str | None:
        if item.quality.width < self.config.min_crop_width:
            return "crop_too_narrow"
        if item.quality.height < self.config.min_crop_height:
            return "crop_too_short"
        if item.quality.sharpness_score < self.config.min_sharpness_score:
            return "sharpness_too_low"
        if item.quality.total_score < self.config.min_quality_score:
            return "quality_score_too_low"
        return None

    def _is_fallback_eligible(self, item: VideoBufferedPlate) -> bool:
        if item.quality.width < self.config.min_crop_width:
            return False
        if item.quality.height < self.config.min_crop_height:
            return False
        if item.quality.width < item.quality.height * 0.90:
            return False
        return (
            item.quality.sharpness_score >= self.config.fallback_min_sharpness_score
            and item.quality.total_score >= self.config.fallback_min_quality_score
        )

    @staticmethod
    def _schedule(
        pool: list[VideoBufferedPlate],
        *,
        k_max: int,
        frame_gap: int,
    ) -> tuple[VideoBufferedPlate, ...]:
        """Weighted interval scheduling with a K limit."""

        if not pool or k_max < 1:
            return ()
        items = sorted(
            pool,
            key=lambda item: (item.candidate.frame_index, item.candidate.candidate_index),
        )
        frames = [item.candidate.frame_index for item in items]
        previous = [
            bisect_right(frames, frame - frame_gap, 0, index)
            for index, frame in enumerate(frames)
        ]
        ranks = [
            (
                item.quality.total_score,
                item.quality.sharpness_score,
                item.candidate.plate_confidence,
                item.candidate.frame_index,
                item.candidate.candidate_index,
            )
            for item in items
        ]
        scores = [item.quality.total_score for item in items]

        def objective(indices: tuple[int, ...]) -> tuple:
            return (
                sum(scores[index] for index in indices),
                tuple(sorted((ranks[index] for index in indices), reverse=True)),
            )

        k_limit = min(k_max, len(items))
        dp: list[list[tuple[int, ...] | None]] = [
            [None] * (k_limit + 1) for _ in range(len(items) + 1)
        ]
        for row in dp:
            row[0] = ()
        for count in range(1, len(items) + 1):
            for k in range(1, k_limit + 1):
                skip = dp[count - 1][k]
                prior = dp[previous[count - 1]][k - 1]
                take = prior + (count - 1,) if prior is not None else None
                if skip is None:
                    dp[count][k] = take
                elif take is None:
                    dp[count][k] = skip
                else:
                    dp[count][k] = take if objective(take) >= objective(skip) else skip
        best = max(
            (choice for choice in dp[len(items)] if choice is not None),
            key=objective,
        )
        return tuple(items[index] for index in sorted(best, key=lambda idx: ranks[idx], reverse=True))

    def _rebuild(self, track_id: int) -> tuple[VideoBufferedPlate, ...]:
        primary = self._schedule(
            self._eligible.get(track_id, []),
            k_max=self.config.top_k,
            frame_gap=self.config.min_frame_gap,
        )
        fallback_pool = self._fallback.get(track_id, [])
        if not primary:
            if not fallback_pool:
                return ()
            return self._schedule(
                fallback_pool,
                k_max=min(self.config.top_k, self.config.fallback_top_k),
                frame_gap=self.config.min_frame_gap,
            )
        if len(primary) >= self.config.top_k or not fallback_pool:
            return primary

        selected_frames = [item.candidate.frame_index for item in primary]
        extra_pool = [
            item
            for item in fallback_pool
            if all(
                abs(item.candidate.frame_index - frame) >= self.config.min_frame_gap
                for frame in selected_frames
            )
        ]
        if not extra_pool:
            return primary
        extra = self._schedule(
            extra_pool,
            k_max=self.config.top_k - len(primary),
            frame_gap=self.config.min_frame_gap,
        )
        combined = list(primary) + list(extra)
        return tuple(
            sorted(
                combined,
                key=lambda item: (
                    item.quality.total_score,
                    item.quality.sharpness_score,
                    item.candidate.plate_confidence,
                    item.candidate.frame_index,
                    item.candidate.candidate_index,
                ),
                reverse=True,
            )
        )


__all__ = [
    "VideoBufferedPlate",
    "VideoPlateBuffer",
    "VideoPlateBufferConfig",
]
