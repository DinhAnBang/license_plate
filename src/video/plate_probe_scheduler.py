"""Choose when a tracked vehicle needs another plate-model probe."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..config import VideoConfig
from .plate_buffer import VideoPlateBuffer
from .tracking import TrackedVehicle


@dataclass(slots=True)
class _ProbeState:
    last_frame: int | None = None
    cooldown_until: int = -1
    best_vehicle_area: float = 0.0


class PlateProbeScheduler:
    """Probe on measured frames, then pause when enough good crops exist.

    The cooldown can end early if the vehicle grows substantially; a
    reidentified track is probed immediately. OCR remains a separate final step.
    """

    def __init__(self, config: VideoConfig) -> None:
        self.config = config
        self._states: dict[int, _ProbeState] = {}

    def due_tracks(
        self, tracked: Sequence[TrackedVehicle], *, frame_index: int,
        detection_ran: bool,
    ) -> set[int]:
        if not detection_ran:
            return set()
        due: set[int] = set()
        for vehicle in tracked:
            state = self._states.setdefault(vehicle.track_id, _ProbeState())
            x1, y1, x2, y2 = vehicle.detection.bbox
            width = max(0, x2 - x1)
            height = max(0, y2 - y1)
            if (
                width < self.config.min_probe_vehicle_width
                or height < self.config.min_probe_vehicle_height
            ):
                continue
            if vehicle.reidentified:
                due.add(vehicle.track_id)
                continue
            if (
                state.last_frame is not None
                and frame_index - state.last_frame < self.config.plate_probe_min_gap_frames
            ):
                continue
            area = float(width * height)
            grew = (
                state.best_vehicle_area > 0.0
                and area >= state.best_vehicle_area * self.config.plate_early_stop_area_growth
            )
            if frame_index >= state.cooldown_until or grew:
                due.add(vehicle.track_id)
        return due

    def record_probes(self, track_ids: set[int], *, frame_index: int) -> None:
        for track_id in track_ids:
            self._states.setdefault(track_id, _ProbeState()).last_frame = frame_index

    def record_crop(
        self, buffer: VideoPlateBuffer, *, track_id: int, frame_index: int,
    ) -> None:
        if buffer.eligible_count(track_id) < self.config.plate_early_stop_min_eligible:
            return
        selected = buffer.selected(track_id)
        if not selected:
            return
        best = max(
            selected,
            key=lambda item: (
                item.quality.total_score,
                item.quality.sharpness_score,
                item.candidate.plate_confidence,
            ),
        )
        x1, y1, x2, y2 = best.candidate.vehicle_bbox
        state = self._states.setdefault(track_id, _ProbeState())
        state.best_vehicle_area = float(max(0, x2 - x1) * max(0, y2 - y1))
        state.cooldown_until = frame_index + self.config.plate_early_stop_recheck_frames


__all__ = ["PlateProbeScheduler"]
