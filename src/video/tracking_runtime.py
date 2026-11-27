"""Reusable video detection, validation, and tracking runtime."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace

import numpy as np

from ..core.vehicle_detector import VehicleDetector
from ..config import VehicleTrackingConfig, VehicleValidationConfig
from .source import VideoReader
from .tracking import (
    TrackedVehicle,
    VehicleTracker,
)
from .vehicle_validation import (
    ValidatedVehicleDetection,
    validate_frame_detections,
)


@dataclass(frozen=True, slots=True)
class TrackedVideoObservation:
    """One decoded frame after vehicle validation and tracking."""

    frame_index: int
    timestamp_seconds: float
    image: np.ndarray
    fps: float
    frame_count_metadata: int
    width: int
    height: int
    validated: tuple[ValidatedVehicleDetection, ...]
    accepted: tuple[ValidatedVehicleDetection, ...]
    rejected: tuple[ValidatedVehicleDetection, ...]
    tracked: tuple[TrackedVehicle, ...]
    active_track_ids: tuple[int, ...]
    lost_track_ids: tuple[int, ...]
    created_track_count: int
    reidentified_count: int
    removed_track_ids: tuple[int, ...]
    tracking_frame_stats: dict[str, int]
    tracking_counters: dict[str, int]
    track_history: dict[int, dict[str, object]]
    vehicle_detection_ran: bool = True


def iter_tracked_video_frames(
    source: str,
    *,
    detector: VehicleDetector,
    validation_config: VehicleValidationConfig | None = None,
    tracking_config: VehicleTrackingConfig | None = None,
    detection_interval_frames: int = 1,
    target_detection_interval_seconds: float | None = None,
    max_frames: int | None = None,
    copy_history_per_frame: bool = False,
) -> Iterator[TrackedVideoObservation]:
    """Yield one shared vehicle-tracking result per video frame."""

    if detection_interval_frames < 1:
        raise ValueError("detection_interval_frames must be positive")
    if target_detection_interval_seconds is not None and target_detection_interval_seconds <= 0.0:
        raise ValueError("target_detection_interval_seconds must be positive")

    selected_validation = validation_config or VehicleValidationConfig()
    selected_tracking = tracking_config or VehicleTrackingConfig()
    eligibility_validation = replace(
        selected_validation,
        min_confidence=min(
            selected_validation.min_confidence,
            selected_tracking.low_confidence,
        ),
    )
    with VideoReader(source) as reader:
        metadata = reader.metadata
        effective_interval = detection_interval_frames
        if target_detection_interval_seconds is not None:
            effective_interval = max(
                detection_interval_frames,
                round(metadata.fps * target_detection_interval_seconds),
            )
        tracker = VehicleTracker(
            fps=metadata.fps,
            config=selected_tracking,
            detection_interval_frames=effective_interval,
        )
        frames_read = 0
        for video_frame in reader:
            if max_frames is not None and frames_read >= max_frames:
                break
            vehicle_detection_ran = (
                video_frame.frame_index % effective_interval == 0
            )
            if vehicle_detection_ran:
                detections = tuple(detector.detect(video_frame.image))
                validated = validate_frame_detections(
                    detections,
                    frame_width=metadata.width,
                    frame_height=metadata.height,
                    config=eligibility_validation,
                )
                eligible_indices = [
                    index for index, item in enumerate(validated) if item.accepted
                ]
                eligible = tuple(validated[index] for index in eligible_indices)
                tracked = tracker.advance(
                    tuple(item.detection for item in eligible),
                    frame_index=video_frame.frame_index,
                )
                matched_indices = {
                    eligible_indices[index]
                    for index in tracker.last_detection_indices
                }
                validated = tuple(
                    item if not item.accepted or index in matched_indices else
                    replace(item, accepted=False, reasons=("unmatched_low_confidence",))
                    for index, item in enumerate(validated)
                )
                accepted = tuple(item for item in validated if item.accepted)
                rejected = tuple(item for item in validated if not item.accepted)
            else:
                validated = ()
                accepted = ()
                rejected = ()
                tracked = tracker.advance(
                    None,
                    frame_index=video_frame.frame_index,
                    frame_width=metadata.width,
                    frame_height=metadata.height,
                )
            yield TrackedVideoObservation(
                frame_index=video_frame.frame_index,
                timestamp_seconds=video_frame.timestamp_seconds,
                image=video_frame.image,
                fps=metadata.fps,
                frame_count_metadata=metadata.frame_count,
                width=metadata.width,
                height=metadata.height,
                validated=validated,
                accepted=accepted,
                rejected=rejected,
                tracked=tracked,
                active_track_ids=tracker.active_track_ids,
                lost_track_ids=tracker.lost_track_ids,
                created_track_count=tracker.created_track_count,
                reidentified_count=tracker.reidentified_count,
                removed_track_ids=tracker.removed_track_ids,
                tracking_frame_stats=dict(tracker.last_frame_stats),
                tracking_counters=dict(tracker.counters),
                track_history=(
                    {
                        key: {**value, "events": list(value["events"])}
                        for key, value in tracker.history.items()
                    }
                    if copy_history_per_frame
                    else tracker.history
                ),
                vehicle_detection_ran=vehicle_detection_ran,
            )
            frames_read += 1


__all__ = ["TrackedVideoObservation", "iter_tracked_video_frames"]
