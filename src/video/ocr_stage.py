"""Read each retained video plate crop once with the production OCR engine."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from ..config import PipelineConfig
from ..core.ocr import MicroCharNetOCR
from ..core.ocr_fusion import (
    FusedOCRResult,
    OCRFusionCandidate,
    OCRFusionConfig,
    fuse_track,
)
from ..image.plate_rectification import rectify_plate_crop
from .plate_buffer import VideoBufferedPlate, VideoPlateBuffer
from .postprocess_stage import postprocess_video_fused

LOGGER = logging.getLogger(__name__)


def _recognize_one_crop(
    ocr: MicroCharNetOCR,
    item: VideoBufferedPlate,
    track_id: int,
    rank: int,
    *,
    crop_override=None,
) -> OCRFusionCandidate:
    crop = item.crop if crop_override is None else crop_override
    try:
        result = ocr.recognize(crop)
    except Exception as exc:  # noqa: BLE001 - isolate one bad crop
        LOGGER.error(
            "Video OCR failed: track_id=%s rank=%s frame=%s: %s",
            track_id,
            rank,
            item.candidate.frame_index,
            exc,
        )
        if hasattr(ocr, "_counters"):
            ocr._counters.failure_count += 1  # type: ignore[attr-defined]
        return OCRFusionCandidate(
            track_id=track_id,
            frame_index=item.candidate.frame_index,
            rank=rank,
            raw_text="",
            ocr_confidence=0.0,
            quality_score=item.quality.total_score,
            char_confidences=None,
            plate_confidence=item.candidate.plate_confidence,
            status="decode_failed",
        )
    return OCRFusionCandidate(
        track_id=track_id,
        frame_index=item.candidate.frame_index,
        rank=rank,
        raw_text=result.text,
        ocr_confidence=result.confidence,
        quality_score=item.quality.total_score,
        char_confidences=result.char_confidences,
        plate_confidence=item.candidate.plate_confidence,
        status=result.status,
    )


def recognize_video_topk(
    buffer: VideoPlateBuffer,
    ocr: MicroCharNetOCR,
    track_ids: tuple[int, ...],
) -> tuple[OCRFusionCandidate, ...]:
    candidates: list[OCRFusionCandidate] = []
    for track_id in track_ids:
        for rank, item in enumerate(buffer.selected(track_id), start=1):
            candidates.append(_recognize_one_crop(ocr, item, track_id, rank))
    return tuple(candidates)


def rescue_track_with_rectification(
    track_id: int,
    selected_items: Sequence[VideoBufferedPlate],
    existing_candidates: Sequence[OCRFusionCandidate],
    ocr: MicroCharNetOCR,
    vehicle_class_name: str,
    config: PipelineConfig,
) -> FusedOCRResult | None:
    """Retry OCR with perspective rectification only when raw fusion is invalid."""

    if not selected_items:
        return None
    by_rank = {candidate.rank: candidate for candidate in existing_candidates}
    rectified_candidates: list[OCRFusionCandidate] = []
    any_rectified = False
    for rank, item in enumerate(selected_items, start=1):
        try:
            rect = rectify_plate_crop(item.crop, item.candidate.plate_class_name)
        except Exception:  # noqa: BLE001 - keep existing crop on rectification failure
            rect = None
        if rect is not None and rect.applied:
            any_rectified = True
            rectified_candidates.append(
                _recognize_one_crop(ocr, item, track_id, rank, crop_override=rect.crop)
            )
        elif rank in by_rank:
            rectified_candidates.append(by_rank[rank])
        else:
            rectified_candidates.append(_recognize_one_crop(ocr, item, track_id, rank))

    if not any_rectified:
        return None
    rescued_fusion = fuse_track(track_id, rectified_candidates, config=config.fusion)
    if not rescued_fusion.valid_candidate_count:
        return None
    post = postprocess_video_fused(
        rescued_fusion.raw_text,
        rescued_fusion.confidence,
        vehicle_class_name,
        config=config.vietnam,
        char_confidences=rescued_fusion.char_confidences,
    )
    if not post.valid or rescued_fusion.confidence < config.low_confidence_threshold:
        return None
    return rescued_fusion


__all__ = ["recognize_video_topk", "rescue_track_with_rectification"]
