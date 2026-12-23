"""Still-image ALPR execution using shared detection and OCR stages."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2

from ..core.vehicle_detector import VehicleDetection
from .ocr_stage import run_ocr_on_image_candidates
from .pipeline_support import _debug_ocr, _ms, _write_json
from .plate_rectification import PlateRectificationResult, rectify_plate_crop
from .renderer import (
    draw_box as _draw_box,
    draw_quad as _draw_quad,
    plate_display_label as _plate_display_label,
)
from .plate_buffer import BufferedPlateCandidate
from .plate_ownership import TemporalPlateOwnershipResolver
from ..core.plate_quality import crop_plate_from_frame, score_plate_quality
from .plate_stage import buffered_plate_candidate, detect_vehicle_plates
from .plate_types import ImagePlateCandidate
from .result_finalizer import finalize_vehicle
from .result_serialization import serialize_vehicle_result
from ..core.plate_postprocess import (
    postprocess_vietnam_plate,
    preferred_family_for_vehicle_class,
)
from .vehicle_inference import (
    infer_preferred_family_from_plate,
    infer_vehicle_type_from_plate,
)
from .vehicle_stage import detect_image_vehicles


def run_image(
    self,
    path: str | Path,
    *,
    output: str | Path | None = None,
    save_annotated: bool = False,
    save_topk_crops: bool = False,
    debug: bool | None = None,
    write_json: bool = True,
) -> dict[str, Any]:
    source = Path(path)
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError(f"Could not decode image: {source}")
    detailed = self.debug if debug is None else debug
    output_path = self._output_path(source, output)
    artifact_stem = self._artifact_stem(source, output_path, output)
    frame_height, frame_width = image.shape[:2]
    overall_started = time.perf_counter()
    vehicle_inference_before = getattr(self.vehicle_detector, "total_inference_seconds", 0.0)
    plate_calls_before = self.plate_detector.detect_call_count
    plate_seconds_before = self.plate_detector.total_processing_seconds
    plate_inference_before = getattr(self.plate_detector, "total_inference_seconds", 0.0)
    ocr_calls_before = self.ocr_engine.inference_count
    ocr_ms_before = self.ocr_engine.timing_totals["total_ms_per_crop"] * ocr_calls_before
    stage = time.perf_counter()
    vehicles = detect_image_vehicles(
        image, self.vehicle_detector, self.config.vehicle.image_confidence,
    )
    detected_vehicle_count = len(vehicles)
    vehicle_seconds = time.perf_counter() - stage
    annotated = image.copy() if save_annotated else None
    raw: list[ImagePlateCandidate] = []
    for vehicle_index, vehicle in enumerate(vehicles):
        if annotated is not None:
            _draw_box(annotated, vehicle.bbox, f"{vehicle_index} {vehicle.class_name}", (0, 200, 0))
        raw.extend(
            detect_vehicle_plates(
                image, vehicle, vehicle_index, self.plate_detector, 0,
            )
        )
    full_image_fallback = detected_vehicle_count == 0
    if full_image_fallback:
        # A clear plate must not be discarded just because the vehicle model
        # misses an unusual viewpoint. No vehicle box/class is inferred here.
        for plate in self.plate_detector.detect(image):
            index = len(vehicles)
            vehicles.append(VehicleDetection(
                class_id=-1,
                class_name="unknown",
                confidence=0.0,
                bbox=(0, 0, frame_width, frame_height),
            ))
            raw.append(ImagePlateCandidate(
                frame_index=0,
                vehicle_index=index,
                vehicle_class_id=-1,
                vehicle_class_name="unknown",
                vehicle_confidence=0.0,
                vehicle_bbox=(0, 0, frame_width, frame_height),
                plate_class_id=plate.class_id,
                plate_class_name=plate.class_name,
                plate_confidence=plate.confidence,
                plate_bbox=plate.bbox,
            ))
        # The full-image detector has already deduplicated its own detections.
        plate_candidates = tuple(raw)
        ownership_seconds = 0.0
    else:
        owner = TemporalPlateOwnershipResolver(self.config.image.ownership)
        stage = time.perf_counter()
        resolution = owner.resolve(0, raw)
        ownership_seconds = time.perf_counter() - stage
        plate_candidates = resolution.candidates
    selected = {candidate.vehicle_index: candidate for candidate in plate_candidates}
    image_candidates: list[BufferedPlateCandidate] = []
    rectification_by_index: dict[int, PlateRectificationResult] = {}
    rectification_seconds = 0.0
    quality_seconds = 0.0
    for plate in plate_candidates:
        crop = crop_plate_from_frame(image, plate.plate_bbox)
        if crop is None:
            continue
        stage = time.perf_counter()
        rectification = rectify_plate_crop(crop, plate.plate_class_name)
        rectification_seconds += time.perf_counter() - stage
        rectification_by_index[plate.vehicle_index] = rectification
        crop = rectification.crop
        stage = time.perf_counter()
        quality = score_plate_quality(crop, plate.plate_confidence, self.config.image.quality)
        quality_seconds += time.perf_counter() - stage
        image_candidates.append(buffered_plate_candidate(plate, crop, quality))
        if save_topk_crops:
            crop_path = output_path.parent / "crops" / f"vehicle_{plate.vehicle_index}.jpg"
            crop_path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(crop_path), crop):
                raise OSError(f"Could not write crop: {crop_path}")
    ocr_results = run_ocr_on_image_candidates(image_candidates, self.ocr_engine, debug=detailed)
    ocr_by_index = {candidate.vehicle_index: candidate for candidate in ocr_results}
    final_rows: list[dict[str, Any]] = []
    postprocess_seconds = 0.0
    for index, vehicle in enumerate(vehicles):
        plate = selected.get(index)
        ocr = ocr_by_index.get(index)
        raw_text = ocr.raw_text if ocr else ""
        confidence = ocr.ocr_confidence if ocr else 0.0
        if vehicle.class_name != "unknown":
            preferred_family = preferred_family_for_vehicle_class(vehicle.class_name)
        elif plate is not None and ocr is not None:
            preferred_family = infer_preferred_family_from_plate(
                plate.plate_class_name,
                ocr.line_texts,
                raw_text,
                plate_bbox=plate.plate_bbox,
            )
        else:
            preferred_family = None
        stage = time.perf_counter()
        normalized = postprocess_vietnam_plate(
            raw_text,
            confidence,
            self.config.vietnam,
            char_confidences=ocr.char_confidences if ocr else None,
            preferred_family=preferred_family,
        )
        postprocess_seconds += time.perf_counter() - stage
        inferred_vehicle = (
            infer_vehicle_type_from_plate(
                plate.plate_class_name,
                ocr.line_texts,
                normalized,
                plate_bbox=plate.plate_bbox,
                plate_confidence=plate.plate_confidence,
            )
            if vehicle.class_name == "unknown" and plate is not None and ocr is not None
            else None
        )
        if vehicle.class_name != "unknown":
            effective_class_id = vehicle.class_id
            effective_class_name = vehicle.class_name
            vehicle_type_source = "detector"
            finalizer_class_id = vehicle.class_id
            finalizer_class_name = vehicle.class_name
        elif inferred_vehicle is not None:
            effective_class_id, effective_class_name = inferred_vehicle
            vehicle_type_source = "plate_inference"
            inferred_preferred = preferred_family_for_vehicle_class(effective_class_name)
            if normalized.format_family is None or inferred_preferred == normalized.format_family:
                finalizer_class_id = effective_class_id
                finalizer_class_name = effective_class_name
            else:
                finalizer_class_id = vehicle.class_id
                finalizer_class_name = vehicle.class_name
        else:
            effective_class_id = vehicle.class_id
            effective_class_name = vehicle.class_name
            vehicle_type_source = "unknown"
            finalizer_class_id = vehicle.class_id
            finalizer_class_name = vehicle.class_name
        final = finalize_vehicle(
            identity_key="vehicle_index", identity=index,
            vehicle_class_id=finalizer_class_id, vehicle_class_name=finalizer_class_name,
            first_frame=None, last_frame=None,
            vehicle_observation_count=0 if full_image_fallback else 1,
            plate_observation_count=int(plate is not None),
            plate_layout=plate.plate_class_name if plate else None,
            best_plate_bbox=plate.plate_bbox if plate else None,
            best_plate_frame=None, postprocessed=normalized, fusion=None,
            ocr_candidate_count=int(ocr is not None),
            low_confidence_threshold=self.config.low_confidence_threshold,
            plate_detection_confidence=plate.plate_confidence if plate else None,
        )
        row = serialize_vehicle_result(final)
        row["vehicle"]["class_id"] = int(effective_class_id)
        row["vehicle"]["class_name"] = effective_class_name
        row["vehicle"]["vehicle_type_source"] = vehicle_type_source
        row["vehicle"]["bbox_xyxy"] = None if full_image_fallback else list(vehicle.bbox)
        row["vehicle"]["confidence"] = round(vehicle.confidence, 6)
        if full_image_fallback:
            row["vehicle"]["source"] = "full_image_plate_fallback"
        row["evidence"]["fusion_method"] = "single_image" if ocr else None
        rectification = rectification_by_index.get(index)
        global_quad = None
        if rectification and rectification.quad and plate:
            x_offset, y_offset = plate.plate_bbox[:2]
            global_quad = [
                [point[0] + x_offset, point[1] + y_offset]
                for point in rectification.quad
            ]
        if detailed:
            row["debug"] = {
                "ocr": _debug_ocr(ocr) if ocr else None,
                "rectification": (
                    {
                        "applied": rectification.applied,
                        "method": rectification.method,
                        "score": round(rectification.score, 6),
                        "rotation_deg": round(rectification.rotation_deg, 3),
                        "shear_deg": round(rectification.shear_deg, 3),
                        "perspective_asymmetry": round(rectification.perspective_asymmetry, 4),
                        "quad_xy_crop": [list(point) for point in rectification.quad]
                        if rectification.quad
                        else None,
                        "quad_xy_frame": global_quad,
                    }
                    if rectification
                    else None
                ),
                "corrections": [
                    {"index": c.index, "from": c.from_char, "to": c.to_char, "reason": c.reason}
                    for c in normalized.corrections
                ],
                "unknown_characters": list(normalized.unknown_characters),
            }
        final_rows.append(row)
    if annotated is not None:
        plate_labels = {
            int(row["vehicle_index"]): _plate_display_label(row["plate"])
            for row in final_rows
        }
        for plate in plate_candidates:
            _draw_box(
                annotated,
                plate.plate_bbox,
                plate_labels.get(plate.vehicle_index, "unreadable"),
                (0, 0, 255),
            )
            rectification = rectification_by_index.get(plate.vehicle_index)
            if rectification and rectification.applied and rectification.quad:
                x_offset, y_offset = plate.plate_bbox[:2]
                global_quad = tuple(
                    (point[0] + x_offset, point[1] + y_offset)
                    for point in rectification.quad
                )
                _draw_quad(annotated, global_quad, (255, 0, 255))
    plate_calls = self.plate_detector.detect_call_count - plate_calls_before
    ocr_calls = self.ocr_engine.inference_count - ocr_calls_before
    ocr_ms = self.ocr_engine.timing_totals["total_ms_per_crop"] * self.ocr_engine.inference_count - ocr_ms_before
    payload: dict[str, Any] = {
        "status": "ok",
        "input": {"path": str(source), "type": "image", "width": frame_width, "height": frame_height},
        "summary": {
            "detected_vehicles": detected_vehicle_count,
            "vehicles": len(final_rows),
            "full_image_plate_fallback": full_image_fallback,
            "vehicles_with_plate": sum(row["plate"]["plate_observations"] > 0 for row in final_rows),
            "vehicles_with_ocr": sum(bool(row["plate"]["raw_text"]) for row in final_rows),
            "successful_results": sum(row["plate"]["status"] == "ok" for row in final_rows),
        },
        "vehicles": final_rows,
        "performance": {
            "vehicle_detection_ms": _ms(vehicle_seconds),
            "vehicle_inference_ms": _ms(getattr(self.vehicle_detector, "total_inference_seconds", 0.0) - vehicle_inference_before),
            "plate_detection_ms_per_roi": _ms(self.plate_detector.total_processing_seconds - plate_seconds_before, plate_calls),
            "plate_inference_ms_per_roi": _ms(getattr(self.plate_detector, "total_inference_seconds", 0.0) - plate_inference_before, plate_calls),
            "ownership_ms": _ms(ownership_seconds),
            "rectification_ms_per_plate": _ms(
                rectification_seconds, len(rectification_by_index)
            ),
            "v4_quality_ms": _ms(quality_seconds),
            "ocr_ms_per_crop": round(ocr_ms / ocr_calls, 6) if ocr_calls else 0.0,
            "postprocess_ms_per_vehicle": _ms(postprocess_seconds, len(vehicles)),
            "total_ms": _ms(time.perf_counter() - overall_started),
            "session_init_count": self.session_init_count,
        },
    }
    if annotated is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        annotated_path = output_path.parent / f"{artifact_stem}_annotated.jpg"
        if not cv2.imwrite(str(annotated_path), annotated):
            raise OSError(f"Could not write annotated image: {annotated_path}")
        payload["annotated_path"] = str(annotated_path)
    if write_json:
        _write_json(output_path, payload)
        payload["output_path"] = str(output_path)
    return payload
