"""Geometry-aware rectification for still-image plate crops.

The production plate detector currently returns axis-aligned boxes.  That is
enough to locate a plate, but it is not enough to give OCR a front-facing
image when the plate is rotated or viewed obliquely.  This module keeps that
detector contract and performs a conservative second-stage quadrilateral
search inside the detected crop.

This module intentionally lives under ``src.image``.  The video pipeline is
left unchanged until it has an image-quality evaluation for the extra work.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees, exp, isfinite, log

import cv2
import numpy as np


_DEFAULT_OUTPUT_HEIGHT = 128
_PADDING_RATIO = 0.10
_MIN_QUAD_AREA_RATIO = 0.15
_MAX_QUAD_AREA_RATIO = 0.96
_MIN_SCORE = 0.45
_MIN_TILT_DEGREES = 8.0
_MIN_PERSPECTIVE_ASYMMETRY = 0.18
_MIN_RECTIFY_CROP_HEIGHT = 24


@dataclass(frozen=True, slots=True)
class PlateRectificationResult:
    """The crop passed to OCR plus explainable geometry evidence."""

    crop: np.ndarray
    applied: bool
    method: str
    quad: tuple[tuple[float, float], ...] | None = None
    score: float = 0.0
    rotation_deg: float = 0.0
    shear_deg: float = 0.0
    perspective_asymmetry: float = 0.0


@dataclass(frozen=True, slots=True)
class _QuadCandidate:
    points: np.ndarray
    score: float


def _validate_crop(crop: np.ndarray) -> None:
    if (
        not isinstance(crop, np.ndarray)
        or crop.ndim != 3
        or crop.shape[2] != 3
        or crop.dtype != np.uint8
        or crop.size == 0
    ):
        raise ValueError("plate crop must be a non-empty uint8 BGR image")


def _order_quad(points: np.ndarray) -> np.ndarray | None:
    """Return convex points in ``top-left, top-right, bottom-right, bottom-left`` order."""

    raw = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if raw.shape != (4, 2) or not np.isfinite(raw).all():
        return None

    center = np.mean(raw, axis=0)
    angles = np.arctan2(raw[:, 1] - center[1], raw[:, 0] - center[0])
    ordered = raw[np.argsort(angles)]
    start = int(np.argmin(ordered[:, 0] + ordered[:, 1]))
    ordered = np.roll(ordered, -start, axis=0)

    # In image coordinates TL -> TR -> BR is a positive cross product.  The
    # angle sort above normally has this orientation, but make it explicit so
    # strongly rotated quadrilaterals cannot be self-mapped.
    first = ordered[1] - ordered[0]
    second = ordered[2] - ordered[1]
    if float(first[0] * second[1] - first[1] * second[0]) < 0.0:
        ordered = ordered[[0, 3, 2, 1]]

    contour = ordered.reshape((-1, 1, 2))
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) <= 0.0:
        return None
    return ordered.astype(np.float32, copy=False)


def _edge_lengths(points: np.ndarray) -> tuple[float, float, float, float]:
    return tuple(
        float(np.linalg.norm(points[(index + 1) % 4] - points[index]))
        for index in range(4)
    )  # type: ignore[return-value]


def _orientation_metrics(points: np.ndarray) -> tuple[float, float, float]:
    """Measure rotation, sideways lean, and trapezoidal distortion."""

    top, right, bottom, left = _edge_lengths(points)
    top_edge = points[1] - points[0]
    bottom_edge = points[2] - points[3]
    left_edge = points[3] - points[0]
    right_edge = points[2] - points[1]
    rotation_deg = 0.5 * (
        abs(degrees(atan2(float(top_edge[1]), float(top_edge[0]))))
        + abs(degrees(atan2(float(bottom_edge[1]), float(bottom_edge[0]))))
    )
    shear_deg = 0.5 * (
        abs(degrees(atan2(float(left_edge[0]), float(left_edge[1]))))
        + abs(degrees(atan2(float(right_edge[0]), float(right_edge[1]))))
    )
    perspective_asymmetry = max(
        abs(top - bottom) / max(top, bottom),
        abs(left - right) / max(left, right),
    )
    return rotation_deg, shear_deg, perspective_asymmetry


def _shape_score(points: np.ndarray) -> tuple[float, float]:
    top, right, bottom, left = _edge_lengths(points)
    if min(top, right, bottom, left) <= 1.0:
        return 0.0, 0.0

    parallel_score = 0.5 * (
        min(top, bottom) / max(top, bottom)
        + min(right, left) / max(right, left)
    )
    angle_scores: list[float] = []
    for index in range(4):
        previous = points[index - 1] - points[index]
        following = points[(index + 1) % 4] - points[index]
        denominator = float(np.linalg.norm(previous) * np.linalg.norm(following))
        if denominator <= 1.0:
            return 0.0, 0.0
        cosine = abs(float(np.dot(previous, following)) / denominator)
        angle_scores.append(float(np.clip(1.0 - cosine, 0.0, 1.0)))
    right_angle_score = float(np.mean(angle_scores))
    return float(0.65 * parallel_score + 0.35 * right_angle_score), (
        (top + bottom) / max(1.0, right + left)
    )


def _layout_score(aspect_ratio: float, layout: str) -> float:
    if not isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        return 0.0
    expected = 1.0 if layout == "vuong" else 3.5
    # Use log distance so both a too-wide and a too-narrow candidate are
    # penalized symmetrically.  Perspective can still move the ratio away
    # from the nominal layout, hence this is a soft score rather than a gate.
    return float(exp(-abs(log(aspect_ratio / expected)) / 0.75))


def _brightness_score(gray: np.ndarray, points: np.ndarray) -> float:
    mask = np.zeros(gray.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.rint(points).astype(np.int32), 255)
    pixels = gray[mask > 0]
    if pixels.size == 0:
        return 0.0
    return float(np.clip((float(np.mean(pixels)) - 55.0) / 160.0, 0.0, 1.0))


def _candidate_score(
    gray: np.ndarray,
    points: np.ndarray,
    layout: str,
) -> float:
    height, width = gray.shape[:2]
    image_area = float(height * width)
    area = float(cv2.contourArea(points.reshape((-1, 1, 2))))
    area_ratio = area / image_area
    if not _MIN_QUAD_AREA_RATIO <= area_ratio <= _MAX_QUAD_AREA_RATIO:
        return 0.0

    _, _, box_width, box_height = cv2.boundingRect(
        np.rint(points).astype(np.int32).reshape((-1, 1, 2))
    )
    if box_width < max(12, int(round(width * 0.25))) or box_height < max(
        12, int(round(height * 0.25))
    ):
        return 0.0

    edge_tolerance = 1.5
    on_edge = [
        (
            point[0] <= edge_tolerance
            or point[0] >= width - 1.0 - edge_tolerance
            or point[1] <= edge_tolerance
            or point[1] >= height - 1.0 - edge_tolerance
        )
        for point in points
    ]
    # A thresholded empty/flat crop often produces the crop boundary as a
    # perfect quadrilateral.  It is not a plate and must remain a fallback.
    if all(on_edge):
        return 0.0

    shape_score, aspect_ratio = _shape_score(points)
    if shape_score <= 0.0:
        return 0.0
    layout_score = _layout_score(aspect_ratio, layout)
    brightness_score = _brightness_score(gray, points)
    if brightness_score < 0.15:
        return 0.0

    # Prefer a plate-sized region over a contour that has swallowed most of
    # the detector crop, while allowing a tight detector crop to be mostly
    # occupied by the plate.
    area_score = float(np.clip(1.0 - abs(area_ratio - 0.52) / 0.55, 0.0, 1.0))
    return float(
        0.48 * shape_score
        + 0.26 * layout_score
        + 0.16 * brightness_score
        + 0.10 * area_score
    )


def _threshold_masks(gray: np.ndarray) -> list[np.ndarray]:
    masks: list[np.ndarray] = []
    # Vietnamese plates are normally bright against the vehicle, but using a
    # small threshold sweep is more reliable than hard-coding one exposure.
    for threshold in range(80, 221, 20):
        masks.append(cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1])
    masks.append(
        cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    )
    block_size = min(9, gray.shape[0], gray.shape[1])
    if block_size % 2 == 0:
        block_size -= 1
    if block_size >= 3:
        masks.append(
            cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                3,
            )
        )
    return masks


def _find_best_quad(crop: np.ndarray, layout: str) -> _QuadCandidate | None:
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    best: _QuadCandidate | None = None

    for mask in _threshold_masks(gray):
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            perimeter = float(cv2.arcLength(contour, True))
            area = float(cv2.contourArea(contour))
            if perimeter <= 0.0 or area <= 0.0:
                continue
            for epsilon_ratio in (0.02, 0.03, 0.04, 0.05, 0.06):
                approximation = cv2.approxPolyDP(
                    contour, epsilon_ratio * perimeter, True
                )
                if len(approximation) != 4:
                    continue
                points = _order_quad(approximation.reshape(4, 2))
                if points is None:
                    continue
                score = _candidate_score(gray, points, layout)
                if score <= 0.0:
                    continue
                if best is None or score > best.score:
                    best = _QuadCandidate(points=points, score=score)
                # A tighter epsilon for the same contour is not useful once
                # it has produced a valid convex quadrilateral.
                break
    return best


def _output_size(points: np.ndarray, layout: str) -> tuple[int, int]:
    top, right, bottom, left = _edge_lengths(points)
    aspect_ratio = (top + bottom) / max(1.0, right + left)
    if layout == "vuong":
        return _DEFAULT_OUTPUT_HEIGHT, _DEFAULT_OUTPUT_HEIGHT
    width = int(
        np.clip(
            round(_DEFAULT_OUTPUT_HEIGHT * aspect_ratio),
            _DEFAULT_OUTPUT_HEIGHT,
            _DEFAULT_OUTPUT_HEIGHT * 6,
        )
    )
    return width, _DEFAULT_OUTPUT_HEIGHT


def _warp_plate(crop: np.ndarray, points: np.ndarray, layout: str) -> np.ndarray:
    output_width, output_height = _output_size(points, layout)
    padding_x = _PADDING_RATIO * output_width
    padding_y = _PADDING_RATIO * output_height
    destination = np.asarray(
        [
            [padding_x, padding_y],
            [output_width - 1.0 - padding_x, padding_y],
            [output_width - 1.0 - padding_x, output_height - 1.0 - padding_y],
            [padding_x, output_height - 1.0 - padding_y],
        ],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(points.astype(np.float32), destination)
    return cv2.warpPerspective(
        crop,
        matrix,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rectify_plate_crop(
    crop: np.ndarray,
    plate_layout: str = "vuong",
) -> PlateRectificationResult:
    """Rectify a still-image plate crop, or return the original crop safely.

    The detector's axis-aligned crop remains the fallback.  A candidate is
    accepted only when its contour is a sufficiently plate-like convex
    quadrilateral, which prevents ordinary vehicle/background edges from
    being blindly warped into OCR input.
    """

    _validate_crop(crop)
    if plate_layout not in {"dai", "vuong"}:
        raise ValueError("plate_layout must be 'dai' or 'vuong'")

    candidate = _find_best_quad(crop, plate_layout)
    if candidate is None or candidate.score < _MIN_SCORE:
        return PlateRectificationResult(
            crop=np.ascontiguousarray(crop.copy()),
            applied=False,
            method="axis_aligned_fallback",
        )

    rotation_deg, shear_deg, perspective_asymmetry = _orientation_metrics(
        candidate.points,
    )
    quad = tuple(tuple(float(value) for value in point) for point in candidate.points)
    if (
        max(rotation_deg, shear_deg) < _MIN_TILT_DEGREES
        and perspective_asymmetry < _MIN_PERSPECTIVE_ASYMMETRY
    ):
        return PlateRectificationResult(
            crop=np.ascontiguousarray(crop.copy()),
            applied=False,
            method="near_frontal_fallback",
            quad=quad,
            score=float(candidate.score),
            rotation_deg=rotation_deg,
            shear_deg=shear_deg,
            perspective_asymmetry=perspective_asymmetry,
        )
    if crop.shape[0] < _MIN_RECTIFY_CROP_HEIGHT:
        return PlateRectificationResult(
            crop=np.ascontiguousarray(crop.copy()),
            applied=False,
            method="small_crop_fallback",
            quad=quad,
            score=float(candidate.score),
            rotation_deg=rotation_deg,
            shear_deg=shear_deg,
            perspective_asymmetry=perspective_asymmetry,
        )

    rectified = _warp_plate(crop, candidate.points, plate_layout)
    if rectified.size == 0 or not np.isfinite(rectified).all():
        return PlateRectificationResult(
            crop=np.ascontiguousarray(crop.copy()),
            applied=False,
            method="axis_aligned_fallback",
        )
    return PlateRectificationResult(
        crop=np.ascontiguousarray(rectified),
        applied=True,
        method="contour_quad_perspective",
        quad=quad,
        score=float(candidate.score),
        rotation_deg=rotation_deg,
        shear_deg=shear_deg,
        perspective_asymmetry=perspective_asymmetry,
    )


__all__ = ["PlateRectificationResult", "rectify_plate_crop"]
