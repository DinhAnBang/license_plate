"""Still-image vehicle type inference from Vietnamese plate layout and OCR."""

from __future__ import annotations

from collections.abc import Sequence

from ..core.plate_postprocess import VietnamPlateResult


_CAR_CLASS_ID = 2
_MOTORCYCLE_CLASS_ID = 3
_SINGLE_ROW_MIN_ASPECT_RATIO = 2.2


def _alnum(text: str) -> str:
    return "".join(
        chr(ord(char) - 32) if "a" <= char <= "z" else char
        for char in text.strip()
        if char.isalnum()
    )


def _normalized_lines(line_texts: Sequence[str], fallback_text: str) -> tuple[str, ...]:
    lines = tuple(_alnum(line) for line in line_texts if _alnum(line))
    if lines:
        return lines
    normalized = _alnum(fallback_text)
    return (normalized,) if normalized else ()


def _bbox_aspect_ratio(bbox: Sequence[int] | None) -> float | None:
    if bbox is None or len(bbox) != 4:
        return None
    width = float(bbox[2] - bbox[0])
    height = float(bbox[3] - bbox[1])
    if width <= 0.0 or height <= 0.0:
        return None
    return width / height


def _is_single_row_car_plate(
    plate_layout: str | None,
    lines: tuple[str, ...],
    plate_bbox: Sequence[int] | None,
) -> bool:
    if len(lines) >= 2:
        return False
    if plate_layout == "dai":
        return True
    aspect_ratio = _bbox_aspect_ratio(plate_bbox)
    return aspect_ratio is not None and aspect_ratio >= _SINGLE_ROW_MIN_ASPECT_RATIO


def infer_preferred_family_from_plate(
    plate_layout: str | None,
    line_texts: Sequence[str],
    raw_text: str,
    *,
    plate_bbox: Sequence[int] | None = None,
) -> str | None:
    """Infer ``car_common`` vs ``motorbike_common`` before plate postprocessing.

    Both cars and motorcycles can use 2-row square (``vuong``) plates, so
    row-level OCR counts (3+4/5 for 2-row cars vs 4+4/5 for 2-row motorcycles)
    disambiguate 8-character plates such as ``60A/86888`` vs ``88F8/8888``.
    """

    lines = _normalized_lines(line_texts, raw_text)
    if not lines:
        return None

    if len(lines) == 2:
        top, bottom = lines[0], lines[1]
        if len(top) == 3 and len(bottom) in {4, 5}:
            return "car_common"
        if len(top) == 4 and len(bottom) in {4, 5}:
            return "motorbike_common"

    normalized = "".join(lines)
    if len(normalized) == 7:
        return "car_common"
    if len(normalized) == 9:
        return "motorbike_common"
    if len(normalized) == 8 and "A" <= normalized[3] <= "Z":
        return "motorbike_common"

    if _is_single_row_car_plate(plate_layout, lines, plate_bbox):
        return "car_common"
    return None


def infer_vehicle_type_from_plate(
    plate_layout: str | None,
    line_texts: Sequence[str],
    postprocessed: VietnamPlateResult,
    *,
    plate_bbox: Sequence[int] | None = None,
    plate_confidence: float = 0.0,
) -> tuple[int, str] | None:
    """Infer ``(class_id, class_name)`` when the vehicle detector returned ``unknown``."""

    lines = _normalized_lines(
        line_texts,
        postprocessed.corrected_text or postprocessed.raw_text,
    )
    single_row_car = _is_single_row_car_plate(plate_layout, lines, plate_bbox)

    if postprocessed.format_valid:
        text = postprocessed.corrected_text
        if postprocessed.format_family == "car_common":
            if len(text) == 7 or single_row_car:
                return _CAR_CLASS_ID, "car"
            if len(text) == 8 and len(lines) == 2 and len(lines[0]) == 3 and len(lines[1]) == 5:
                return _CAR_CLASS_ID, "car"
            return None

        if postprocessed.format_family == "motorbike_common":
            if single_row_car:
                return _CAR_CLASS_ID, "car"
            if len(text) == 9:
                return _MOTORCYCLE_CLASS_ID, "motorcycle"
            if len(text) == 8 and "A" <= text[3] <= "Z":
                return _MOTORCYCLE_CLASS_ID, "motorcycle"
            if len(text) == 8 and len(lines) == 2 and len(lines[0]) == 4 and len(lines[1]) == 4:
                return _MOTORCYCLE_CLASS_ID, "motorcycle"
            return None

    # Special/non-standard 1-row long plates (e.g. diplomatic/joint-venture)
    # are still strictly 4-wheel vehicles in Vietnam.
    if (
        single_row_car
        and plate_confidence >= 0.40
        and len(postprocessed.normalized_text) >= 6
    ):
        return _CAR_CLASS_ID, "car"

    return None


__all__ = [
    "infer_preferred_family_from_plate",
    "infer_vehicle_type_from_plate",
]
