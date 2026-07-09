from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from core import ocr
from core.detector import CoordinateTransform
from core.types import Point, Region


@dataclass(frozen=True)
class GroupCandidate:
    name: str
    normalized_name: str
    confidence: float
    row_region: Region
    name_region: Region
    click_point: Point
    row_index: int


@dataclass(frozen=True)
class GroupLocateResult:
    candidate: GroupCandidate | None
    candidates: list[GroupCandidate]
    reason: str


class GroupLocator:
    def __init__(self, min_confidence: float = 0.7, config: dict | None = None):
        self.min_confidence = min_confidence
        self.config = config or {}

    def locate(
        self,
        image,
        screen_region: Region | None,
        chat_list_region: Region,
        group_name_prefixes: list[str],
    ) -> GroupLocateResult:
        prefixes = [_normalize_group_name(prefix) for prefix in group_name_prefixes if prefix.strip()]
        if not prefixes:
            return GroupLocateResult(None, [], "missing_group_name_prefix")

        candidates: list[GroupCandidate] = []
        for row_index, row_region in enumerate(iter_chat_list_rows(image, chat_list_region, self.config)):
            name_region = chat_name_region(row_region, chat_list_region, self.config)
            result = ocr.recognize_region(image, name_region)
            normalized = _normalize_group_name(result.text)
            if not normalized:
                continue
            if result.confidence < self.min_confidence:
                continue
            if not any(normalized.startswith(prefix) for prefix in prefixes):
                continue
            candidates.append(
                GroupCandidate(
                    name=result.text.strip(),
                    normalized_name=normalized,
                    confidence=result.confidence,
                    row_region=row_region,
                    name_region=name_region,
                    click_point=chat_row_click_point(row_region, image, screen_region, chat_list_region, self.config),
                    row_index=row_index,
                )
            )

        if not candidates:
            return GroupLocateResult(None, [], "target_group_not_found")
        return GroupLocateResult(candidates[0], candidates, "matched")


def iter_chat_list_rows(image, chat_list_region: Region, config: dict | None = None) -> list[Region]:
    if image is None:
        return []
    height = image.shape[0]
    geometry = (config or {}).get("chat_list", {}).get("geometry", {})
    chat_top = max(0, chat_list_region.y)
    chat_bottom = min(height, chat_list_region.bottom)
    chat_height = max(1, chat_bottom - chat_top)
    top_margin = int(chat_height * float(geometry.get("top_margin_ratio", 0.052)))
    bottom_margin = int(chat_height * float(geometry.get("bottom_margin_ratio", 0.04)))
    row_height = max(40, int(chat_height * float(geometry.get("row_height_ratio", 0.088))))
    first_y = chat_top + top_margin
    last_bottom = chat_top + chat_height - bottom_margin
    rows: list[Region] = []
    y = first_y
    while y + max(24, row_height // 2) <= last_bottom:
        rows.append(Region(chat_list_region.x, y, chat_list_region.width, min(row_height, height - y)))
        y += row_height
    return rows


def chat_name_region(row_region: Region, chat_list_region: Region, config: dict | None = None) -> Region:
    geometry = (config or {}).get("chat_list", {}).get("geometry", {})
    text_left = chat_list_region.x + int(chat_list_region.width * float(geometry.get("text_left_ratio", 0.21)))
    text_right_padding = int(chat_list_region.width * float(geometry.get("text_right_padding_ratio", 0.025)))
    x = max(chat_list_region.x, text_left)
    width = max(30, chat_list_region.right - x - text_right_padding)
    y = row_region.y + int(row_region.height * 0.12)
    height = max(18, int(row_region.height * 0.36))
    return Region(x, y, width, min(height, row_region.bottom - y))


def chat_row_click_point(
    row_region: Region,
    image,
    screen_region: Region | None,
    chat_list_region: Region,
    config: dict | None = None,
) -> Point:
    geometry = dict((config or {}).get("chat_list", {}).get("geometry", {}))
    geometry.update((config or {}).get("wechat_ui", {}))
    click_x_ratio = float(geometry.get("row_click_x_ratio", 0.45))
    image_point = Point(
        chat_list_region.x + int(chat_list_region.width * click_x_ratio),
        row_region.y + row_region.height // 2,
    )
    transform = CoordinateTransform.from_image_and_screen(image.shape[1], image.shape[0], screen_region)
    return transform.image_to_screen(image_point)


def more_info_button_region(image, chat_list_region: Region | None, config: dict | None = None) -> Region:
    height, width = image.shape[:2]
    ratios = (config or {}).get("current_chat", {})
    content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
    content_width = max(1, width - content_left)
    button_width = max(36, int(content_width * float(ratios.get("more_info_button_width_ratio", 0.032))))
    button_height = max(28, int(height * float(ratios.get("more_info_button_height_ratio", 0.035))))
    right_margin = int(content_width * float(ratios.get("more_info_button_right_margin_ratio", 0.006)))
    x = width - right_margin - button_width
    y = int(height * float(ratios.get("more_info_button_y_ratio", 0.018)))
    x = max(content_left, x)
    return Region(x, max(0, y), min(button_width, width - x), min(button_height, height - y))


def detect_more_info_panel_region(image, chat_list_region: Region | None = None, config: dict | None = None) -> Region | None:
    if image is None:
        return None
    debug_region = _detect_debug_panel_marker(image, chat_list_region, config)
    if debug_region is not None:
        return debug_region

    height, width = image.shape[:2]
    content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
    content_width = max(1, width - content_left)
    search_left = int(content_left + content_width * 0.48)
    search_right = int(content_left + content_width * 0.86)
    y1 = int(height * 0.08)
    y2 = int(height * 0.95)
    if search_right <= search_left or y2 <= y1:
        return None

    gray = cv2.cvtColor(image[y1:y2, search_left:search_right], cv2.COLOR_BGR2GRAY)
    if gray.size == 0 or gray.shape[1] < 3:
        return None
    column_delta = np.abs(np.diff(gray.astype(np.int16), axis=1)).mean(axis=0)
    if column_delta.size == 0:
        return None
    best_index = int(column_delta.argmax())
    best_score = float(column_delta[best_index])
    if best_score < 8.0:
        return None
    divider_x = search_left + best_index
    panel_width = width - divider_x
    if panel_width < width * 0.12 or panel_width > width * 0.42:
        return None
    content_top = _more_info_panel_content_top(height, 0, config)
    return Region(divider_x, content_top, panel_width, height - content_top)


def detect_view_more_button_region(image, more_info_panel: Region | None) -> Region | None:
    if image is None or more_info_panel is None:
        return None
    height, width = image.shape[:2]
    panel = _clip_region(more_info_panel, width, height)
    if panel is None:
        return None

    search_x1 = panel.x + int(panel.width * 0.04)
    search_x2 = panel.x + int(panel.width * 0.78)
    search_y1 = panel.y + int(panel.height * 0.25)
    search_y2 = panel.y + int(panel.height * 0.62)
    search = _clip_region(Region(search_x1, search_y1, search_x2 - search_x1, search_y2 - search_y1), width, height)
    if search is None:
        return None

    crop = image[search.y:search.bottom, search.x:search.right]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 110, 225)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    text_parts: list[Region] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w < panel.width * 0.035 or h < panel.height * 0.008:
            continue
        if w > panel.width * 0.45 or h > panel.height * 0.08:
            continue
        region = Region(search.x + x, search.y + y, w, h)
        if region.center.x < panel.x + panel.width * 0.08 or region.center.x > panel.x + panel.width * 0.76:
            continue
        text_parts.append(region)
    row_candidates = _merge_regions_by_row(text_parts, max(6, int(panel.height * 0.025)))
    candidates: list[Region] = []
    for region in row_candidates:
        rel_y = (region.center.y - panel.y) / max(panel.height, 1)
        if not 0.38 <= rel_y <= 0.62:
            continue
        if region.width < panel.width * 0.10 or region.width > panel.width * 0.55:
            continue
        if region.center.x < panel.x + panel.width * 0.25 or region.center.x > panel.x + panel.width * 0.68:
            continue
        candidates.append(region)
    if not candidates:
        return None

    # The "查看更多" button sits just below the visible member grid; prefer the lowest matching text row.
    best = max(candidates, key=lambda region: (region.y, region.width))
    pad_x = max(10, int(panel.width * 0.04))
    pad_y = max(8, int(panel.height * 0.012))
    x = max(panel.x, best.x - pad_x)
    y = max(panel.y, best.y - pad_y)
    return Region(
        x,
        y,
        min(panel.right - x, best.width + pad_x * 2),
        min(panel.bottom - y, best.height + pad_y * 2),
    )


def group_name_matches_prefix(text: str, prefixes: list[str]) -> bool:
    normalized = _normalize_group_name(text)
    return any(normalized.startswith(_normalize_group_name(prefix)) for prefix in prefixes if prefix.strip())


def detect_button_region(image, text_hint: str | None = None) -> Region | None:
    if image is None:
        return None
    height, width = image.shape[:2]
    return Region(int(width * 0.70), int(height * 0.84), int(width * 0.25), int(height * 0.12))


def detect_avatar_grid(image) -> list[Region]:
    if image is None:
        return []
    height, width = image.shape[:2]
    panel = Region(int(width * 0.65), int(height * 0.1), int(width * 0.3), int(height * 0.75))
    cell = 52
    regions: list[Region] = []
    for y in range(panel.y, panel.bottom - cell, cell + 12):
        for x in range(panel.x, panel.right - cell, cell + 12):
            regions.append(Region(x, y, cell, cell))
    return regions


def _normalize_group_name(text: str) -> str:
    return "".join(str(text).split()).strip()


def _detect_debug_panel_marker(image, chat_list_region: Region | None = None, config: dict | None = None) -> Region | None:
    height, width = image.shape[:2]
    content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
    x1 = max(content_left, int(width * 0.62))
    crop = image[:, x1:width]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([85, 70, 80]), np.array([115, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    points = cv2.findNonZero(mask)
    if points is None:
        return None

    x, y, w, h = cv2.boundingRect(points)
    region = Region(x1 + x, y, w, h)
    if region.width < width * 0.10 or region.height < height * 0.45:
        return None
    if region.center.x < width * 0.70:
        return None
    content_top = _more_info_panel_content_top(height, region.y, config)
    pad = max(2, int(width * 0.0015))
    output_x = max(0, region.x - pad)
    output_y = max(0, content_top - pad)
    return Region(
        output_x,
        output_y,
        min(width - output_x, region.width + pad * 2),
        min(height - output_y, region.bottom - content_top + pad * 2),
    )


def _more_info_panel_content_top(height: int, detected_top: int, config: dict | None = None) -> int:
    ratios = (config or {}).get("current_chat", {})
    configured_top = int(height * float(ratios.get("more_info_panel_top_ratio", 0.10)))
    return max(detected_top, configured_top)


def _clip_region(region: Region, width: int, height: int) -> Region | None:
    x = max(0, min(width, region.x))
    y = max(0, min(height, region.y))
    right = max(x, min(width, region.right))
    bottom = max(y, min(height, region.bottom))
    if right <= x or bottom <= y:
        return None
    return Region(x, y, right - x, bottom - y)


def _merge_regions_by_row(regions: list[Region], row_tolerance: int) -> list[Region]:
    rows: list[list[Region]] = []
    for region in sorted(regions, key=lambda item: item.center.y):
        for row in rows:
            row_center_y = sum(item.center.y for item in row) / len(row)
            if abs(region.center.y - row_center_y) <= row_tolerance:
                row.append(region)
                break
        else:
            rows.append([region])

    merged: list[Region] = []
    for row in rows:
        if len(row) < 2:
            continue
        x = min(item.x for item in row)
        y = min(item.y for item in row)
        right = max(item.right for item in row)
        bottom = max(item.bottom for item in row)
        merged.append(Region(x, y, right - x, bottom - y))
    return merged
