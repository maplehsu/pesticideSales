from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2

from core.detector import red_dot_mask
from core.types import Point, Region, UnreadItem


def save_detection_debug_images(
    image,
    screenshot_dir: str,
    chat_list_region: Region,
    chat_list_source: str,
    unread_items: list[UnreadItem],
    current_chat_regions: dict[str, Region | None] | None = None,
) -> dict[str, str]:
    target_dir = Path(screenshot_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")

    window_path = target_dir / f"debug_last_window_{stamp}.png"
    mask_path = target_dir / f"debug_red_mask_{stamp}.png"
    annotated_path = target_dir / f"debug_red_dots_annotated_{stamp}.png"

    cv2.imwrite(str(window_path), image)
    mask = red_dot_mask(image)
    if mask is not None:
        cv2.imwrite(str(mask_path), mask)

    annotated = image.copy()
    _draw_region(annotated, chat_list_region, (255, 160, 0), 3)
    _draw_label(annotated, f"chat_list={chat_list_source}", chat_list_region, (255, 160, 0))
    if current_chat_regions:
        _draw_current_chat_regions(annotated, current_chat_regions)
    for item in unread_items:
        _draw_region(annotated, item.red_dot_region, (0, 0, 255), 3)
        _draw_region(annotated, item.contact_region, (0, 220, 0), 2)
        _draw_region(annotated, item.message_region, (220, 0, 220), 2)
        _draw_point(annotated, item.click_image_point, (255, 0, 0))
        cv2.line(
            annotated,
            (chat_list_region.x, item.row_center_image_y),
            (chat_list_region.right, item.row_center_image_y),
            (255, 0, 0),
            1,
        )
    cv2.imwrite(str(annotated_path), annotated)

    return {
        "debug_last_window": str(window_path),
        "debug_red_mask": str(mask_path),
        "debug_red_dots_annotated": str(annotated_path),
    }


def _draw_region(image, region: Region, color: tuple[int, int, int], thickness: int) -> None:
    cv2.rectangle(image, (region.x, region.y), (region.right, region.bottom), color, thickness)


def _draw_point(image, point: Point, color: tuple[int, int, int]) -> None:
    cv2.drawMarker(image, (point.x, point.y), color, cv2.MARKER_CROSS, 22, 3)


def _draw_current_chat_regions(image, regions: dict[str, Region | None]) -> None:
    styles = {
        "current_title": ((0, 220, 255), 2),
        "more_info_button": ((255, 170, 0), 3),
        "more_info_panel": ((0, 200, 255), 3),
        "selected_chat_contact": ((0, 255, 255), 2),
        "incoming_bubble_search": ((180, 180, 180), 1),
        "latest_incoming_message": ((0, 128, 255), 3),
        "target_group_row": ((0, 220, 0), 3),
        "target_group_name_ocr": ((0, 255, 255), 2),
        "target_group_click": ((255, 0, 0), 3),
        "view_more_members_button": ((0, 0, 255), 3),
    }
    labels = {
        "current_title": "current_title_ocr",
        "more_info_button": "more_info_button",
        "more_info_panel": "more_info_panel",
        "selected_chat_contact": "selected_contact_ocr",
        "incoming_bubble_search": "incoming_search",
        "latest_incoming_message": "latest_incoming_ocr",
        "target_group_row": "target_group_row",
        "target_group_name_ocr": "target_group_name_ocr",
        "target_group_click": "target_group_click",
        "view_more_members_button": "view_more_members_button",
    }
    for name, region in regions.items():
        if region is None:
            continue
        color, thickness = styles.get(name, ((255, 255, 255), 1))
        if region.width <= 1 and region.height <= 1:
            _draw_point(image, region.center, color)
        else:
            _draw_region(image, region, color, thickness)
            _draw_label(image, labels.get(name, name), region, color)


def _draw_label(image, text: str, region: Region, color: tuple[int, int, int]) -> None:
    x = max(0, region.x + 6)
    y = max(18, region.y + 22)
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        color,
        2,
        cv2.LINE_AA,
    )
