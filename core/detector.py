from __future__ import annotations

import cv2
import numpy as np

from core.types import Point, Region, UnreadItem


def red_dot_mask(image):
    if image is None:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower1 = np.array([0, 80, 80])
    upper1 = np.array([12, 255, 255])
    lower2 = np.array([170, 80, 80])
    upper2 = np.array([180, 255, 255])
    return cv2.inRange(hsv, lower1, upper1) | cv2.inRange(hsv, lower2, upper2)


def detect_red_dots(image, min_confidence: float = 0.65) -> list[Region]:
    if image is None:
        return []
    mask = red_dot_mask(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    regions: list[Region] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 12 or area > 1200:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect = w / h if h else 0
        if 0.6 <= aspect <= 1.6:
            regions.append(Region(x, y, w, h))
    return sorted(regions, key=lambda item: (item.y, item.x))


def detect_unread_items(
    image,
    min_confidence: float = 0.65,
    screen_region: Region | None = None,
    chat_list_region: Region | None = None,
    geometry_config: dict | None = None,
) -> list[UnreadItem]:
    dots = detect_red_dots(image, min_confidence=min_confidence)
    items: list[UnreadItem] = []
    height, width = image.shape[:2]
    geometry = geometry_config or {}
    transform = CoordinateTransform.from_image_and_screen(width, height, screen_region)

    if chat_list_region is None:
        chat_left = min(transform.window_x_to_image_x(40), width)
        chat_right = min(transform.window_x_to_image_x(445), width)
        chat_width = max(1, chat_right - chat_left)
        chat_top = 0
        chat_height = height
    else:
        chat_left = max(0, chat_list_region.x)
        chat_right = min(width, chat_list_region.right)
        chat_width = max(1, chat_list_region.width)
        chat_top = max(0, chat_list_region.y)
        chat_height = max(1, chat_list_region.height)

    top_margin = int(chat_height * float(geometry.get("top_margin_ratio", 0.052)))
    bottom_margin = int(chat_height * float(geometry.get("bottom_margin_ratio", 0.04)))
    avatar_left = chat_left + int(chat_width * float(geometry.get("avatar_left_ratio", 0.037)))
    avatar_right = chat_left + int(chat_width * float(geometry.get("avatar_right_ratio", 0.085)))
    text_left = chat_left + int(chat_width * float(geometry.get("text_left_ratio", 0.077)))
    text_right_padding = int(chat_width * float(geometry.get("text_right_padding_ratio", 0.025)))
    row_height = int(chat_height * float(geometry.get("row_height_ratio", 0.088)))
    row_center_offset = int(height * float(geometry.get("unread_dot_to_row_center_offset_ratio", 0.016)))
    click_x_ratio = float(geometry.get("row_click_x_ratio", 0.45))
    dot_min_size = max(6, int(chat_height * float(geometry.get("red_dot_min_size_ratio", 0.009))))
    dot_max_size = max(dot_min_size + 1, int(chat_height * float(geometry.get("red_dot_max_size_ratio", 0.035))))
    for dot in dots:
        if dot.x < avatar_left or dot.x > avatar_right:
            continue
        if dot.y < chat_top + top_margin or dot.y > chat_top + chat_height - bottom_margin:
            continue
        if dot.width < dot_min_size or dot.height < dot_min_size or dot.width > dot_max_size or dot.height > dot_max_size:
            continue
        if dot.right > chat_right:
            continue
        dot_center_y = dot.y + dot.height / 2
        row_center_y = int(dot_center_y + row_center_offset)
        row_y = max(chat_top, row_center_y - row_height // 2)
        row_h = min(row_height, height - row_y)
        text_width = max(int(chat_width * 0.25), chat_right - text_left - text_right_padding)
        contact = Region(text_left, dot.y + int(row_height * 0.01), text_width, int(row_height * 0.33))
        message = Region(text_left, dot.y + int(row_height * 0.18), text_width, int(row_height * 0.37))
        click_image_point = Point(int(chat_left + chat_width * click_x_ratio), row_center_y)
        click = transform.image_to_screen(click_image_point)
        items.append(
            UnreadItem(
                contact_region=contact,
                message_region=message,
                click_point=click,
                click_image_point=click_image_point,
                row_center_image_y=row_center_y,
                red_dot_region=dot,
                confidence=min_confidence,
            )
        )
    return items


class CoordinateTransform:
    def __init__(self, scale_x: float, scale_y: float, origin_x: int, origin_y: int):
        self.scale_x = scale_x
        self.scale_y = scale_y
        self.origin_x = origin_x
        self.origin_y = origin_y

    @classmethod
    def from_image_and_screen(cls, image_width: int, image_height: int, screen_region: Region | None):
        if screen_region and screen_region.width > 0 and screen_region.height > 0:
            return cls(
                image_width / screen_region.width,
                image_height / screen_region.height,
                screen_region.x,
                screen_region.y,
            )
        scale = 2.0 if image_width >= 1800 else 1.0
        return cls(scale, scale, 0, 0)

    def image_to_window(self, point: Point) -> Point:
        return Point(int(point.x / self.scale_x), int(point.y / self.scale_y))

    def window_to_screen(self, point: Point) -> Point:
        return Point(self.origin_x + point.x, self.origin_y + point.y)

    def image_to_screen(self, point: Point) -> Point:
        return self.window_to_screen(self.image_to_window(point))

    def window_x_to_image_x(self, value: int) -> int:
        return int(value * self.scale_x)
