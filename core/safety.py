from __future__ import annotations

from core.types import Point, Region, WindowInfo


def contains_blocked_keyword(text: str, blocked_keywords: list[str]) -> str | None:
    for keyword in blocked_keywords:
        if keyword and keyword in text:
            return keyword
    return None


def has_min_confidence(confidence: float, minimum: float) -> bool:
    return confidence >= minimum


def window_meets_min_size(window: WindowInfo, min_width: int, min_height: int) -> bool:
    return window.bounds.width >= min_width and window.bounds.height >= min_height


def point_in_region(point: Point, region: Region) -> bool:
    return region.x <= point.x <= region.right and region.y <= point.y <= region.bottom


def region_inside(inner: Region, outer: Region) -> bool:
    return (
        inner.x >= outer.x
        and inner.y >= outer.y
        and inner.right <= outer.right
        and inner.bottom <= outer.bottom
    )


def looks_like_group_chat(name: str, message: str = "") -> bool:
    text = f"{name} {message}"
    group_markers = ("群聊", "@", "等", "人")
    return name.endswith("群") or any(marker in text for marker in group_markers)

