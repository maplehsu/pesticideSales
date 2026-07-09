from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.types import Region


@dataclass(frozen=True)
class ChatListLocation:
    region: Region
    source: str
    confidence: float


def ratio_region(image, ratio_config: dict[str, Any]) -> Region:
    height, width = image.shape[:2]
    x = int(width * float(ratio_config.get("x_ratio", 0.026)))
    y = int(height * float(ratio_config.get("y_ratio", 0.0)))
    region_width = int(width * float(ratio_config.get("width_ratio", 0.19)))
    region_height = int(height * float(ratio_config.get("height_ratio", 1.0)))
    return Region(x, y, region_width, region_height)


def locate_chat_list(image, config: dict[str, Any]) -> ChatListLocation:
    fallback = ratio_region(image, config["chat_list"]["fallback_region"])
    if not config["chat_list"].get("auto_locate_enabled", True):
        return ChatListLocation(fallback, "config", 1.0)

    auto = _auto_locate_by_vertical_boundaries(image, fallback, config.get("chat_list", {}).get("auto", {}))
    if auto is None:
        return ChatListLocation(fallback, "config_fallback", 0.0)
    return auto


def _auto_locate_by_vertical_boundaries(image, fallback: Region, auto_config: dict[str, Any] | None = None) -> ChatListLocation | None:
    if image is None:
        return None
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    search_left = max(1, int(width * 0.015))
    search_right = max(search_left + 10, int(width * 0.28))
    vertical_strength = edges[:, search_left:search_right].mean(axis=0)

    sidebar_candidates = np.where(vertical_strength > np.percentile(vertical_strength, 88))[0]
    if len(sidebar_candidates) == 0:
        return None

    # Use the fallback left edge and auto-detect the list/chat divider.
    raw_positions = [int(pos + search_left) for pos in sidebar_candidates]
    clustered = _cluster_positions(raw_positions, min_gap=max(12, int(width * 0.008)))
    auto_config = auto_config or {}
    max_right = min(int(width * 0.25), fallback.right + int(width * float(auto_config.get("right_extra_ratio", 0.01))))
    right_candidates = [pos for pos in clustered if int(width * 0.18) <= pos <= max_right]
    if not right_candidates:
        return None

    left = fallback.x
    right = _best_divider_by_color_delta(image, right_candidates, fallback)
    min_width = int(width * 0.12)
    max_width = int(width * 0.26)
    if right - left < min_width or right - left > max_width:
        return None
    confidence = min(1.0, (right - left) / max(min_width, 1))
    return ChatListLocation(Region(left, 0, right - left, height), "auto", confidence)


def _best_divider_by_color_delta(image, candidates: list[int], fallback: Region) -> int:
    height, width = image.shape[:2]
    y1 = int(height * 0.08)
    y2 = int(height * 0.72)
    best = candidates[0]
    best_score = -1.0
    for pos in candidates:
        left_x1 = max(fallback.x, pos - max(12, int(width * 0.006)))
        left_x2 = max(left_x1 + 1, pos - 2)
        right_x1 = min(width - 1, pos + 2)
        right_x2 = min(width, pos + max(12, int(width * 0.006)))
        if right_x2 <= right_x1 or left_x2 <= left_x1:
            continue
        left_mean = image[y1:y2, left_x1:left_x2].mean(axis=(0, 1))
        right_mean = image[y1:y2, right_x1:right_x2].mean(axis=(0, 1))
        score = float(np.linalg.norm(left_mean - right_mean))
        distance_penalty = abs(pos - fallback.right) / max(width, 1)
        score -= distance_penalty * 30
        if score > best_score:
            best = pos
            best_score = score
    return best


def _cluster_positions(positions: list[int], min_gap: int) -> list[int]:
    if not positions:
        return []
    clusters: list[list[int]] = [[positions[0]]]
    for position in positions[1:]:
        if position - clusters[-1][-1] <= min_gap:
            clusters[-1].append(position)
        else:
            clusters.append([position])
    return [int(sum(cluster) / len(cluster)) for cluster in clusters if len(cluster) >= 2]
