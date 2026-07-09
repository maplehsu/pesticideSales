from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class Region:
    x: int
    y: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.x + self.width

    @property
    def bottom(self) -> int:
        return self.y + self.height

    @property
    def center(self) -> Point:
        return Point(self.x + self.width // 2, self.y + self.height // 2)


@dataclass(frozen=True)
class WindowInfo:
    window_id: int
    owner_name: str
    title: str
    bounds: Region
    pid: int = 0


@dataclass(frozen=True)
class Screenshot:
    image: Any
    region: Region
    path: str | None = None


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float
    bbox: Region | None = None


@dataclass(frozen=True)
class UnreadItem:
    contact_region: Region
    message_region: Region
    click_point: Point
    click_image_point: Point
    row_center_image_y: int
    red_dot_region: Region
    confidence: float


@dataclass(frozen=True)
class ActionResult:
    ok: bool
    action: str
    reason: str = ""
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class Decision:
    should_reply: bool
    reason: str
    message_id: str | None = None
