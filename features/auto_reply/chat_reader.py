from __future__ import annotations

import re
from dataclasses import dataclass

import cv2
import numpy as np

from core import ocr
from core.detector import detect_unread_items
from core.types import OCRResult, Region, UnreadItem
from features.auto_reply.reply_engine import normalize_contact_name
from features.auto_reply.system_notice import is_wechat_system_notice


@dataclass(frozen=True)
class ChatListEntry:
    item: UnreadItem
    contact: OCRResult
    preview: OCRResult
    private_chat_confidence: float


@dataclass(frozen=True)
class ChatListReadResult:
    entries: list[ChatListEntry]
    filtered_entries: list[ChatListEntry]


class ChatReader:
    def __init__(self, min_ocr_confidence: float, private_chat_confidence: float, red_dot_confidence: float, config: dict | None = None):
        self.min_ocr_confidence = min_ocr_confidence
        self.private_chat_confidence = private_chat_confidence
        self.red_dot_confidence = red_dot_confidence
        self.config = config or {}

    def unread_entries(self, image, screen_region: Region | None = None, chat_list_region: Region | None = None) -> list[ChatListEntry]:
        return self.read_unread_entries(image, screen_region, chat_list_region).entries

    def read_unread_entries(
        self,
        image,
        screen_region: Region | None = None,
        chat_list_region: Region | None = None,
    ) -> ChatListReadResult:
        entries: list[ChatListEntry] = []
        filtered_entries: list[ChatListEntry] = []
        geometry_config = dict(self.config.get("chat_list", {}).get("geometry", {}))
        geometry_config.update(self.config.get("wechat_ui", {}))
        filtered_contacts = self._filtered_unread_contacts()
        for item in detect_unread_items(
            image,
            min_confidence=self.red_dot_confidence,
            screen_region=screen_region,
            chat_list_region=chat_list_region,
            geometry_config=geometry_config,
        ):
            contact = ocr.recognize_region(image, item.contact_region)
            preview = ocr.recognize_region(image, item.message_region)
            entry = ChatListEntry(
                item=item,
                contact=contact,
                preview=preview,
                private_chat_confidence=self._private_chat_confidence(contact.text, preview.text),
            )
            if normalize_contact_name(contact.text) in filtered_contacts:
                filtered_entries.append(entry)
            else:
                entries.append(entry)
        return ChatListReadResult(entries=entries, filtered_entries=filtered_entries)

    def read_last_message(self, image) -> OCRResult:
        height, width = image.shape[:2]
        region = Region(int(width * 0.36), int(height * 0.68), int(width * 0.55), int(height * 0.18))
        return ocr.recognize_region(image, region)

    def read_latest_message(self, image) -> OCRResult:
        return self.read_latest_incoming_message(image)

    def read_current_chat_title(self, image, chat_list_region: Region | None = None) -> OCRResult:
        return ocr.recognize_region(image, self.current_chat_title_region(image, chat_list_region))

    def current_chat_title_region(self, image, chat_list_region: Region | None = None) -> Region:
        height, width = image.shape[:2]
        ratios = self.config.get("current_chat", {})
        if chat_list_region is not None:
            content_left = chat_list_region.right
            content_width = width - content_left
            return Region(
                int(content_left + content_width * float(ratios.get("title_content_x_ratio", 0.015))),
                int(height * float(ratios.get("title_y_ratio", 0.012))),
                int(content_width * float(ratios.get("title_content_width_ratio", 0.34))),
                int(height * float(ratios.get("title_height_ratio", 0.055))),
            )
        return Region(
            int(width * float(ratios.get("title_x_ratio", 0.35))),
            int(height * float(ratios.get("title_y_ratio", 0.012))),
            int(width * float(ratios.get("title_width_ratio", 0.34))),
            int(height * float(ratios.get("title_height_ratio", 0.055))),
        )

    def read_selected_chat_contact(self, image, chat_list_region: Region | None = None) -> OCRResult:
        contact_region = self.selected_chat_contact_region(image, chat_list_region)
        if contact_region is None:
            return OCRResult("", 0.0)
        result = ocr.recognize_region(image, contact_region)
        return OCRResult(self._clean_contact_text(result.text), result.confidence, result.bbox)

    def selected_chat_contact_region(self, image, chat_list_region: Region | None = None) -> Region | None:
        if chat_list_region is None or image is None:
            return None
        selected_row = self._detect_selected_chat_row(image, chat_list_region)
        if selected_row is None:
            return None
        current_chat = self.config.get("current_chat", {})
        text_left = chat_list_region.x + int(
            chat_list_region.width * float(current_chat.get("selected_contact_x_ratio", 0.165))
        )
        contact_width = int(chat_list_region.width * float(current_chat.get("selected_contact_width_ratio", 0.4)))
        return Region(
            text_left,
            selected_row.y + int(selected_row.height * float(current_chat.get("selected_contact_y_ratio", 0.16))),
            max(40, min(contact_width, selected_row.right - text_left)),
            max(18, int(selected_row.height * float(current_chat.get("selected_contact_height_ratio", 0.36)))),
        )

    def read_latest_incoming_message(self, image, chat_list_region: Region | None = None) -> OCRResult:
        result = ocr.recognize_region(image, self.latest_incoming_message_region(image, chat_list_region))
        if is_wechat_system_notice(result.text):
            return OCRResult("", 0.0, result.bbox)
        return result

    def latest_incoming_message_region(self, image, chat_list_region: Region | None = None) -> Region:
        bubble = self._detect_latest_incoming_bubble(image, chat_list_region)
        if bubble is not None:
            return bubble
        return self._fallback_latest_incoming_region(image, chat_list_region)

    def incoming_bubble_search_region(self, image, chat_list_region: Region | None = None) -> Region:
        height, width = image.shape[:2]
        ratios = self.config.get("current_chat", {})
        if chat_list_region is not None:
            content_left = chat_list_region.right
        else:
            content_left = int(width * 0.28)
        content_width = max(1, width - content_left)
        x1 = int(content_left + content_width * float(ratios.get("incoming_bubble_x_ratio", 0.01)))
        x2 = int(content_left + content_width * float(ratios.get("incoming_bubble_right_ratio", 0.42)))
        y1 = int(height * float(ratios.get("incoming_bubble_search_y_ratio", 0.48)))
        y2 = int(height * float(ratios.get("incoming_bubble_search_bottom_ratio", 0.9)))
        x1 = max(0, min(width - 1, x1))
        x2 = max(x1 + 1, min(width, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(y1 + 1, min(height, y2))
        return Region(x1, y1, x2 - x1, y2 - y1)

    def current_chat_debug_regions(self, image, chat_list_region: Region | None = None) -> dict[str, Region | None]:
        return {
            "current_title": self.current_chat_title_region(image, chat_list_region),
            "more_info_button": self.more_info_button_region(image, chat_list_region),
            "more_info_panel": self.more_info_panel_region(image, chat_list_region),
            "selected_chat_contact": self.selected_chat_contact_region(image, chat_list_region),
            "incoming_bubble_search": self.incoming_bubble_search_region(image, chat_list_region),
            "latest_incoming_message": self.latest_incoming_message_region(image, chat_list_region),
        }

    def more_info_panel_region(self, image, chat_list_region: Region | None = None) -> Region | None:
        return self._detect_more_info_panel_blue_marker(image, chat_list_region)

    def more_info_button_region(self, image, chat_list_region: Region | None = None) -> Region:
        detected = self._detect_more_info_blue_marker(image, chat_list_region)
        if detected is not None:
            return detected
        height, width = image.shape[:2]
        ratios = self.config.get("current_chat", {})
        content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
        content_width = max(1, width - content_left)
        button_width = max(36, int(content_width * float(ratios.get("more_info_button_width_ratio", 0.032))))
        button_height = max(28, int(height * float(ratios.get("more_info_button_height_ratio", 0.035))))
        right_margin = int(content_width * float(ratios.get("more_info_button_right_margin_ratio", 0.006)))
        x = width - right_margin - button_width
        y = int(height * float(ratios.get("more_info_button_y_ratio", 0.018)))
        return Region(max(content_left, x), max(0, y), min(button_width, width - max(content_left, x)), min(button_height, height - y))

    def _detect_more_info_blue_marker(self, image, chat_list_region: Region | None = None) -> Region | None:
        if image is None:
            return None
        height, width = image.shape[:2]
        content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
        x1 = max(content_left, int(width * 0.82))
        x2 = width
        y1 = 0
        y2 = max(1, int(height * 0.11))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Debug annotations use a saturated blue/cyan outline around the WeChat more-info button.
        mask = cv2.inRange(hsv, np.array([85, 70, 80]), np.array([115, 255, 255]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates: list[Region] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w < 24 or h < 20:
                continue
            if w > width * 0.08 or h > height * 0.08:
                continue
            region = Region(x1 + x, y1 + y, w, h)
            if region.center.x < width * 0.90 or region.center.y > height * 0.09:
                continue
            candidates.append(region)
        if not candidates:
            return None
        latest = max(candidates, key=lambda region: (region.x, region.width * region.height))
        pad = max(3, int(width * 0.002))
        return Region(
            max(0, latest.x - pad),
            max(0, latest.y - pad),
            min(width - max(0, latest.x - pad), latest.width + pad * 2),
            min(height - max(0, latest.y - pad), latest.height + pad * 2),
        )

    def _detect_more_info_panel_blue_marker(self, image, chat_list_region: Region | None = None) -> Region | None:
        if image is None:
            return None
        height, width = image.shape[:2]
        content_left = chat_list_region.right if chat_list_region is not None else int(width * 0.28)
        x1 = max(content_left, int(width * 0.62))
        crop = image[:, x1:width]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Debug annotations draw the opened more-info panel with a saturated blue/cyan outline.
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
        ratios = self.config.get("current_chat", {})
        content_top = max(region.y, int(height * float(ratios.get("more_info_panel_top_ratio", 0.10))))
        pad = max(2, int(width * 0.0015))
        output_x = max(0, region.x - pad)
        output_y = max(0, content_top - pad)
        return Region(
            output_x,
            output_y,
            min(width - output_x, region.width + pad * 2),
            min(height - output_y, region.bottom - content_top + pad * 2),
        )

    def _detect_latest_incoming_bubble(self, image, chat_list_region: Region | None = None) -> Region | None:
        if image is None:
            return None
        height, width = image.shape[:2]
        search_region = self.incoming_bubble_search_region(image, chat_list_region)
        content_width = max(1, width - (chat_list_region.right if chat_list_region is not None else int(width * 0.28)))
        crop = image[search_region.y:search_region.bottom, search_region.x:search_region.right]
        if crop.size == 0:
            return None

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # Incoming bubbles are light gray: low saturation, slightly darker than the white chat background.
        mask = cv2.inRange(hsv, np.array([0, 0, 195]), np.array([180, 45, 245]))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 9))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[Region] = []
        min_area = max(400, int(width * height * 0.00008))
        max_area = int(width * height * 0.025)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < min_area or area > max_area:
                continue
            if w < 30 or h < 22:
                continue
            region = Region(search_region.x + x, search_region.y + y, w, h)
            # Avoid time dividers and wide whitespace bands.
            if region.width > content_width * 0.5:
                continue
            candidates.append(region)
        if not candidates:
            return None
        latest = max(candidates, key=lambda region: region.bottom)
        pad_x = int(width * 0.006)
        pad_y = int(height * 0.006)
        return Region(
            max(0, latest.x - pad_x),
            max(0, latest.y - pad_y),
            min(width - max(0, latest.x - pad_x), latest.width + pad_x * 2),
            min(height - max(0, latest.y - pad_y), latest.height + pad_y * 2),
        )

    def _fallback_latest_incoming_region(self, image, chat_list_region: Region | None = None) -> Region:
        height, width = image.shape[:2]
        ratios = self.config.get("current_chat", {})
        if chat_list_region is not None:
            content_left = chat_list_region.right
            content_width = width - content_left
            return Region(
                int(content_left + content_width * float(ratios.get("incoming_content_x_ratio", 0.015))),
                int(height * float(ratios.get("incoming_y_ratio", 0.62))),
                int(content_width * float(ratios.get("incoming_content_width_ratio", 0.34))),
                int(height * float(ratios.get("incoming_height_ratio", 0.27))),
            )
        return Region(
            int(width * float(ratios.get("incoming_x_ratio", 0.37))),
            int(height * float(ratios.get("incoming_y_ratio", 0.62))),
            int(width * float(ratios.get("incoming_width_ratio", 0.18))),
            int(height * float(ratios.get("incoming_height_ratio", 0.27))),
        )

    def _private_chat_confidence(self, contact: str, preview: str) -> float:
        text = f"{contact} {preview}"
        if not contact.strip():
            return 0.0
        group_markers = ("群聊", "@", "等", "人", "群公告")
        if contact.endswith("群") or any(marker in text for marker in group_markers):
            return 0.2
        return 0.95

    def _detect_selected_chat_row(self, image, chat_list_region: Region) -> Region | None:
        x1 = max(0, chat_list_region.x)
        y1 = max(0, chat_list_region.y)
        x2 = min(image.shape[1], chat_list_region.right)
        y2 = min(image.shape[0], chat_list_region.bottom)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # WeChat selected chat row is a saturated green band.
        lower = np.array([45, 70, 70])
        upper = np.array([95, 255, 255])
        mask = cv2.inRange(hsv, lower, upper)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[Region] = []
        min_width = chat_list_region.width * 0.55
        min_height = max(32, image.shape[0] * 0.035)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            if w >= min_width and h >= min_height:
                candidates.append(Region(x1 + x, y1 + y, w, h))
        if not candidates:
            return None
        return sorted(candidates, key=lambda region: region.width * region.height, reverse=True)[0]

    def _filtered_unread_contacts(self) -> set[str]:
        chat_list_contacts = self.config.get("chat_list", {}).get("filtered_unread_contacts") or []
        blocked_contacts = self.config.get("auto_reply", {}).get("blocked_contacts") or []
        return {normalize_contact_name(contact) for contact in [*chat_list_contacts, *blocked_contacts]}

    def _clean_contact_text(self, text: str) -> str:
        cleaned = re.sub(r"\b\d{1,2}:\d{2}\b", "", text)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned.strip(" .·•")
