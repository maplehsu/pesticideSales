from pathlib import Path

import cv2
import pytest

from core.config import DEFAULT_CONFIG
from core.types import Region
from features.auto_reply.chat_reader import ChatReader


def test_detect_latest_incoming_bubble_from_saved_screenshot():
    screenshot = Path("logs/screenshots/20260708T030531461659Z_current_chat_contact.png")
    if not screenshot.exists():
        pytest.skip("saved WeChat screenshot is not available")
    image = cv2.imread(str(screenshot))
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)

    bubble = reader._detect_latest_incoming_bubble(image, Region(120, 0, 602, 1722))

    assert bubble is not None
    assert bubble.y > 1350
    assert bubble.height < 130
