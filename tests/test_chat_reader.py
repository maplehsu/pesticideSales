import cv2
import numpy as np

from core import ocr
from core.config import DEFAULT_CONFIG
from core.ocr import TesseractOCRProvider
from core.types import OCRResult
from core.types import Region
from features.auto_reply.chat_reader import ChatReader


def test_filtered_unread_contacts_merge_chat_list_and_blocked_contacts():
    reader = ChatReader(
        min_ocr_confidence=0.7,
        private_chat_confidence=0.8,
        red_dot_confidence=0.65,
        config={
            "chat_list": {"filtered_unread_contacts": ["文件传输助手"]},
            "auto_reply": {"blocked_contacts": ["腾讯新闻"]},
        },
    )

    assert reader._filtered_unread_contacts() == {"文件传输助手", "腾讯新闻"}
    assert "腾讯新闻" in reader._filtered_unread_contacts()


def test_current_chat_debug_regions_include_bottom_message_area():
    image = np.full((900, 1400, 3), 245, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    image[120:210, 80:440] = (30, 180, 90)
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)

    regions = reader.current_chat_debug_regions(image, chat_list_region)

    assert regions["current_title"] is not None
    assert regions["more_info_button"] is not None
    assert regions["more_info_panel"] is None
    assert regions["incoming_bubble_search"] is not None
    assert regions["latest_incoming_message"] is not None
    assert regions["latest_incoming_message"].y >= int(image.shape[0] * 0.48)
    assert regions["incoming_bubble_search"].y <= int(image.shape[0] * 0.10)
    assert regions["incoming_bubble_search"].bottom >= int(image.shape[0] * 0.89)
    assert regions["incoming_bubble_search"].right <= image.shape[1]
    content_width = image.shape[1] - chat_list_region.right
    assert regions["incoming_bubble_search"].width == int(content_width * 0.70)
    assert regions["selected_chat_contact"] is not None
    assert chat_list_region.x < regions["selected_chat_contact"].x < chat_list_region.right
    assert regions["more_info_button"].x > int(image.shape[1] * 0.9)
    assert regions["more_info_button"].y < int(image.shape[0] * 0.08)


def test_more_info_button_region_detects_blue_marker():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    cv2_blue = (255, 170, 0)
    image[20:56, 1320:1368] = 255

    cv2.rectangle(image, (1320, 20), (1368, 56), cv2_blue, 4)
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)

    region = reader.more_info_button_region(image, chat_list_region)

    assert region.x <= 1320
    assert region.right >= 1368
    assert region.y <= 20
    assert region.bottom >= 56


def test_more_info_panel_region_detects_opened_blue_marker():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    cv2_blue = (255, 170, 0)

    cv2.rectangle(image, (1120, 8), (1398, 890), cv2_blue, 4)
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)

    region = reader.more_info_panel_region(image, chat_list_region)

    assert region is not None
    assert region.x <= 1120
    assert region.right >= 1398
    assert region.y == int(image.shape[0] * DEFAULT_CONFIG["current_chat"]["more_info_panel_top_ratio"]) - 2
    assert region.bottom >= 890


def test_wide_incoming_search_ignores_outgoing_green_bubbles():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)

    gray_bubble = Region(480, 160, 120, 44)
    green_bubble = Region(980, 700, 260, 54)
    image[gray_bubble.y:gray_bubble.bottom, gray_bubble.x:gray_bubble.right] = (235, 235, 235)
    image[green_bubble.y:green_bubble.bottom, green_bubble.x:green_bubble.right] = (170, 235, 150)

    bubble = reader._detect_latest_incoming_bubble(image, chat_list_region)

    assert bubble is not None
    assert bubble.x < green_bubble.x
    assert bubble.y < green_bubble.y


def test_latest_incoming_message_ignores_wechat_recall_notice():
    class FakeOCRProvider:
        def recognize_region(self, image, region):
            return OCRResult("你撤回了一条消息", 0.96, region)

    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    reader = ChatReader(0.7, 0.8, 0.65, DEFAULT_CONFIG)
    ocr.set_provider(FakeOCRProvider())
    try:
        result = reader.read_latest_incoming_message(image, chat_list_region)
    finally:
        ocr.set_provider(TesseractOCRProvider())

    assert result.text == ""
    assert result.confidence == 0.0
