from __future__ import annotations

import json
from copy import deepcopy

import cv2
import numpy as np

from core import ocr
from core.config import DEFAULT_CONFIG
from core.ocr import TesseractOCRProvider
from core.types import ActionResult, OCRResult, Point, Region, Screenshot, WindowInfo
from features.auto_reply.chat_list_locator import ChatListLocation
from features.group_friend_adder.agent import GroupFriendAdderAgent
from features.group_friend_adder.group_locator import (
    GroupCandidate,
    GroupLocateResult,
    GroupLocator,
    detect_more_info_panel_region,
    detect_view_more_button_region,
    group_name_matches_prefix,
    more_info_button_region,
)


class SequenceOCRProvider:
    def __init__(self, results):
        self.results = list(results)
        self.index = 0

    def recognize_region(self, image, region):
        if self.index >= len(self.results):
            return OCRResult("", 0.0, region)
        text, confidence = self.results[self.index]
        self.index += 1
        return OCRResult(text, confidence, region)


def test_group_name_matches_prefix_ignores_whitespace():
    assert group_name_matches_prefix(" 自动 加 好友 A群", ["自动加好友"])
    assert not group_name_matches_prefix("客户群 自动加好友", ["自动加好友"])


def test_group_locator_returns_topmost_matching_group():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    screen_region = Region(0, 33, 1400, 900)
    provider = SequenceOCRProvider(
        [
            ("普通群", 0.98),
            ("自动加好友 B群", 0.93),
            ("自动加好友 A群", 0.95),
        ]
    )
    ocr.set_provider(provider)
    try:
        result = GroupLocator(min_confidence=0.7, config=DEFAULT_CONFIG).locate(
            image,
            screen_region,
            chat_list_region,
            ["自动加好友"],
        )
    finally:
        ocr.set_provider(TesseractOCRProvider())

    assert result.reason == "matched"
    assert result.candidate is not None
    assert result.candidate.name == "自动加好友 B群"
    assert result.candidate.row_index == 1
    assert [candidate.name for candidate in result.candidates] == ["自动加好友 B群", "自动加好友 A群"]


def test_group_locator_returns_not_found_when_no_confident_prefix_match():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    provider = SequenceOCRProvider(
        [
            ("自动加好友 低置信度", 0.4),
            ("普通群", 0.99),
        ]
    )
    ocr.set_provider(provider)
    try:
        result = GroupLocator(min_confidence=0.7, config=DEFAULT_CONFIG).locate(
            image,
            Region(0, 0, 1400, 900),
            chat_list_region,
            ["自动加好友"],
        )
    finally:
        ocr.set_provider(TesseractOCRProvider())

    assert result.candidate is None
    assert result.candidates == []
    assert result.reason == "target_group_not_found"


def test_more_info_button_region_uses_configured_ratios():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)

    region = more_info_button_region(image, chat_list_region, DEFAULT_CONFIG)

    assert region.x == 1359
    assert region.y == 16
    assert region.width == 36
    assert region.height == 31


def test_detect_more_info_panel_region_detects_debug_marker():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    cv2_blue = (255, 170, 0)
    cv2.rectangle(image, (1120, 8), (1398, 890), cv2_blue, 4)

    region = detect_more_info_panel_region(image, chat_list_region, DEFAULT_CONFIG)

    assert region is not None
    assert region.x <= 1120
    assert region.right >= 1398
    assert region.y == int(image.shape[0] * DEFAULT_CONFIG["current_chat"]["more_info_panel_top_ratio"]) - 2


def test_detect_more_info_panel_region_fallback_uses_configured_top_offset():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    chat_list_region = Region(80, 0, 360, 900)
    divider_x = 1120
    image[:, divider_x - 1 : divider_x + 1] = 210
    image[:, divider_x + 1 :] = 245

    region = detect_more_info_panel_region(image, chat_list_region, DEFAULT_CONFIG)

    assert region is not None
    assert region.y == int(image.shape[0] * DEFAULT_CONFIG["current_chat"]["more_info_panel_top_ratio"])
    assert region.height == image.shape[0] - region.y


def test_detect_view_more_button_region_merges_text_row():
    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    panel = Region(1040, 90, 300, 760)
    gray = (170, 170, 170)
    cv2.rectangle(image, (1138, 480), (1182, 497), gray, -1)
    cv2.rectangle(image, (1194, 480), (1240, 497), gray, -1)
    cv2.rectangle(image, (1248, 482), (1258, 495), gray, -1)

    region = detect_view_more_button_region(image, panel)

    assert region is not None
    assert region.x <= 1138
    assert region.right >= 1258
    assert region.y <= 480
    assert region.bottom >= 497


def test_group_adder_dry_run_logs_planned_clicks(tmp_path, monkeypatch):
    config = deepcopy(DEFAULT_CONFIG)
    config["run"]["dry_run"] = True
    config["wechat"]["window"]["fixed_enabled"] = False
    config["logging"]["console"] = False
    config["logging"]["action_log"] = str(tmp_path / "actions.log")
    config["screenshot"]["directory"] = str(tmp_path / "screenshots")

    image = np.full((900, 1400, 3), 255, dtype=np.uint8)
    screen_region = Region(0, 0, 1400, 900)
    window = WindowInfo(1, "WeChat", "微信", screen_region, pid=123)
    chat_list = Region(80, 0, 360, 900)
    candidate = GroupCandidate(
        name="自动加好友 测试群",
        normalized_name="自动加好友测试群",
        confidence=0.95,
        row_region=Region(80, 126, 360, 79),
        name_region=Region(155, 135, 276, 28),
        click_point=Point(242, 165),
        row_index=1,
    )

    monkeypatch.setattr("features.group_friend_adder.agent.find_wechat_window", lambda app_name: window)
    monkeypatch.setattr("features.group_friend_adder.agent.activate_wechat", lambda found: True)
    monkeypatch.setattr(
        "features.group_friend_adder.agent.focus_wechat_window",
        lambda found: ActionResult(True, "focus_window_click", "focused", {"point": {"x": 700, "y": 24}}),
    )
    monkeypatch.setattr(
        "features.group_friend_adder.agent.capture_wechat_window",
        lambda found: Screenshot(image=image, region=screen_region),
    )
    monkeypatch.setattr(
        "features.group_friend_adder.agent.locate_chat_list",
        lambda captured, cfg: ChatListLocation(chat_list, "test", 1.0),
    )

    agent = GroupFriendAdderAgent(config)
    agent.locator = type(
        "FakeLocator",
        (),
        {"locate": lambda self, captured, region, located, prefixes: GroupLocateResult(candidate, [candidate], "matched")},
    )()

    assert agent.run_once()

    records = [
        json.loads(line)
        for line in (tmp_path / "actions.log").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    open_group = next(record for record in records if record["action"] == "open_target_group")
    open_more = next(record for record in records if record["action"] == "open_more_info")
    debug_records = [record for record in records if record["action"] == "save_detection_debug_images"]
    assert open_group["metadata"]["point"] == {"x": 242, "y": 165}
    assert open_more["metadata"]["point"]["x"] > 1300
    assert len(debug_records) == 2
    assert debug_records[0]["reason"] == "target_group_located"
    assert debug_records[1]["reason"] == "more_info_button_located"
    assert any(record["action"] == "dry_run_stop" for record in records)


def test_group_adder_clicks_view_more_members_after_more_info_opens(tmp_path, monkeypatch):
    config = deepcopy(DEFAULT_CONFIG)
    config["run"]["dry_run"] = False
    config["wechat"]["window"]["fixed_enabled"] = False
    config["logging"]["console"] = False
    config["logging"]["action_log"] = str(tmp_path / "actions.log")
    config["screenshot"]["directory"] = str(tmp_path / "screenshots")

    base = np.full((900, 1400, 3), 255, dtype=np.uint8)
    after_more = base.copy()
    cv2_blue = (255, 170, 0)
    gray = (170, 170, 170)
    cv2.rectangle(after_more, (1120, 8), (1398, 890), cv2_blue, 4)
    cv2.rectangle(after_more, (1188, 480), (1232, 497), gray, -1)
    cv2.rectangle(after_more, (1244, 480), (1290, 497), gray, -1)
    cv2.rectangle(after_more, (1298, 482), (1308, 495), gray, -1)
    all_members = after_more.copy()

    screen_region = Region(0, 0, 1400, 900)
    window = WindowInfo(1, "WeChat", "微信", screen_region, pid=123)
    chat_list = Region(80, 0, 360, 900)
    candidate = GroupCandidate(
        name="自动加好友 测试群",
        normalized_name="自动加好友测试群",
        confidence=0.95,
        row_region=Region(80, 126, 360, 79),
        name_region=Region(155, 135, 276, 28),
        click_point=Point(242, 165),
        row_index=1,
    )
    screenshots = iter(
        [
            Screenshot(image=base, region=screen_region),
            Screenshot(image=base, region=screen_region),
            Screenshot(image=after_more, region=screen_region),
            Screenshot(image=all_members, region=screen_region),
        ]
    )

    class FakeActions:
        bounds = None

        def __init__(self):
            self.points = []

        def safe_click(self, point, reason):
            self.points.append((point, reason))
            return ActionResult(True, "click", reason, {"point": point.__dict__})

    monkeypatch.setattr("features.group_friend_adder.agent.find_wechat_window", lambda app_name: window)
    monkeypatch.setattr("features.group_friend_adder.agent.activate_wechat", lambda found: True)
    monkeypatch.setattr(
        "features.group_friend_adder.agent.focus_wechat_window",
        lambda found: ActionResult(True, "focus_window_click", "focused", {"point": {"x": 700, "y": 24}}),
    )
    monkeypatch.setattr("features.group_friend_adder.agent.capture_wechat_window", lambda found: next(screenshots))
    monkeypatch.setattr(
        "features.group_friend_adder.agent.locate_chat_list",
        lambda captured, cfg: ChatListLocation(chat_list, "test", 1.0),
    )

    agent = GroupFriendAdderAgent(config)
    agent.actions = FakeActions()
    agent.locator = type(
        "FakeLocator",
        (),
        {"locate": lambda self, captured, region, located, prefixes: GroupLocateResult(candidate, [candidate], "matched")},
    )()

    assert agent.run_once()
    assert len(agent.actions.points) == 3
    assert agent.actions.points[-1][1] == "open all group members"

    records = [
        json.loads(line)
        for line in (tmp_path / "actions.log").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    locate_button = next(record for record in records if record["action"] == "locate_view_more_members_button")
    open_all = next(record for record in records if record["action"] == "open_all_members")
    verify_all = next(record for record in records if record["action"] == "verify_all_members_opened")
    assert locate_button["result"] == "ok"
    assert open_all["result"] == "ok"
    assert verify_all["result"] == "ok"
