from __future__ import annotations

import time
from typing import Any

from core.actions import UIActions
from core.logger import ActionLogger
from core.safety import window_meets_min_size
from core.screen import activate_wechat, capture_wechat_window, find_wechat_window, focus_wechat_window, set_wechat_window_bounds
from core.types import Point, Region
from features.auto_reply.chat_list_locator import locate_chat_list
from features.auto_reply.debug_images import save_detection_debug_images
from features.group_friend_adder.group_locator import (
    GroupLocator,
    detect_more_info_panel_region,
    detect_view_more_button_region,
    more_info_button_region,
)


class GroupFriendAdderAgent:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.logger = ActionLogger(
            config["logging"]["action_log"],
            config["screenshot"]["directory"],
            console=bool(config["logging"].get("console", True)),
        )
        self.logger.cleanup_screenshots("group_friend_adder", config["screenshot"].get("retention_days"))
        self.actions = UIActions(dry_run=bool(config["run"].get("dry_run", False)))
        self.locator = GroupLocator(
            min_confidence=float(config["ocr"]["min_confidence"]),
            config=config,
        )

    def run(self) -> None:
        self.logger.log_action(
            "group_friend_adder",
            "start",
            result="ok",
            reason="dry_run" if self.config["run"].get("dry_run") else "live",
        )
        completed = self.run_once()
        self.logger.log_action(
            "group_friend_adder",
            "stop",
            result="ok" if completed else "skip",
            reason="phase_1_complete" if completed else "phase_1_stopped_before_completion",
        )

    def run_once(self) -> bool:
        window = find_wechat_window(self.config["wechat"]["app_name"])
        if window is None:
            self.logger.log_action(
                "group_friend_adder",
                "find_window",
                result="skip",
                reason="wechat_window_not_found",
            )
            return False

        activated = activate_wechat(window)
        self.logger.log_action(
            "group_friend_adder",
            "find_window",
            target=window.owner_name,
            result="ok",
            reason=f"title={window.title or '-'} activated={activated}",
            metadata={"bounds": window.bounds.__dict__, "pid": window.pid, "window_id": window.window_id},
        )
        if not activated:
            self.logger.log_action(
                "group_friend_adder",
                "activate_window",
                target=window.owner_name,
                result="error",
                reason="failed_to_activate_wechat_before_focus_click",
                metadata={"pid": window.pid, "window_id": window.window_id},
            )
            return False

        window = self._fix_and_validate_window(window)
        if window is None:
            return False

        focus_result = focus_wechat_window(window)
        self.logger.log_action(
            "group_friend_adder",
            "focus_window",
            target=window.owner_name,
            result="ok" if focus_result.ok else "error",
            reason=focus_result.reason,
            metadata=focus_result.metadata,
        )
        if not focus_result.ok:
            return False

        self.actions.bounds = window.bounds
        screenshot = self._capture(window, "startup")
        if screenshot is None:
            return False

        chat_list_location = locate_chat_list(screenshot.image, self.config)
        self.logger.log_action(
            "group_friend_adder",
            "locate_chat_list",
            result="ok",
            reason=f"source={chat_list_location.source}",
            metadata={"confidence": chat_list_location.confidence, "region": chat_list_location.region.__dict__},
        )

        prefixes = self.config["group_friend_adder"].get("group_name_prefixes", [])
        locate_result = self.locator.locate(
            screenshot.image,
            screenshot.region,
            chat_list_location.region,
            prefixes,
        )
        if locate_result.candidate is None:
            screenshot_path = self.logger.save_screenshot(screenshot.image, "group_target_not_found")
            self.logger.log_action(
                "group_friend_adder",
                "locate_target_group",
                result="skip",
                reason=locate_result.reason,
                screenshot_path=screenshot_path,
                metadata={"prefixes": prefixes, "candidate_count": len(locate_result.candidates)},
            )
            return False

        candidate = locate_result.candidate
        before_open_path = self.logger.save_screenshot(screenshot.image, "group_target_before_click")
        self._save_debug_images(
            screenshot.image,
            chat_list_location.region,
            chat_list_location.source,
            {
                "target_group_row": candidate.row_region,
                "target_group_name_ocr": candidate.name_region,
                "target_group_click": _image_point_as_region(
                    _screen_point_to_image(candidate.click_point, screenshot.region, screenshot.image)
                ),
            },
            reason="target_group_located",
        )
        self.logger.log_action(
            "group_friend_adder",
            "locate_target_group",
            target=candidate.name,
            result="ok",
            reason="matched_topmost_group_prefix",
            screenshot_path=before_open_path,
            metadata={
                "confidence": candidate.confidence,
                "row_index": candidate.row_index,
                "row_region": candidate.row_region.__dict__,
                "name_region": candidate.name_region.__dict__,
                "candidate_count": len(locate_result.candidates),
                "click_point": candidate.click_point.__dict__,
            },
        )

        click_result = self.actions.safe_click(candidate.click_point, "open target group chat")
        self.logger.log_action(
            "group_friend_adder",
            "open_target_group",
            target=candidate.name,
            result="ok" if click_result.ok else "error",
            reason=click_result.reason,
            metadata=click_result.metadata,
        )
        if not click_result.ok:
            return False
        if self.config["run"].get("dry_run"):
            self.logger.log_action(
                "group_friend_adder",
                "dry_run_open_group",
                target=candidate.name,
                result="ok",
                reason="would_open_target_group",
            )

        time.sleep(0.35)
        selected = self._capture(window, "group_selected")
        if selected is None:
            return False

        button_region = more_info_button_region(selected.image, chat_list_location.region, self.config)
        button_screen_point = _image_region_center_to_screen(button_region, selected.region, selected.image)
        self._save_debug_images(
            selected.image,
            chat_list_location.region,
            chat_list_location.source,
            {
                "target_group_row": candidate.row_region,
                "target_group_name_ocr": candidate.name_region,
                "more_info_button": button_region,
                "target_group_click": _image_point_as_region(
                    _screen_point_to_image(button_screen_point, selected.region, selected.image)
                ),
            },
            reason="more_info_button_located",
        )
        self.logger.log_action(
            "group_friend_adder",
            "locate_more_info_button",
            target=candidate.name,
            result="ok",
            reason="configured_ratio",
            screenshot_path=selected.path,
            metadata={"button_region": button_region.__dict__, "click_point": button_screen_point.__dict__},
        )
        more_result = self.actions.safe_click(button_screen_point, "open group more info panel")
        self.logger.log_action(
            "group_friend_adder",
            "open_more_info",
            target=candidate.name,
            result="ok" if more_result.ok else "error",
            reason=more_result.reason,
            metadata=more_result.metadata,
        )
        if not more_result.ok:
            return False
        if self.config["run"].get("dry_run"):
            self.logger.log_action(
                "group_friend_adder",
                "dry_run_stop",
                target=candidate.name,
                result="ok",
                reason="would_click_more_info_then_verify_panel",
            )
            return True

        time.sleep(0.5)
        after_more = self._capture(window, "group_more_info_after_click")
        if after_more is None:
            return False
        panel_region = detect_more_info_panel_region(after_more.image, chat_list_location.region, self.config)
        view_more_region = detect_view_more_button_region(after_more.image, panel_region)
        self._save_debug_images(
            after_more.image,
            chat_list_location.region,
            chat_list_location.source,
            {
                "more_info_button": button_region,
                "more_info_panel": panel_region,
                "view_more_members_button": view_more_region,
            },
            reason="more_info_panel_verification",
        )
        if panel_region is None:
            self.logger.log_action(
                "group_friend_adder",
                "verify_more_info_panel",
                target=candidate.name,
                result="error",
                reason="more_info_panel_not_detected",
                screenshot_path=after_more.path,
            )
            return False

        self.logger.log_action(
            "group_friend_adder",
            "verify_more_info_panel",
            target=candidate.name,
            result="ok",
            reason="more_info_panel_detected",
            screenshot_path=after_more.path,
            metadata={
                "panel_region": panel_region.__dict__,
                "view_more_members_button_region": view_more_region.__dict__ if view_more_region else None,
            },
        )
        if view_more_region is None:
            self.logger.log_action(
                "group_friend_adder",
                "locate_view_more_members_button",
                target=candidate.name,
                result="error",
                reason="view_more_members_button_not_detected",
                screenshot_path=after_more.path,
                metadata={"panel_region": panel_region.__dict__},
            )
            return False

        view_more_point = _image_region_center_to_screen(view_more_region, after_more.region, after_more.image)
        self.logger.log_action(
            "group_friend_adder",
            "locate_view_more_members_button",
            target=candidate.name,
            result="ok",
            reason="view_more_members_button_detected",
            screenshot_path=after_more.path,
            metadata={"button_region": view_more_region.__dict__, "click_point": view_more_point.__dict__},
        )
        view_more_result = self.actions.safe_click(view_more_point, "open all group members")
        self.logger.log_action(
            "group_friend_adder",
            "open_all_members",
            target=candidate.name,
            result="ok" if view_more_result.ok else "error",
            reason=view_more_result.reason,
            metadata=view_more_result.metadata,
        )
        if not view_more_result.ok:
            return False

        time.sleep(0.5)
        all_members = self._capture(window, "group_all_members_after_click")
        if all_members is None:
            return False
        self._save_debug_images(
            all_members.image,
            chat_list_location.region,
            chat_list_location.source,
            {
                "more_info_panel": detect_more_info_panel_region(all_members.image, chat_list_location.region, self.config),
            },
            reason="all_members_opened",
        )
        self.logger.log_action(
            "group_friend_adder",
            "verify_all_members_opened",
            target=candidate.name,
            result="ok",
            reason="clicked_view_more_members_button",
            screenshot_path=all_members.path,
        )
        return True

    def _fix_and_validate_window(self, window):
        window_config = self.config["wechat"]["window"]
        if window_config.get("fixed_enabled", False):
            target_bounds = Region(
                int(window_config.get("x", window.bounds.x)),
                int(window_config.get("y", window.bounds.y)),
                int(window_config.get("width", window.bounds.width)),
                int(window_config.get("height", window.bounds.height)),
            )
            bounds_result = set_wechat_window_bounds(window, target_bounds)
            self.logger.log_action(
                "group_friend_adder",
                "fix_window_bounds",
                target=window.owner_name,
                result="ok" if bounds_result.ok else "error",
                reason=bounds_result.reason,
                metadata=bounds_result.metadata,
            )
            refreshed = find_wechat_window(self.config["wechat"]["app_name"])
            if refreshed is not None:
                window = refreshed

        min_width = int(self.config["wechat"]["window"]["min_width"])
        min_height = int(self.config["wechat"]["window"]["min_height"])
        if not window_meets_min_size(window, min_width, min_height):
            self.logger.log_action(
                "group_friend_adder",
                "validate_window",
                result="skip",
                reason="window_too_small_after_fix",
                metadata={
                    "bounds": window.bounds.__dict__,
                    "min_width": min_width,
                    "min_height": min_height,
                },
            )
            return None
        return window

    def _capture(self, window, label: str):
        try:
            screenshot = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("group_friend_adder", "capture_window", result="error", reason=str(exc))
            return None
        path = self.logger.save_screenshot(screenshot.image, label)
        self.logger.log_action(
            "group_friend_adder",
            "capture_window",
            result="ok",
            reason=label,
            screenshot_path=path,
            metadata={
                "image_width": int(screenshot.image.shape[1]),
                "image_height": int(screenshot.image.shape[0]),
            },
        )
        return type(screenshot)(image=screenshot.image, region=screenshot.region, path=path)

    def _save_debug_images(
        self,
        image,
        chat_list_region: Region,
        chat_list_source: str,
        regions: dict[str, Region | None],
        reason: str,
    ) -> None:
        if not self.config.get("debug", {}).get("save_detection_debug_images", True):
            return
        paths = save_detection_debug_images(
            image,
            self.config["screenshot"]["directory"],
            chat_list_region,
            chat_list_source,
            [],
            current_chat_regions=regions,
        )
        self.logger.log_action(
            "group_friend_adder",
            "save_detection_debug_images",
            result="ok",
            reason=reason,
            metadata={"count": len(paths), **paths},
        )


def _image_region_center_to_screen(region: Region, screen_region: Region, image) -> Point:
    scale_x = image.shape[1] / screen_region.width if screen_region.width else 1.0
    scale_y = image.shape[0] / screen_region.height if screen_region.height else 1.0
    return Point(
        screen_region.x + int(region.center.x / scale_x),
        screen_region.y + int(region.center.y / scale_y),
    )


def _screen_point_to_image(point: Point, screen_region: Region, image) -> Point:
    scale_x = image.shape[1] / screen_region.width if screen_region.width else 1.0
    scale_y = image.shape[0] / screen_region.height if screen_region.height else 1.0
    return Point(
        int((point.x - screen_region.x) * scale_x),
        int((point.y - screen_region.y) * scale_y),
    )


def _image_point_as_region(point: Point) -> Region:
    return Region(point.x, point.y, 1, 1)
