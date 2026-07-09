from __future__ import annotations

import signal
import time
from typing import Any

from core.actions import UIActions
from core.logger import ActionLogger
from core.memory import MessageMemory
from core.safety import window_meets_min_size
from core.screen import activate_wechat, capture_wechat_window, find_wechat_window, focus_wechat_window, set_wechat_window_bounds
from core.stopper import StopKeyListener
from core.types import Region
from features.auto_reply.debug_images import save_detection_debug_images
from features.auto_reply.chat_list_locator import locate_chat_list
from features.auto_reply.chat_reader import ChatReader
from features.auto_reply.reply.reply_decision_engine import ReplyDecisionEngine
from features.auto_reply.reply.reply_provider import build_reply_provider
from features.auto_reply.session_processor import ChatSessionProcessor


class StopFlag:
    def __init__(self) -> None:
        self.stopped = False

    def stop(self, *_args: object) -> None:
        self.stopped = True


class AutoReplyAgent:
    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.stop_flag = StopFlag()
        self.logger = ActionLogger(
            config["logging"]["action_log"],
            config["screenshot"]["directory"],
            console=bool(config["logging"].get("console", True)),
        )
        self.logger.cleanup_screenshots("auto_reply", config["screenshot"].get("retention_days"))
        self.memory = MessageMemory()
        self.reader = ChatReader(
            min_ocr_confidence=float(config["ocr"]["min_confidence"]),
            private_chat_confidence=float(config["auto_reply"]["require_private_chat_confidence"]),
            red_dot_confidence=float(config["detector"]["red_dot_min_confidence"]),
            config=config,
        )
        self.actions = UIActions(dry_run=bool(config["run"].get("dry_run", False)))
        self.reply_decision_engine = ReplyDecisionEngine(config, message_memory=self.memory)
        self.reply_provider = build_reply_provider(config, self.memory, self.reply_decision_engine)
        self.session_processor = ChatSessionProcessor(
            config,
            self.reader,
            self.actions,
            self.logger,
            self.reply_provider,
            self.memory,
            self.stop_flag,
        )
        self.stop_listener = StopKeyListener(config["app"].get("stop_key", "esc"), self.stop_flag.stop)

    def run(self) -> None:
        signal.signal(signal.SIGINT, self.stop_flag.stop)
        self.stop_listener.start()
        self.logger.log_action(
            "auto_reply",
            "start",
            result="ok",
            reason="dry_run" if self.config["run"].get("dry_run") else "live",
        )
        try:
            while not self.stop_flag.stopped:
                try:
                    self.run_once()
                except Exception as exc:
                    self.logger.log_action("auto_reply", "loop_error", result="error", reason=str(exc))
                time.sleep(float(self.config["wechat"]["poll_interval_seconds"]))
        finally:
            self.stop_listener.stop()
            self.logger.log_action("auto_reply", "stop", result="ok")


    def run_once(self) -> None:
        window = find_wechat_window(self.config["wechat"]["app_name"])
        if window is None:
            self.logger.log_action("auto_reply", "find_window", result="skip", reason="wechat_window_not_found")
            return
        activated = activate_wechat(window)
        self.logger.log_action(
            "auto_reply",
            "find_window",
            target=window.owner_name,
            result="ok",
            reason=f"title={window.title or '-'} activated={activated}",
            metadata={"bounds": window.bounds.__dict__, "pid": window.pid, "window_id": window.window_id},
        )
        if not activated:
            self.logger.log_action(
                "auto_reply",
                "activate_window",
                target=window.owner_name,
                result="error",
                reason="failed_to_activate_wechat_before_focus_click",
                metadata={"pid": window.pid, "window_id": window.window_id},
            )
            return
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
                "auto_reply",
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
                "auto_reply",
                "validate_window",
                result="skip",
                reason="window_too_small_after_fix",
                metadata={
                    "bounds": window.bounds.__dict__,
                    "min_width": min_width,
                    "min_height": min_height,
                },
            )
            return
        time.sleep(0.25)
        focus_result = focus_wechat_window(window)
        self.logger.log_action(
            "auto_reply",
            "focus_window",
            target=window.owner_name,
            result="ok" if focus_result.ok else "error",
            reason=focus_result.reason,
            metadata=focus_result.metadata,
        )
        if not focus_result.ok:
            return
        self.actions.bounds = window.bounds
        try:
            screenshot = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("auto_reply", "capture_window", result="error", reason=str(exc))
            return
        start_path = self.logger.save_screenshot(screenshot.image, "poll")
        chat_list_location = locate_chat_list(screenshot.image, self.config)
        self.logger.log_action(
            "auto_reply",
            "locate_chat_list",
            result="ok",
            reason=f"source={chat_list_location.source}",
            metadata={"confidence": chat_list_location.confidence, "region": chat_list_location.region.__dict__},
        )
        read_result = self.reader.read_unread_entries(screenshot.image, screenshot.region, chat_list_location.region)
        entries = read_result.entries
        all_items = [entry.item for entry in [*read_result.entries, *read_result.filtered_entries]]
        if self.config.get("debug", {}).get("save_detection_debug_images", True):
            current_chat_regions = self.reader.current_chat_debug_regions(screenshot.image, chat_list_location.region)
            debug_paths = save_detection_debug_images(
                screenshot.image,
                self.config["screenshot"]["directory"],
                chat_list_location.region,
                chat_list_location.source,
                all_items,
                current_chat_regions=current_chat_regions,
            )
            self.logger.log_action(
                "auto_reply",
                "save_detection_debug_images",
                result="ok",
                metadata={"count": len(debug_paths), **debug_paths},
            )
        if read_result.filtered_entries:
            self.logger.log_action(
                "auto_reply",
                "filter_unread_contacts",
                result="ok",
                reason="chat_list_filtered_unread_contacts",
                metadata={
                    "count": len(read_result.filtered_entries),
                    "contacts": [entry.contact.text for entry in read_result.filtered_entries],
                },
            )
        self.logger.log_action(
            "auto_reply",
            "detect_unread",
            result="ok",
            screenshot_path=start_path,
            metadata={
                "count": len(entries),
                "image_width": int(screenshot.image.shape[1]),
                "image_height": int(screenshot.image.shape[0]),
            },
        )
        self.logger.log_action(
            "auto_reply",
            "unread_count",
            result="ok",
            reason=f"未读候选数量={len(entries)}",
            metadata={"count": len(entries)},
        )
        self.session_processor.process_current_chat(window, chat_list_location.region)
        if not entries:
            return
        for entry in entries:
            if self.stop_flag.stopped:
                return
            self.session_processor.process_entry(window, entry)
