from __future__ import annotations

import time
from typing import Any
import re

from core.actions import UIActions
from core.logger import ActionLogger
from core.memory import MessageMemory, message_fingerprint, normalize_message_for_fingerprint
from core.safety import has_min_confidence
from core.screen import activate_wechat, capture_wechat_window, focus_wechat_window
from core.types import Point
from features.auto_reply.chat_reader import ChatListEntry, ChatReader
from features.auto_reply.reply.reply_provider import ReplyProvider, ReplyResult
from features.auto_reply.reply_engine import normalize_contact_name


class ChatSessionProcessor:
    def __init__(
        self,
        config: dict[str, Any],
        reader: ChatReader,
        actions: UIActions,
        logger: ActionLogger,
        reply_provider: ReplyProvider,
        message_memory: MessageMemory,
        stop_flag,
    ):
        self.config = config
        self.reader = reader
        self.actions = actions
        self.logger = logger
        self.reply_provider = reply_provider
        self.message_memory = message_memory
        self.stop_flag = stop_flag
        self._recent_current_chat_replies: dict[str, tuple[str, float]] = {}

    def process_entry(self, window, entry: ChatListEntry) -> None:
        contact = entry.contact.text.strip()
        preview = entry.preview.text.strip()
        if not self._validate_entry(contact, entry):
            return

        click_result = self.actions.safe_click(entry.item.click_point, "open unread private chat")
        self.logger.log_action(
            "auto_reply",
            "open_chat",
            target=contact,
            result="ok" if click_result.ok else "error",
            reason=click_result.reason,
            metadata=click_result.metadata,
        )
        if not click_result.ok:
            return

        if self.config["run"].get("dry_run", False):
            self._dry_run_generate(contact, preview)
            self._refocus_window(window, contact)
            self.logger.log_action(
                "auto_reply",
                "dry_run_stop",
                target=contact,
                result="ok",
                reason="would_open_chat_then_read_last_message_and_send",
            )
            self.logger.log_action("auto_reply", "session_wait_start", target=contact, result="ok", reason="dry_run")
            self.logger.log_action("auto_reply", "session_wait_timeout", target=contact, result="ok", reason="dry_run")
            self.logger.log_action("auto_reply", "session_complete", target=contact, result="ok", reason="dry_run")
            return

        max_replies = int(self.config["auto_reply"].get("max_consecutive_replies_per_chat", 3))
        wait_seconds = float(self.config["auto_reply"].get("response_wait_seconds", 30))
        reply_count = 0
        known_message_id = message_fingerprint(contact, preview) if preview else None

        while not self.stop_flag.stopped:
            if reply_count >= max_replies:
                self.logger.log_action(
                    "auto_reply",
                    "session_complete",
                    target=contact,
                    result="skip",
                    reason="max_consecutive_replies_reached",
                    metadata={"reply_count": reply_count},
                )
                return

            message_id = self._reply_to_latest_message(window, contact, preview, ignore_cooldown=reply_count > 0)
            if message_id is None:
                self.logger.log_action("auto_reply", "session_complete", target=contact, result="ok", reason="no_reply")
                return
            reply_count += 1
            known_message_id = message_id

            next_message_id = self._wait_for_new_message(window, contact, known_message_id, wait_seconds)
            if next_message_id is None:
                self.logger.log_action(
                    "auto_reply",
                    "session_complete",
                    target=contact,
                    result="ok",
                    reason="wait_timeout",
                    metadata={"reply_count": reply_count},
                )
                return
            known_message_id = next_message_id

    def process_current_chat(self, window, chat_list_region=None) -> bool:
        if not self.config.get("current_chat", {}).get("check_enabled", True):
            return False
        min_ocr = float(self.config["ocr"]["min_confidence"])
        current_chat_config = self.config.get("current_chat", {})
        min_contact_ocr = float(current_chat_config.get("contact_min_confidence", min_ocr))
        soft_contact_ocr = float(current_chat_config.get("selected_contact_soft_min_confidence", min_contact_ocr))
        try:
            current = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("auto_reply", "capture_window", result="error", reason=str(exc))
            return False

        current_path = self.logger.save_screenshot(current.image, "current_chat_contact")
        title = self.reader.read_current_chat_title(current.image, chat_list_region)
        raw_contact = title.text.strip()
        contact = raw_contact
        contact_source = "title"
        title_invalid_reason = self._invalid_contact_text_reason(raw_contact)
        if not has_min_confidence(title.confidence, min_contact_ocr) or not raw_contact or title_invalid_reason:
            fallback = self.reader.read_selected_chat_contact(current.image, chat_list_region)
            fallback_contact = fallback.text.strip()
            if has_min_confidence(fallback.confidence, soft_contact_ocr) and fallback_contact:
                raw_contact = fallback_contact
                contact = fallback_contact
                contact_source = (
                    "selected_chat_list"
                    if has_min_confidence(fallback.confidence, min_contact_ocr)
                    else "selected_chat_list_soft"
                )
                self.logger.log_action(
                    "auto_reply",
                    "current_chat_contact_fallback",
                    target=contact,
                    result="ok",
                    reason=f"{contact_source}_contact_used",
                    metadata={
                        "title_confidence": title.confidence,
                        "fallback_confidence": fallback.confidence,
                        "required": min_contact_ocr,
                        "raw_title": title.text,
                        "title_invalid_reason": title_invalid_reason,
                    },
                )
            else:
                self.logger.log_action(
                    "auto_reply",
                    "current_chat_check",
                    result="skip",
                    reason="current_chat_title_ocr_confidence_low",
                    screenshot_path=current_path,
                    metadata={
                        "confidence": title.confidence,
                        "required": min_contact_ocr,
                        "raw_title": title.text,
                        "title_invalid_reason": title_invalid_reason,
                        "fallback_confidence": fallback.confidence,
                        "soft_required": soft_contact_ocr,
                        "raw_fallback_contact": fallback.text,
                    },
                )
                self._focus_input_box(window, "")
                return False
        if not self._validate_current_contact(contact):
            self._focus_input_box(window, contact)
            return False

        latest = self.reader.read_latest_incoming_message(current.image, chat_list_region)
        if not has_min_confidence(latest.confidence, min_ocr) or not latest.text.strip():
            self.logger.log_action(
                "auto_reply",
                "current_chat_check",
                target=contact,
                result="skip",
                reason="current_chat_message_ocr_confidence_low",
                screenshot_path=current_path,
                metadata={"confidence": latest.confidence, "required": min_ocr, "raw_message": latest.text},
            )
            self._focus_input_box(window, contact)
            return False

        message_id = message_fingerprint(contact, latest.text)
        if self.message_memory.is_processed(message_id):
            self.logger.log_action(
                "auto_reply",
                "current_chat_check",
                target=contact,
                result="skip",
                reason="current_chat_message_already_processed",
                screenshot_path=current_path,
                metadata={
                    "message_id": message_id,
                    "raw_message": latest.text,
                    "message_region": latest.bbox.__dict__ if latest.bbox else None,
                },
            )
            self._focus_input_box(window, contact)
            return False
        if self._recently_replied_in_current_chat(contact, latest.text):
            self.logger.log_action(
                "auto_reply",
                "current_chat_check",
                target=contact,
                result="skip",
                reason="current_chat_recently_replied",
                screenshot_path=current_path,
                metadata={
                    "message_id": message_id,
                    "raw_message": latest.text,
                    "message_region": latest.bbox.__dict__ if latest.bbox else None,
                },
            )
            self._focus_input_box(window, contact)
            return False

        self.logger.log_action(
            "auto_reply",
            "current_chat_check",
            target=contact,
            result="ok",
            reason="latest_incoming_message_found",
            screenshot_path=current_path,
            metadata={
                "confidence": latest.confidence,
                "message_id": message_id,
                "contact_source": contact_source,
                "raw_contact": raw_contact,
                "raw_message": latest.text,
                "message_region": latest.bbox.__dict__ if latest.bbox else None,
            },
        )
        if self.config["run"].get("dry_run", False):
            self._dry_run_generate(
                contact,
                latest.text,
                ignore_cooldown=bool(self.config.get("current_chat", {}).get("ignore_cooldown", True)),
            )
            self._refocus_window(window, contact)
            self._focus_input_box(window, contact)
            return True
        sent_id = self._reply_to_message(
            window,
            contact,
            latest.text,
            [],
            screenshot_path=current_path,
            ignore_cooldown=bool(self.config.get("current_chat", {}).get("ignore_cooldown", True)),
        )
        self._focus_input_box(window, contact)
        if sent_id is not None:
            self._remember_current_chat_reply(contact, latest.text)
        return sent_id is not None

    def _validate_entry(self, contact: str, entry: ChatListEntry) -> bool:
        min_ocr = float(self.config["ocr"]["min_confidence"])
        min_private = float(self.config["auto_reply"]["require_private_chat_confidence"])
        if not has_min_confidence(entry.contact.confidence, min_ocr):
            self._log_skip(
                contact,
                "contact_ocr_confidence_low",
                metadata={
                    "confidence": entry.contact.confidence,
                    "required": min_ocr,
                    "red_dot": entry.item.red_dot_region.__dict__,
                    "contact_region": entry.item.contact_region.__dict__,
                    "raw_contact": entry.contact.text,
                },
            )
            return False
        if entry.private_chat_confidence < min_private:
            self._log_skip(contact, "not_confident_private_chat")
            return False
        blocked_contacts = {
            normalize_contact_name(item) for item in self.config["auto_reply"].get("blocked_contacts", [])
        }
        if normalize_contact_name(contact) in blocked_contacts:
            self._log_skip(contact, "contact_blocked")
            return False
        if not has_min_confidence(entry.preview.confidence, min_ocr):
            self.logger.log_action(
                "auto_reply",
                "preview_ocr_low",
                target=contact,
                result="ok",
                reason="will_read_last_message_after_opening_chat",
                metadata={
                    "confidence": entry.preview.confidence,
                    "required": min_ocr,
                    "message_region": entry.item.message_region.__dict__,
                    "raw_preview": entry.preview.text,
                },
            )
        return True

    def _reply_to_latest_message(self, window, contact: str, preview: str, ignore_cooldown: bool = False) -> str | None:
        min_ocr = float(self.config["ocr"]["min_confidence"])
        try:
            current = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("auto_reply", "capture_window", target=contact, result="error", reason=str(exc))
            return None
        opened_path = self.logger.save_screenshot(current.image, "opened_chat")
        latest = self.reader.read_latest_message(current.image)
        latest_message = latest.text or preview
        print(
            "[auto_reply] 打开未读私聊后读取最后一条消息 "
            f"contact={contact} confidence={latest.confidence:.2f} message={latest_message}",
            flush=True,
        )
        self.logger.log_action(
            "auto_reply",
            "latest_message_read",
            target=contact,
            result="ok" if has_min_confidence(latest.confidence, min_ocr) else "skip",
            reason="after_open_chat",
            screenshot_path=opened_path,
            metadata={
                "confidence": latest.confidence,
                "required": min_ocr,
                "latest_message": latest_message,
                "raw_latest_message": latest.text,
                "fallback_preview": preview,
                "message_region": latest.bbox.__dict__ if latest.bbox else None,
            },
        )
        if not has_min_confidence(latest.confidence, min_ocr):
            self._log_skip(contact, "last_message_ocr_confidence_low", screenshot_path=opened_path)
            return None

        recent_messages = [preview] if preview and preview != latest_message else []
        return self._reply_to_message(
            window,
            contact,
            latest_message,
            recent_messages,
            screenshot_path=opened_path,
            ignore_cooldown=ignore_cooldown,
        )

    def _reply_to_message(
        self,
        window,
        contact: str,
        latest_message: str,
        recent_messages: list[str],
        screenshot_path: str | None,
        ignore_cooldown: bool = False,
    ) -> str | None:
        result = self.reply_provider.generate(contact, latest_message, recent_messages, ignore_cooldown=ignore_cooldown)
        self._log_generate_result(contact, result, dry_run=False)
        if not result.should_reply:
            self._log_skip(
                contact,
                result.reason,
                result.message_id,
                screenshot_path=screenshot_path,
                metadata={"intent": result.intent, "need_human": result.need_human},
            )
            return None

        if not self._refocus_window(window, contact):
            return None

        if not self._focus_input_box(window, contact):
            return None

        paste_result = self.actions.paste_text(result.reply_text)
        try:
            after_paste = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("auto_reply", "capture_window", target=contact, result="error", reason=str(exc))
            return None
        paste_path = self.logger.save_screenshot(after_paste.image, "after_paste")
        self.logger.log_action(
            "auto_reply",
            "paste_reply",
            target=contact,
            result="ok" if paste_result.ok else "error",
            reason=paste_result.reason,
            screenshot_path=paste_path,
            metadata=paste_result.metadata,
        )
        if not paste_result.ok:
            return None

        send_result = self.actions.press_enter("send auto reply")
        try:
            after_send = capture_wechat_window(window)
        except RuntimeError as exc:
            self.logger.log_action("auto_reply", "capture_window", target=contact, result="error", reason=str(exc))
            return None
        send_path = self.logger.save_screenshot(after_send.image, "after_send")
        self.logger.log_action(
            "auto_reply",
            "send_reply",
            target=contact,
            result="ok" if send_result.ok else "error",
            reason=send_result.reason,
            screenshot_path=send_path,
        )
        if send_result.ok and result.message_id:
            self.reply_provider.after_sent(result, contact, latest_message)
            return result.message_id
        return None

    def _focus_input_box(self, window, contact: str) -> bool:
        current_chat = self.config.get("current_chat", {})
        bounds = getattr(window, "bounds", None)
        if bounds is None:
            point = Point(0, 0)
        else:
            point = Point(
                int(bounds.x + bounds.width * float(current_chat.get("input_click_x_ratio", 0.56))),
                int(bounds.y + bounds.height * float(current_chat.get("input_click_y_ratio", 0.94))),
            )
        click_result = self.actions.safe_click(point, "focus chat input before paste")
        self.logger.log_action(
            "auto_reply",
            "focus_input",
            target=contact,
            result="ok" if click_result.ok else "error",
            reason=click_result.reason,
            metadata=click_result.metadata,
        )
        return click_result.ok

    def _remember_current_chat_reply(self, contact: str, message: str) -> None:
        self._recent_current_chat_replies[normalize_contact_name(contact)] = (
            normalize_message_for_fingerprint(message),
            time.monotonic(),
        )

    def _recently_replied_in_current_chat(self, contact: str, message: str) -> bool:
        guard_seconds = float(self.config.get("current_chat", {}).get("repeat_guard_seconds", 120))
        if guard_seconds <= 0:
            return False
        key = normalize_contact_name(contact)
        remembered = self._recent_current_chat_replies.get(key)
        if remembered is None:
            return False
        remembered_message, remembered_at = remembered
        if time.monotonic() - remembered_at > guard_seconds:
            self._recent_current_chat_replies.pop(key, None)
            return False
        return remembered_message == normalize_message_for_fingerprint(message)

    def _validate_current_contact(self, contact: str) -> bool:
        blocked_contacts = {
            normalize_contact_name(item) for item in self.config["auto_reply"].get("blocked_contacts", [])
        }
        if normalize_contact_name(contact) in blocked_contacts:
            self._log_skip(contact, "contact_blocked")
            return False
        group_markers = ("群聊", "@", "等", "人", "群公告")
        if contact.endswith("群") or any(marker in contact for marker in group_markers):
            self._log_skip(contact, "current_chat_not_confident_private_chat")
            return False
        return True

    def _invalid_contact_text_reason(self, contact: str) -> str:
        text = contact.strip()
        if not text:
            return "empty_contact"
        suspicious_fragments = (
            "/",
            "~",
            "codex",
            "pesticide",
            "terminal",
            "zsh",
            "bash",
            ".venv",
            "|",
            "©",
        )
        lowered = text.lower()
        if any(fragment in lowered for fragment in suspicious_fragments):
            return "looks_like_window_title"
        if len(text) > int(self.config.get("current_chat", {}).get("max_contact_name_chars", 24)):
            return "contact_name_too_long"
        if re.search(r"\b[a-z]:[\\/]", lowered):
            return "looks_like_path"
        return ""

    def _wait_for_new_message(self, window, contact: str, known_message_id: str, wait_seconds: float) -> str | None:
        self.logger.log_action(
            "auto_reply",
            "session_wait_start",
            target=contact,
            result="ok",
            metadata={"wait_seconds": wait_seconds},
        )
        deadline = time.monotonic() + wait_seconds
        poll_seconds = min(3.0, max(1.0, wait_seconds / 10))
        while time.monotonic() < deadline and not self.stop_flag.stopped:
            time.sleep(poll_seconds)
            try:
                screenshot = capture_wechat_window(window)
            except RuntimeError as exc:
                self.logger.log_action("auto_reply", "capture_window", target=contact, result="error", reason=str(exc))
                return None
            latest = self.reader.read_latest_message(screenshot.image)
            if not latest.text.strip():
                continue
            latest_id = message_fingerprint(contact, latest.text)
            if latest_id != known_message_id and not self.message_memory.is_processed(latest_id):
                self.logger.log_action(
                    "auto_reply",
                    "session_new_message",
                    target=contact,
                    result="ok",
                    metadata={"confidence": latest.confidence},
                )
                return latest_id
        self.logger.log_action("auto_reply", "session_wait_timeout", target=contact, result="ok")
        return None

    def _refocus_window(self, window, contact: str) -> bool:
        activated = activate_wechat(window)
        focus_result = focus_wechat_window(window) if activated else None
        ok = bool(activated and focus_result and focus_result.ok)
        self.logger.log_action(
            "auto_reply",
            "refocus_window",
            target=contact,
            result="ok" if ok else "error",
            reason=(focus_result.reason if focus_result else "activate_wechat_failed"),
            metadata=(focus_result.metadata if focus_result else {}),
        )
        return ok

    def _dry_run_generate(self, contact: str, preview: str, ignore_cooldown: bool = False) -> None:
        message = preview.strip()
        if not message:
            self.logger.log_action(
                "auto_reply",
                "codex_cli_generate",
                target=contact,
                result="skip",
                reason="dry_run_empty_preview",
                metadata={"reply_mode": self.config["auto_reply"].get("reply_mode", "smart")},
            )
            return
        result = self.reply_provider.generate(contact, message, [], ignore_cooldown=ignore_cooldown)
        self._log_generate_result(contact, result, dry_run=True)

    def _log_generate_result(self, contact: str, result: ReplyResult, dry_run: bool) -> None:
        metadata = {
            "reply_mode": self.config["auto_reply"].get("reply_mode", "smart"),
            "message_id": result.message_id,
            "intent": result.intent,
            "need_human": result.need_human,
            "knowledge_used": result.knowledge_used or [],
            "generated_reply": result.reply_text,
            "dry_run": dry_run,
        }
        if result.metadata:
            for key in ("knowledge_result_count", "knowledge_not_found", "duration_seconds", "stderr", "stdout", "output"):
                if key in result.metadata:
                    log_key = f"codex_cli_{key}" if key in {"stderr", "stdout", "output"} else key
                    value = result.metadata[key]
                    metadata[log_key] = value[-500:] if isinstance(value, str) else value
        self.logger.log_action(
            "auto_reply",
            "codex_cli_generate" if metadata["reply_mode"] == "codex_cli_skill" else "generate_reply",
            target=contact,
            result="ok" if result.should_reply else "skip",
            reason=result.reason,
            metadata=metadata,
        )

    def _log_skip(
        self,
        contact: str,
        reason: str,
        message_id: str | None = None,
        screenshot_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        log_metadata = {"message_id": message_id}
        if metadata:
            log_metadata.update(metadata)
        self.logger.log_action(
            "auto_reply",
            "skip",
            target=contact,
            result="skip",
            reason=reason,
            screenshot_path=screenshot_path,
            metadata=log_metadata,
        )
