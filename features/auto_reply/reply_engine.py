from __future__ import annotations

from typing import Any

from core.memory import MessageMemory, message_fingerprint
from core.safety import contains_blocked_keyword
from core.types import Decision
from features.auto_reply.system_notice import is_wechat_system_notice


def normalize_contact_name(contact: str) -> str:
    return "".join(contact.split())


def should_reply(
    contact: str,
    message: str,
    state: MessageMemory,
    config: dict[str, Any],
    ignore_cooldown: bool = False,
) -> Decision:
    auto = config["auto_reply"]
    contact = contact.strip()
    normalized_contact = normalize_contact_name(contact)
    message = message.strip()
    if not auto.get("enabled", True):
        return Decision(False, "auto_reply_disabled")
    if not contact:
        return Decision(False, "empty_contact")
    if not message:
        return Decision(False, "empty_message")
    if is_wechat_system_notice(message):
        return Decision(False, "wechat_system_notice")
    allowed_contacts = set(auto.get("allowed_contacts") or [])
    normalized_allowed_contacts = {normalize_contact_name(item) for item in allowed_contacts}
    if normalized_allowed_contacts and normalized_contact not in normalized_allowed_contacts:
        return Decision(False, "contact_not_allowed")
    blocked_contacts = set(auto.get("blocked_contacts") or [])
    normalized_blocked_contacts = {normalize_contact_name(item) for item in blocked_contacts}
    if normalized_contact in normalized_blocked_contacts:
        return Decision(False, "contact_blocked")
    blocked = contains_blocked_keyword(message, auto.get("blocked_keywords") or [])
    if blocked:
        return Decision(False, f"blocked_keyword:{blocked}")
    cooldown = int(auto.get("contact_cooldown_seconds", 300))
    if not (ignore_cooldown or config.get("run", {}).get("ignore_cooldown", False)) and state.is_in_cooldown(contact, cooldown):
        return Decision(False, "contact_in_cooldown")
    if state.count_recent_replies(3600) >= int(auto.get("max_replies_per_hour", 30)):
        return Decision(False, "hourly_reply_limit_reached")
    message_id = message_fingerprint(contact, message)
    if auto.get("message_dedup_enabled", True) and state.is_processed(message_id):
        return Decision(False, "message_already_processed", message_id)
    return Decision(True, "ok", message_id)


def generate_reply(contact: str, message: str, config: dict[str, Any]) -> str:
    return str(config["auto_reply"].get("default_reply", "收到"))
