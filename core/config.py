from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "run": {"mode": "reply", "dry_run": False},
    "app": {"debug": True, "stop_key": "esc"},
    "wechat": {
        "app_name": "WeChat",
        "poll_interval_seconds": 2,
        "window": {"fixed_enabled": True, "x": 0, "y": 33, "width": 1512, "height": 861, "min_width": 900, "min_height": 700},
    },
    "chat_list": {
        "auto_locate_enabled": True,
        "filtered_unread_contacts": ["腾讯新闻", "文件传输助手"],
        "fallback_region": {"x_ratio": 0.04, "y_ratio": 0.0, "width_ratio": 0.177, "height_ratio": 1.0},
        "auto": {"right_extra_ratio": 0.01},
        "geometry": {
            "top_margin_ratio": 0.052,
            "bottom_margin_ratio": 0.04,
            "avatar_left_ratio": 0.13,
            "avatar_right_ratio": 0.23,
            "text_left_ratio": 0.21,
            "text_right_padding_ratio": 0.025,
            "row_height_ratio": 0.088,
            "red_dot_min_size_ratio": 0.009,
            "red_dot_max_size_ratio": 0.035,
        },
    },
    "wechat_ui": {"unread_dot_to_row_center_offset_ratio": 0.03, "row_click_x_ratio": 0.45},
    "current_chat": {
        "check_enabled": True,
        "contact_min_confidence": 0.6,
        "selected_contact_soft_min_confidence": 0.4,
        "max_contact_name_chars": 24,
        "selected_contact_x_ratio": 0.165,
        "selected_contact_width_ratio": 0.4,
        "selected_contact_y_ratio": 0.16,
        "selected_contact_height_ratio": 0.36,
        "title_x_ratio": 0.35,
        "title_content_x_ratio": 0.015,
        "title_y_ratio": 0.012,
        "title_width_ratio": 0.34,
        "title_content_width_ratio": 0.34,
        "title_height_ratio": 0.038,
        "incoming_x_ratio": 0.37,
        "incoming_content_x_ratio": 0.015,
        "incoming_y_ratio": 0.70,
        "incoming_width_ratio": 0.18,
        "incoming_content_width_ratio": 0.34,
        "incoming_height_ratio": 0.18,
        "incoming_bubble_x_ratio": 0.01,
        "incoming_bubble_right_ratio": 0.71,
        "incoming_bubble_search_y_ratio": 0.08,
        "incoming_bubble_search_bottom_ratio": 0.9,
        "more_info_button_width_ratio": 0.032,
        "more_info_button_height_ratio": 0.035,
        "more_info_button_right_margin_ratio": 0.006,
        "more_info_button_y_ratio": 0.018,
        "more_info_panel_top_ratio": 0.10,
        "input_click_x_ratio": 0.56,
        "input_click_y_ratio": 0.94,
        "ignore_cooldown": True,
        "repeat_guard_seconds": 120,
    },
    "debug": {"save_detection_debug_images": True},
    "ocr": {"min_confidence": 0.7, "provider": "tesseract"},
    "detector": {"red_dot_min_confidence": 0.65},
    "safety": {"min_window_visible_ratio": 0.95},
    "screenshot": {
        "save_all_key_steps": True,
        "save_on_skip": True,
        "save_on_error": True,
        "retention_days": 0.0416667,
        "directory": "logs/screenshots",
    },
    "logging": {"action_log": "logs/actions.log", "console": True},
    "auto_reply": {
        "enabled": True,
        "skip_group_chats": True,
        "reply_mode": "codex_cli_skill",
        "default_reply": "收到",
        "allowed_contacts": [],
        "blocked_contacts": ["腾讯新闻", "文件传输助手"],
        "require_private_chat_confidence": 0.8,
        "max_replies_per_hour": 30,
        "response_wait_seconds": 10,
        "max_consecutive_replies_per_chat": 3,
        "blocked_keywords": ["验证码", "密码", "转账", "收款", "退款", "银行卡", "支付宝", "微信支付"],
        "contact_cooldown_seconds": 300,
        "message_dedup_enabled": True,
    },
    "smart_reply": {
        "enabled": True,
        "knowledge_dir": "data/knowledge",
        "knowledge_top_k": 5,
        "knowledge_min_score": 0.18,
        "memory_dir": "data/memory",
        "reply_log": "logs/replies.log",
        "intent_min_confidence": 0.65,
        "max_reply_chars": 150,
    },
    "skill_reply": {
        "skill_path": "skills/product-sales-skill.md",
        "knowledge_dir": "data/knowledge",
        "use_knowledge": False,
        "max_reply_chars": 150,
        "fallback_reply": "这个我需要帮你确认一下，你方便留个电话或微信吗？",
        "require_knowledge": False,
    },
    "codex_cli": {
        "command": "/Applications/Codex.app/Contents/Resources/codex",
        "timeout_seconds": 30,
        "sandbox": "read-only",
        "ephemeral": True,
        "skip_git_repo_check": True,
    },
    "group_friend_adder": {
        "enabled": False,
        "group_name_prefixes": ["自动加好友"],
        "start_from_row": 2,
        "request_message": "你好朋友跟你打听点事",
        "daily_limit": 20,
        "random_delay_seconds": {"min": 60, "max": 180},
        "require_manual_confirm_before_send": True,
        "max_retry_per_member": 2,
        "skip_keywords": ["群主", "管理员", "企业微信"],
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.exists():
        return deepcopy(DEFAULT_CONFIG)
    with config_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh) or {}
    if not isinstance(loaded, dict):
        raise ValueError("config.yaml must contain a mapping at the top level")
    return deep_merge(DEFAULT_CONFIG, loaded)
