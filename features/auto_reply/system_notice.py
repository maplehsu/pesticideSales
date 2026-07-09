from __future__ import annotations

import re


WECHAT_SYSTEM_NOTICE_PATTERNS = (
    re.compile(r"你\s*撤回\s*了?\s*一?条\s*消息"),
    re.compile(r"对方\s*撤回\s*了?\s*一?条\s*消息"),
    re.compile(r".+撤回\s*了?\s*一?条\s*消息"),
)


def is_wechat_system_notice(text: str) -> bool:
    compact = re.sub(r"\s+", "", text or "")
    return any(pattern.search(compact) for pattern in WECHAT_SYSTEM_NOTICE_PATTERNS)
