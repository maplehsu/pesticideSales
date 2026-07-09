from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


FORBIDDEN_REPLY_PHRASES = ("根据知识库", "作为AI", "作为 AI", "模型", "知识库显示")
CLAIM_PATTERNS = (
    re.compile(r"\d+(?:\.\d+)?\s*元"),
    re.compile(r"\d+(?:\.\d+)?\s*(?:倍液|倍|毫升|ml|克|g|斤|公斤|天)"),
)


@dataclass(frozen=True)
class SafetyResult:
    ok: bool
    reason: str = ""


class ReplySafetyChecker:
    def __init__(self, max_reply_chars: int = 150):
        self.max_reply_chars = max_reply_chars

    def check(self, decision: dict[str, Any], context: dict[str, Any]) -> SafetyResult:
        if not decision.get("should_reply"):
            return SafetyResult(True)
        if decision.get("need_human"):
            return SafetyResult(False, "need_human")
        reply = str(decision.get("reply_text") or "").strip()
        if not reply:
            return SafetyResult(False, "empty_reply")
        if len(reply) > self.max_reply_chars:
            return SafetyResult(False, "reply_too_long")
        if any(phrase in reply for phrase in FORBIDDEN_REPLY_PHRASES):
            return SafetyResult(False, "forbidden_phrase")
        if re.search(r"保证|包治|一次打好|绝对", reply):
            return SafetyResult(False, "absolute_claim")
        knowledge_text = self._knowledge_text(context)
        for pattern in CLAIM_PATTERNS:
            for match in pattern.findall(reply):
                if match and match not in knowledge_text and "标签说明" not in reply:
                    return SafetyResult(False, f"unsupported_claim:{match}")
        return SafetyResult(True)

    def _knowledge_text(self, context: dict[str, Any]) -> str:
        results = context.get("knowledge_context", {}).get("results", [])
        return "\n".join(str(item.get("content", "")) for item in results)
