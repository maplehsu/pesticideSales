from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ReplyLogger:
    def __init__(self, path: str | Path = "logs/replies.log"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_decision(self, chat_name: str, user_message: str, decision: dict[str, Any]) -> None:
        record = {
            "time": datetime.now(timezone.utc).isoformat(),
            "chat_name": chat_name,
            "user_message": user_message,
            "agent_reply": decision.get("reply_text", ""),
            "intent": decision.get("intent", ""),
            "confidence": decision.get("confidence", 0),
            "should_reply": decision.get("should_reply", False),
            "need_human": decision.get("need_human", False),
            "knowledge_used": decision.get("knowledge_used", []),
            "reason": decision.get("reason", ""),
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
