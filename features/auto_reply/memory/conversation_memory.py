from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.memory import atomic_write_json, load_json


STAGES = {
    "new_customer",
    "diagnosing",
    "recommend_product",
    "price_discussion",
    "deal_pending",
    "purchased",
    "after_sale",
    "inactive",
}


def safe_chat_id(chat_id: str | None, chat_name: str) -> str:
    raw = (chat_id or chat_name or "unknown").strip() or "unknown"
    normalized = re.sub(r"\s+", "_", raw)
    return re.sub(r"[^0-9A-Za-z_\-\u4e00-\u9fff]", "_", normalized)[:80] or "unknown"


def default_memory(chat_id: str, chat_name: str) -> dict[str, Any]:
    return {
        "chat_id": chat_id,
        "chat_name": chat_name,
        "memory_summary": {"summary": "", "updated_at": ""},
        "user_profile": {
            "customer_type": "",
            "location": "",
            "crops": [],
            "purchase_behavior": {"main_concern": [], "price_sensitive": None, "decision_style": ""},
        },
        "problem_history": [],
        "product_history": {"asked": [], "purchased": []},
        "conversation_state": {
            "stage": "new_customer",
            "current_topic": "",
            "last_intent": "",
            "next_action": "",
            "need_follow_up": False,
        },
        "conversation_history": [],
        "last_agent_reply": {"content": "", "time": ""},
    }


@dataclass
class ConversationMemoryStore:
    base_dir: Path = Path("data/memory")

    def path_for(self, chat_id: str | None, chat_name: str) -> Path:
        return self.base_dir / f"{safe_chat_id(chat_id, chat_name)}.json"

    def load(self, chat_id: str | None, chat_name: str) -> dict[str, Any]:
        safe_id = safe_chat_id(chat_id, chat_name)
        data = load_json(self.path_for(safe_id, chat_name), default_memory(safe_id, chat_name))
        if not isinstance(data, dict):
            return default_memory(safe_id, chat_name)
        merged = default_memory(safe_id, chat_name)
        merged.update(data)
        merged["chat_id"] = str(data.get("chat_id") or safe_id)
        merged["chat_name"] = str(data.get("chat_name") or chat_name)
        if merged.get("conversation_state", {}).get("stage") not in STAGES:
            merged["conversation_state"]["stage"] = "new_customer"
        return merged

    def save(self, memory: dict[str, Any]) -> None:
        chat_id = safe_chat_id(str(memory.get("chat_id") or ""), str(memory.get("chat_name") or "unknown"))
        memory["chat_id"] = chat_id
        atomic_write_json(self.base_dir / f"{chat_id}.json", memory)
