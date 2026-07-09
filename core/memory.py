from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def atomic_write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, target)


def load_json(path: str | Path, default: Any) -> Any:
    target = Path(path)
    if not target.exists():
        return default
    try:
        with target.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return default


def normalize_message_for_fingerprint(message: str) -> str:
    return "".join(str(message or "").split())


def message_fingerprint(contact: str, message: str) -> str:
    raw = f"{''.join(str(contact or '').split())}\0{normalize_message_for_fingerprint(message)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class MessageMemory:
    def __init__(
        self,
        processed_path: str | Path = "data/processed_messages.json",
        cooldown_path: str | Path = "data/contact_cooldown.json",
    ):
        self.processed_path = Path(processed_path)
        self.cooldown_path = Path(cooldown_path)
        self.processed: dict[str, Any] = load_json(self.processed_path, {})
        self.cooldowns: dict[str, str] = load_json(self.cooldown_path, {})

    def is_processed(self, message_id: str) -> bool:
        return message_id in self.processed

    def mark_processed(self, message_id: str, contact: str, message: str, result: str) -> None:
        self.processed[message_id] = {
            "contact": contact,
            "message": normalize_message_for_fingerprint(message),
            "result": result,
            "processed_at": utc_now().isoformat(),
        }
        atomic_write_json(self.processed_path, self.processed)

    def is_in_cooldown(self, contact: str, cooldown_seconds: int) -> bool:
        last = parse_ts(self.cooldowns.get(contact))
        if last is None:
            return False
        return utc_now() - last < timedelta(seconds=cooldown_seconds)

    def update_cooldown(self, contact: str) -> None:
        self.cooldowns[contact] = utc_now().isoformat()
        atomic_write_json(self.cooldown_path, self.cooldowns)

    def count_recent_replies(self, seconds: int) -> int:
        cutoff = utc_now() - timedelta(seconds=seconds)
        count = 0
        for item in self.processed.values():
            if item.get("result") != "sent":
                continue
            ts = parse_ts(item.get("processed_at"))
            if ts and ts >= cutoff:
                count += 1
        return count
