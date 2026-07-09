from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


SUPPORTED_SUFFIXES = {".json", ".md", ".txt", ".yaml", ".yml"}


@dataclass(frozen=True)
class KnowledgeItem:
    id: str
    title: str
    content: str
    source: str


def build_search_query(latest_message: str, recent_messages: list[str], memory_summary: dict[str, Any] | str) -> str:
    if isinstance(memory_summary, dict):
        summary = str(memory_summary.get("summary", ""))
    else:
        summary = str(memory_summary or "")
    parts = [latest_message, *recent_messages[-5:], summary]
    return " ".join(part.strip() for part in parts if part and part.strip())


def tokenize(text: str) -> set[str]:
    lower = text.lower()
    latin = set(re.findall(r"[a-z0-9]+", lower))
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    grams = {"".join(chinese[i : i + 2]) for i in range(max(0, len(chinese) - 1))}
    return {token for token in [*latin, *grams, *chinese] if token.strip()}


class KnowledgeRetriever:
    def __init__(self, base_dir: str | Path = "data/knowledge", top_k: int = 5, min_score: float = 0.18):
        self.base_dir = Path(base_dir)
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        latest_message: str,
        recent_messages: list[str] | None = None,
        memory_summary: dict[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        recent_messages = recent_messages or []
        query = build_search_query(latest_message, recent_messages, memory_summary or {})
        query_tokens = tokenize(query)
        items = self._load_items()
        scored: list[dict[str, Any]] = []
        for item in items:
            score = self._score(query_tokens, item)
            if score >= self.min_score:
                scored.append(
                    {
                        "id": item.id,
                        "title": item.title,
                        "score": round(score, 4),
                        "content": item.content,
                        "source": item.source,
                    }
                )
        scored.sort(key=lambda row: row["score"], reverse=True)
        results = scored[: self.top_k]
        return {"query": query, "results": results, "knowledge_not_found": not results}

    def _load_items(self) -> list[KnowledgeItem]:
        if not self.base_dir.exists():
            return []
        items: list[KnowledgeItem] = []
        for path in sorted(self.base_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
                items.extend(self._items_from_file(path))
        return items

    def _items_from_file(self, path: Path) -> list[KnowledgeItem]:
        try:
            if path.suffix.lower() == ".json":
                with path.open("r", encoding="utf-8") as fh:
                    data = json.load(fh)
                return self._items_from_json(data, path)
            if path.suffix.lower() in {".yaml", ".yml"}:
                with path.open("r", encoding="utf-8") as fh:
                    data = yaml.safe_load(fh) or {}
                return self._items_from_json(data, path)
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError):
            return []
        return self._items_from_text(text, path)

    def _items_from_json(self, data: Any, path: Path) -> list[KnowledgeItem]:
        records = data if isinstance(data, list) else data.get("items", []) if isinstance(data, dict) else []
        if isinstance(data, dict) and not records and data.get("content"):
            records = [data]
        items: list[KnowledgeItem] = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                continue
            content = str(record.get("content") or record.get("text") or "").strip()
            if not content:
                continue
            item_id = str(record.get("id") or f"{path.stem}_{index}")
            title = str(record.get("title") or record.get("name") or path.stem)
            items.append(KnowledgeItem(item_id, title, content, str(path)))
        return items

    def _items_from_text(self, text: str, path: Path) -> list[KnowledgeItem]:
        chunks: list[KnowledgeItem] = []
        current_title = path.stem
        buffer: list[str] = []
        index = 0
        for line in text.splitlines():
            heading = re.match(r"^#{1,3}\s+(.+)$", line.strip())
            if heading and buffer:
                chunks.append(self._text_item(path, index, current_title, "\n".join(buffer)))
                index += 1
                buffer = []
            if heading:
                current_title = heading.group(1).strip()
            else:
                buffer.append(line)
        if buffer:
            chunks.append(self._text_item(path, index, current_title, "\n".join(buffer)))
        return [item for item in chunks if item.content.strip()]

    def _text_item(self, path: Path, index: int, title: str, content: str) -> KnowledgeItem:
        return KnowledgeItem(f"{path.stem}_{index}", title, content.strip(), str(path))

    def _score(self, query_tokens: set[str], item: KnowledgeItem) -> float:
        if not query_tokens:
            return 0.0
        title_tokens = tokenize(item.title)
        content_tokens = tokenize(item.content)
        overlap = query_tokens & content_tokens
        title_overlap = query_tokens & title_tokens
        if not overlap and not title_overlap:
            return 0.0
        weighted = len(overlap) + len(title_overlap) * 1.5
        normalizer = math.sqrt(len(query_tokens)) * math.sqrt(max(1, len(content_tokens | title_tokens)))
        return min(1.0, weighted / normalizer)
