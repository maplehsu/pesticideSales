from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from features.auto_reply.reply.intent_classifier import IntentResult


FACTUAL_INTENTS = {"price_inquiry", "product_inquiry", "usage_inquiry", "after_sale", "logistics"}


@dataclass(frozen=True)
class GeneratedReply:
    should_reply: bool
    reply_text: str
    need_human: bool
    intent: str
    confidence: float
    knowledge_used: list[str]
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "should_reply": self.should_reply,
            "reply_text": self.reply_text,
            "need_human": self.need_human,
            "intent": self.intent,
            "confidence": self.confidence,
            "knowledge_used": self.knowledge_used,
            "reason": self.reason,
        }


class ReplyGenerator:
    def __init__(self, min_confidence: float = 0.65, max_reply_chars: int = 150):
        self.min_confidence = min_confidence
        self.max_reply_chars = max_reply_chars

    def generate(self, context: dict[str, Any], intent: IntentResult) -> GeneratedReply:
        knowledge = context.get("knowledge_context", {})
        results = knowledge.get("results", [])
        used = [str(item.get("id")) for item in results[:2] if item.get("id")]
        if intent.need_human:
            return GeneratedReply(False, "", True, intent.intent, intent.confidence, used, intent.reason)
        if intent.confidence < self.min_confidence:
            return GeneratedReply(True, "我有点没看明白，你说的是价格、用法，还是作物上的问题？", False, "unclear", intent.confidence, used)
        if intent.intent == "casual_chat":
            return self._casual_reply(results, intent)
        if intent.intent == "pest_diagnosis":
            return GeneratedReply(
                True,
                "这个先别急着定药。你发下作物、地区、生长期、面积和清楚照片，我帮你先看大概方向。",
                False,
                intent.intent,
                intent.confidence,
                used,
            )
        if intent.intent in FACTUAL_INTENTS and knowledge.get("knowledge_not_found"):
            return GeneratedReply(False, "", True, intent.intent, intent.confidence, used, "knowledge_not_found")
        if intent.intent == "price_inquiry":
            return self._price_reply(results, intent, context)
        if intent.intent == "usage_inquiry":
            return self._usage_reply(results, intent)
        if intent.intent == "logistics":
            return self._knowledge_reply(results, intent, "发货这块我看下记录再确认，先别急。")
        if intent.intent == "after_sale":
            return self._knowledge_reply(results, intent, "售后情况我先记下，你把订单和照片发我，我这边确认后处理。")
        if intent.intent == "product_inquiry":
            return self._product_reply(results, intent)
        return GeneratedReply(True, "你再说具体一点，我帮你看。", False, intent.intent, intent.confidence, used)

    def _price_reply(self, results: list[dict[str, Any]], intent: IntentResult, context: dict[str, Any]) -> GeneratedReply:
        first = results[0]
        price = self._extract_price(str(first.get("content", "")))
        if not price:
            return GeneratedReply(False, "", True, intent.intent, intent.confidence, [first.get("id", "")], "price_not_found")
        title = str(first.get("title") or "这个")
        prefix = "你说的是上次那个吧，" if context.get("last_agent_reply", {}).get("content") else ""
        text = f"{prefix}{title}是{price}。你大概多少亩？我帮你看下要几瓶，具体按标签说明用。"
        return self._done(text, intent, [str(first.get("id"))])

    def _usage_reply(self, results: list[dict[str, Any]], intent: IntentResult) -> GeneratedReply:
        first = results[0]
        content = self._shorten(str(first.get("content", "")), 92)
        text = f"{content} 具体还是按产品标签说明使用。"
        return self._done(text, intent, [str(first.get("id"))])

    def _product_reply(self, results: list[dict[str, Any]], intent: IntentResult) -> GeneratedReply:
        first = results[0]
        title = str(first.get("title") or "这个产品")
        text = f"可以先看{title}。你把作物、面积和现在的情况发我，我再帮你确认适不适合。"
        return self._done(text, intent, [str(first.get("id"))])

    def _casual_reply(self, results: list[dict[str, Any]], intent: IntentResult) -> GeneratedReply:
        if results:
            content = str(results[0].get("content") or "")
            if content:
                return self._done(content, intent, [str(results[0].get("id"))])
        return GeneratedReply(True, "在的，你这边想问哪个作物上的问题？", False, intent.intent, intent.confidence, [])

    def _knowledge_reply(self, results: list[dict[str, Any]], intent: IntentResult, fallback: str) -> GeneratedReply:
        if not results:
            return GeneratedReply(False, "", True, intent.intent, intent.confidence, [], "knowledge_not_found")
        content = self._shorten(str(results[0].get("content") or fallback), 110)
        return self._done(content, intent, [str(results[0].get("id"))])

    def _done(self, text: str, intent: IntentResult, used: list[str]) -> GeneratedReply:
        return GeneratedReply(True, self._shorten(text, self.max_reply_chars), False, intent.intent, intent.confidence, used)

    def _extract_price(self, content: str) -> str:
        match = re.search(r"(\d+(?:\.\d+)?\s*元\s*/?\s*(?:瓶|袋|盒|桶|套|件|斤|公斤)?)", content)
        if match:
            return match.group(1).replace(" ", "")
        match = re.search(r"(价格[:：]?\s*\d+(?:\.\d+)?\s*元)", content)
        return match.group(1).replace(" ", "") if match else ""

    def _shorten(self, text: str, limit: int) -> str:
        compact = re.sub(r"\s+", " ", text).strip()
        if len(compact) <= limit:
            return compact
        return compact[: limit - 1].rstrip("，。；、 ") + "。"
