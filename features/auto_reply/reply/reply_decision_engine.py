from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.memory import MessageMemory
from core.types import Decision
from features.auto_reply.knowledge.knowledge_retriever import KnowledgeRetriever
from features.auto_reply.logs.reply_logger import ReplyLogger
from features.auto_reply.memory.conversation_memory import ConversationMemoryStore
from features.auto_reply.memory.memory_updater import MemoryUpdater
from features.auto_reply.reply.intent_classifier import IntentClassifier
from features.auto_reply.reply.reply_context_builder import ReplyContextBuilder
from features.auto_reply.reply.reply_generator import ReplyGenerator
from features.auto_reply.reply.reply_safety_checker import ReplySafetyChecker
from features.auto_reply.reply_engine import should_reply


@dataclass
class ReplyDecision:
    should_reply: bool
    reply_text: str
    need_human: bool
    intent: str
    confidence: float
    knowledge_used: list[str]
    reason: str
    message_id: str | None = None
    chat_id: str = ""
    chat_name: str = ""
    user_message: str = ""
    context: dict[str, Any] | None = None
    memory: dict[str, Any] | None = None

    def to_llm_json(self) -> dict[str, Any]:
        return {
            "should_reply": self.should_reply,
            "reply_text": self.reply_text,
            "need_human": self.need_human,
            "intent": self.intent,
            "confidence": self.confidence,
            "knowledge_used": self.knowledge_used,
            "reason": self.reason,
        }


class ReplyDecisionEngine:
    def __init__(
        self,
        config: dict[str, Any],
        message_memory: MessageMemory | None = None,
        memory_store: ConversationMemoryStore | None = None,
        retriever: KnowledgeRetriever | None = None,
        reply_logger: ReplyLogger | None = None,
    ):
        self.config = config
        smart = config.get("smart_reply", {})
        self.message_memory = message_memory or MessageMemory()
        self.memory_store = memory_store or ConversationMemoryStore(Path(smart.get("memory_dir", "data/memory")))
        self.retriever = retriever or KnowledgeRetriever(
            smart.get("knowledge_dir", "data/knowledge"),
            top_k=int(smart.get("knowledge_top_k", 5)),
            min_score=float(smart.get("knowledge_min_score", 0.18)),
        )
        auto = config.get("auto_reply", {})
        self.classifier = IntentClassifier(auto.get("blocked_keywords", []))
        self.context_builder = ReplyContextBuilder(self.retriever)
        self.generator = ReplyGenerator(
            min_confidence=float(smart.get("intent_min_confidence", 0.65)),
            max_reply_chars=int(smart.get("max_reply_chars", 150)),
        )
        self.safety_checker = ReplySafetyChecker(max_reply_chars=int(smart.get("max_reply_chars", 150)))
        self.memory_updater = MemoryUpdater()
        self.reply_logger = reply_logger or ReplyLogger(smart.get("reply_log", "logs/replies.log"))

    def decide(
        self,
        chat_name: str,
        latest_message: str,
        recent_messages: list[str] | None = None,
        chat_id: str | None = None,
    ) -> ReplyDecision:
        recent_messages = recent_messages or []
        gate = should_reply(chat_name, latest_message, self.message_memory, self.config)
        if not gate.should_reply:
            return self._blocked(chat_name, latest_message, gate)

        memory = self.memory_store.load(chat_id, chat_name)
        context = self.context_builder.build(latest_message, recent_messages, memory)
        intent = self.classifier.classify(latest_message, recent_messages)
        generated = self.generator.generate(context, intent).to_dict()
        safety = self.safety_checker.check(generated, context)
        if not safety.ok:
            generated.update({"should_reply": False, "reply_text": "", "need_human": True, "reason": safety.reason})

        decision = ReplyDecision(
            should_reply=bool(generated.get("should_reply")),
            reply_text=str(generated.get("reply_text") or ""),
            need_human=bool(generated.get("need_human")),
            intent=str(generated.get("intent") or intent.intent),
            confidence=float(generated.get("confidence") or intent.confidence),
            knowledge_used=list(generated.get("knowledge_used") or []),
            reason=str(generated.get("reason") or "ok"),
            message_id=gate.message_id,
            chat_id=str(memory.get("chat_id", "")),
            chat_name=chat_name,
            user_message=latest_message,
            context=context,
            memory=memory,
        )
        self.reply_logger.log_decision(chat_name, latest_message, decision.to_llm_json())
        return decision

    def after_sent(self, decision: ReplyDecision) -> None:
        if not decision.message_id or not decision.memory:
            return
        self.message_memory.mark_processed(decision.message_id, decision.chat_name, decision.user_message, "sent")
        self.message_memory.update_cooldown(decision.chat_name)
        updated = self.memory_updater.update_after_reply(
            decision.memory,
            decision.user_message,
            decision.reply_text,
            decision.intent,
            decision.knowledge_used,
        )
        self.memory_store.save(updated)

    def _blocked(self, chat_name: str, latest_message: str, gate: Decision) -> ReplyDecision:
        need_human = gate.reason.startswith("blocked_keyword:")
        return ReplyDecision(
            should_reply=False,
            reply_text="",
            need_human=need_human,
            intent="need_human" if need_human else "",
            confidence=0.0,
            knowledge_used=[],
            reason=gate.reason,
            message_id=gate.message_id,
            chat_name=chat_name,
            user_message=latest_message,
        )
