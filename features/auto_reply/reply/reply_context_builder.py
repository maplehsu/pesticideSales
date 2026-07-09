from __future__ import annotations

from typing import Any

from features.auto_reply.knowledge.knowledge_retriever import KnowledgeRetriever


class ReplyContextBuilder:
    def __init__(self, retriever: KnowledgeRetriever):
        self.retriever = retriever

    def build(
        self,
        latest_message: str,
        recent_messages: list[str],
        memory: dict[str, Any],
    ) -> dict[str, Any]:
        memory_summary = memory.get("memory_summary", {})
        knowledge_context = self.retriever.retrieve(latest_message, recent_messages, memory_summary)
        return {
            "latest_message": latest_message,
            "recent_messages": recent_messages,
            "memory_summary": memory_summary,
            "user_profile": memory.get("user_profile", {}),
            "conversation_state": memory.get("conversation_state", {}),
            "last_agent_reply": memory.get("last_agent_reply", {}),
            "knowledge_context": knowledge_context,
        }
