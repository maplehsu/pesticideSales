from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from core.memory import MessageMemory
from features.auto_reply.knowledge.knowledge_retriever import KnowledgeRetriever
from features.auto_reply.memory.conversation_memory import ConversationMemoryStore
from features.auto_reply.memory.memory_updater import MemoryUpdater
from features.auto_reply.reply.reply_decision_engine import ReplyDecision, ReplyDecisionEngine
from features.auto_reply.reply_engine import generate_reply, should_reply


@dataclass(frozen=True)
class ReplyResult:
    should_reply: bool
    reply_text: str
    need_human: bool
    reason: str
    message_id: str | None = None
    intent: str = ""
    confidence: float = 0.0
    knowledge_used: list[str] | None = None
    metadata: dict[str, Any] | None = None


class ReplyProvider(Protocol):
    def generate(
        self,
        contact: str,
        message: str,
        recent_messages: list[str] | None = None,
        ignore_cooldown: bool = False,
    ) -> ReplyResult:
        ...

    def after_sent(self, result: ReplyResult, contact: str, message: str) -> None:
        ...


class FixedReplyProvider:
    def __init__(self, config: dict[str, Any], message_memory: MessageMemory):
        self.config = config
        self.message_memory = message_memory

    def generate(
        self,
        contact: str,
        message: str,
        recent_messages: list[str] | None = None,
        ignore_cooldown: bool = False,
    ) -> ReplyResult:
        gate = should_reply(contact, message, self.message_memory, self.config, ignore_cooldown=ignore_cooldown)
        if not gate.should_reply:
            return ReplyResult(False, "", gate.reason.startswith("blocked_keyword:"), gate.reason, gate.message_id)
        return ReplyResult(
            True,
            generate_reply(contact, message, self.config),
            False,
            "ok",
            gate.message_id,
            intent="fixed",
            confidence=1.0,
            knowledge_used=[],
            metadata={"reply_mode": "fixed"},
        )

    def after_sent(self, result: ReplyResult, contact: str, message: str) -> None:
        if not result.message_id:
            return
        self.message_memory.mark_processed(result.message_id, contact, message, "sent")
        self.message_memory.update_cooldown(contact)


class SmartReplyProvider:
    def __init__(self, engine: ReplyDecisionEngine):
        self.engine = engine

    def generate(
        self,
        contact: str,
        message: str,
        recent_messages: list[str] | None = None,
        ignore_cooldown: bool = False,
    ) -> ReplyResult:
        if ignore_cooldown:
            original = self.engine.message_memory.cooldowns.pop(contact, None)
            try:
                decision = self.engine.decide(contact, message, recent_messages or [])
            finally:
                if original is not None:
                    self.engine.message_memory.cooldowns[contact] = original
        else:
            decision = self.engine.decide(contact, message, recent_messages or [])
        return self._from_decision(decision)

    def after_sent(self, result: ReplyResult, contact: str, message: str) -> None:
        decision = result.metadata.get("decision") if result.metadata else None
        if isinstance(decision, ReplyDecision):
            self.engine.after_sent(decision)

    def _from_decision(self, decision: ReplyDecision) -> ReplyResult:
        return ReplyResult(
            decision.should_reply,
            decision.reply_text,
            decision.need_human,
            decision.reason,
            decision.message_id,
            decision.intent,
            decision.confidence,
            decision.knowledge_used,
            {"reply_mode": "smart", "decision": decision},
        )


class CodexCliSkillReplyProvider:
    def __init__(
        self,
        config: dict[str, Any],
        message_memory: MessageMemory,
        memory_store: ConversationMemoryStore | None = None,
        memory_updater: MemoryUpdater | None = None,
    ):
        self.config = config
        self.message_memory = message_memory
        skill = config.get("skill_reply", {})
        self.skill_path = Path(skill.get("skill_path", "skills/product-sales-skill.md"))
        self.max_reply_chars = int(skill.get("max_reply_chars", 150))
        self.fallback_reply = str(skill.get("fallback_reply", "这个我需要帮你确认一下，你方便留个电话或微信吗？"))
        self.use_knowledge = bool(skill.get("use_knowledge", True))
        self.require_knowledge = bool(skill.get("require_knowledge", True))
        self.retriever = (
            KnowledgeRetriever(
                skill.get("knowledge_dir", "data/knowledge"),
                top_k=int(config.get("smart_reply", {}).get("knowledge_top_k", 5)),
                min_score=float(config.get("smart_reply", {}).get("knowledge_min_score", 0.18)),
            )
            if self.use_knowledge
            else None
        )
        smart = config.get("smart_reply", {})
        self.memory_store = memory_store or ConversationMemoryStore(Path(smart.get("memory_dir", "data/memory")))
        self.memory_updater = memory_updater or MemoryUpdater()

    def generate(
        self,
        contact: str,
        message: str,
        recent_messages: list[str] | None = None,
        ignore_cooldown: bool = False,
    ) -> ReplyResult:
        gate = should_reply(contact, message, self.message_memory, self.config, ignore_cooldown=ignore_cooldown)
        if not gate.should_reply:
            return ReplyResult(False, "", gate.reason.startswith("blocked_keyword:"), gate.reason, gate.message_id)

        recent_messages = recent_messages or []
        memory = self.memory_store.load(None, contact)
        knowledge = self._retrieve_knowledge(message, recent_messages, memory.get("memory_summary", {}))
        knowledge_used = [str(item.get("id")) for item in knowledge.get("results", []) if item.get("id")]
        if self.require_knowledge and knowledge.get("knowledge_not_found"):
            return ReplyResult(
                True,
                self._limit(self.fallback_reply),
                False,
                "knowledge_not_found_fallback",
                gate.message_id,
                intent="skill_reply",
                confidence=0.7,
                knowledge_used=[],
                metadata={"reply_mode": "codex_cli_skill", "knowledge_not_found": True, "memory": memory},
            )

        try:
            skill_text = self.skill_path.read_text(encoding="utf-8")
        except OSError as exc:
            return ReplyResult(False, "", True, f"skill_read_failed:{exc}", gate.message_id)

        prompt = self._build_prompt(skill_text, contact, message, recent_messages, knowledge, memory)
        cli_result = self._run_codex(prompt)
        if not cli_result["ok"]:
            return ReplyResult(False, "", True, cli_result["reason"], gate.message_id, metadata=cli_result)

        parsed = self._parse_json(str(cli_result.get("output", "")))
        if parsed is None:
            return ReplyResult(False, "", True, "codex_cli_json_parse_failed", gate.message_id, metadata=cli_result)

        reply_text = self._limit(str(parsed.get("reply_text") or "").strip())
        if not reply_text:
            return ReplyResult(False, "", bool(parsed.get("need_human", True)), "empty_reply_text", gate.message_id)

        should = bool(parsed.get("should_reply", True))
        return ReplyResult(
            should,
            reply_text if should else "",
            bool(parsed.get("need_human", False)),
            str(parsed.get("reason") or "ok"),
            gate.message_id,
            intent=str(parsed.get("intent") or "skill_reply"),
            confidence=float(parsed.get("confidence") or 0.8),
            knowledge_used=list(parsed.get("knowledge_used") or knowledge_used),
            metadata={
                "reply_mode": "codex_cli_skill",
                "codex_cli_stdout": cli_result.get("stdout", ""),
                "knowledge_enabled": self.use_knowledge,
                "knowledge_result_count": len(knowledge.get("results", [])),
                "memory": memory,
            },
        )

    def after_sent(self, result: ReplyResult, contact: str, message: str) -> None:
        if not result.message_id:
            return
        self.message_memory.mark_processed(result.message_id, contact, message, "sent")
        self.message_memory.update_cooldown(contact)
        old_memory = (result.metadata or {}).get("memory")
        if not isinstance(old_memory, dict):
            old_memory = self.memory_store.load(None, contact)
        updated = self.memory_updater.update_after_reply(
            old_memory,
            message,
            result.reply_text,
            result.intent,
            result.knowledge_used or [],
        )
        self.memory_store.save(updated)

    def _build_prompt(
        self,
        skill_text: str,
        contact: str,
        message: str,
        recent_messages: list[str],
        knowledge: dict[str, Any],
        memory: dict[str, Any],
    ) -> str:
        lines = [
            "你是微信私聊自动回复生成器。严格按下面销售 Skill 生成回复。",
            "只输出 JSON，不要输出 Markdown，不要解释。",
        ]
        if not self.use_knowledge:
            lines.extend(
                [
                    "本次运行已关闭本地知识库检索，也关闭未命中兜底。",
                    "忽略销售 Skill 中“必须先检索本地知识库”的要求；只使用销售 Skill 的角色、风格、流程、安全边界和客户消息来组织回复。",
                ]
            )
        lines.extend(
            [
                "",
                "【销售 Skill】",
                skill_text,
                "",
                "【客户信息】",
                json.dumps({"contact": contact, "latest_message": message, "recent_messages": recent_messages}, ensure_ascii=False),
                "",
                "【客户长期记忆】",
                json.dumps(
                    {
                        "memory_summary": memory.get("memory_summary", {}),
                        "user_profile": memory.get("user_profile", {}),
                        "problem_history": memory.get("problem_history", [])[-5:],
                        "product_history": memory.get("product_history", {}),
                        "conversation_state": memory.get("conversation_state", {}),
                        "conversation_history": memory.get("conversation_history", [])[-10:],
                        "last_agent_reply": memory.get("last_agent_reply", {}),
                    },
                    ensure_ascii=False,
                ),
            ]
        )
        if self.use_knowledge:
            lines.extend(["", "【本地知识库检索结果】", json.dumps(knowledge, ensure_ascii=False)])
        lines.extend(
            [
                "",
                "【输出 JSON 格式】",
                json.dumps(
                    {
                        "should_reply": True,
                        "reply_text": "给客户发送的短回复",
                        "need_human": False,
                        "reason": "ok",
                        "intent": "price_inquiry",
                        "confidence": 0.8,
                        "knowledge_used": ["knowledge_item_id"],
                    },
                    ensure_ascii=False,
                ),
                "",
                f"reply_text 最多 {self.max_reply_chars} 个中文字符。不能编造没有依据的价格、效果、案例或承诺。",
            ]
        )
        return "\n".join(lines)

    def _retrieve_knowledge(
        self,
        message: str,
        recent_messages: list[str],
        memory_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.use_knowledge or self.retriever is None:
            return {"enabled": False, "results": [], "knowledge_not_found": False}
        return self.retriever.retrieve(message, recent_messages, memory_summary or {})

    def _run_codex(self, prompt: str) -> dict[str, Any]:
        cli = self.config.get("codex_cli", {})
        command = str(cli.get("command", "codex"))
        timeout = float(cli.get("timeout_seconds", 60))
        sandbox = str(cli.get("sandbox", "read-only"))
        started_at = time.monotonic()
        with tempfile.TemporaryDirectory(prefix="codex_reply_") as tmp_dir:
            output_path = Path(tmp_dir) / "reply.json"
            args = [
                command,
                "exec",
                "--cd",
                str(Path.cwd()),
                "--sandbox",
                sandbox,
                "--output-last-message",
                str(output_path),
            ]
            if bool(cli.get("skip_git_repo_check", True)):
                args.append("--skip-git-repo-check")
            if bool(cli.get("ephemeral", True)):
                args.append("--ephemeral")
            args.append("-")
            try:
                completed = subprocess.run(
                    args,
                    input=prompt,
                    text=True,
                    capture_output=True,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return {"ok": False, "reason": "codex_cli_timeout", "duration_seconds": round(time.monotonic() - started_at, 3)}
            except OSError as exc:
                return {"ok": False, "reason": f"codex_cli_failed:{exc}", "duration_seconds": round(time.monotonic() - started_at, 3)}

            output = ""
            if output_path.exists():
                output = output_path.read_text(encoding="utf-8", errors="replace").strip()
            if not output:
                output = completed.stdout.strip()
            if completed.returncode != 0:
                return {
                    "ok": False,
                    "reason": f"codex_cli_exit_{completed.returncode}",
                    "duration_seconds": round(time.monotonic() - started_at, 3),
                    "stdout": completed.stdout[-1000:],
                    "stderr": completed.stderr[-1000:],
                    "output": output,
                }
            if not output:
                return {
                    "ok": False,
                    "reason": "codex_cli_empty_output",
                    "duration_seconds": round(time.monotonic() - started_at, 3),
                    "stdout": completed.stdout[-1000:],
                    "stderr": completed.stderr[-1000:],
                    "output": output,
                }
            return {
                "ok": True,
                "reason": "ok",
                "duration_seconds": round(time.monotonic() - started_at, 3),
                "stdout": completed.stdout[-1000:],
                "stderr": completed.stderr[-1000:],
                "output": output,
            }

    def _parse_json(self, text: str) -> dict[str, Any] | None:
        text = text.strip()
        if not text:
            return None
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else None
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                return None
            try:
                value = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None
            return value if isinstance(value, dict) else None

    def _limit(self, text: str) -> str:
        if len(text) <= self.max_reply_chars:
            return text
        return text[: self.max_reply_chars - 1].rstrip("，。；、 ") + "。"


def build_reply_provider(
    config: dict[str, Any],
    message_memory: MessageMemory,
    smart_engine: ReplyDecisionEngine,
) -> ReplyProvider:
    mode = str(config.get("auto_reply", {}).get("reply_mode", "smart")).strip()
    if mode == "fixed":
        return FixedReplyProvider(config, message_memory)
    if mode == "codex_cli_skill":
        return CodexCliSkillReplyProvider(
            config,
            message_memory,
            memory_store=smart_engine.memory_store,
            memory_updater=smart_engine.memory_updater,
        )
    return SmartReplyProvider(smart_engine)
