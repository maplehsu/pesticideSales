from __future__ import annotations

from copy import deepcopy

from core.config import DEFAULT_CONFIG
from core.memory import MessageMemory
from features.auto_reply.memory.conversation_memory import ConversationMemoryStore
from features.auto_reply.reply.reply_provider import CodexCliSkillReplyProvider, FixedReplyProvider


def make_config(tmp_path):
    config = deepcopy(DEFAULT_CONFIG)
    config["auto_reply"]["contact_cooldown_seconds"] = 0
    config["skill_reply"]["skill_path"] = str(tmp_path / "product-sales-skill.md")
    config["skill_reply"]["knowledge_dir"] = str(tmp_path / "knowledge")
    config["smart_reply"]["memory_dir"] = str(tmp_path / "memory")
    config["skill_reply"]["use_knowledge"] = True
    config["skill_reply"]["require_knowledge"] = True
    config["smart_reply"]["knowledge_min_score"] = 0.0
    config["codex_cli"]["command"] = "codex"
    config["codex_cli"]["timeout_seconds"] = 5
    return config


def test_fixed_reply_provider_uses_default_reply(tmp_path):
    config = make_config(tmp_path)
    config["auto_reply"]["default_reply"] = "收到"
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    provider = FixedReplyProvider(config, memory)

    result = provider.generate("张三", "你好", [])

    assert result.should_reply
    assert result.reply_text == "收到"
    assert result.intent == "fixed"


def test_codex_cli_skill_provider_generates_from_cli_json(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    skill_path = tmp_path / "product-sales-skill.md"
    skill_path.write_text("只能使用知识库回答。", encoding="utf-8")
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "products.json").write_text(
        """
        [
          {
            "id": "product_rice_package",
            "title": "水稻套餐",
            "content": "价格：540元/套，一套约15亩。"
          }
        ]
        """,
        encoding="utf-8",
    )
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    memory_store = ConversationMemoryStore(tmp_path / "memory")
    saved_memory = memory_store.load(None, "张三")
    saved_memory["memory_summary"]["summary"] = "用户之前咨询过水稻套餐。"
    memory_store.save(saved_memory)
    provider = CodexCliSkillReplyProvider(config, memory, memory_store=memory_store)

    def fake_run(args, input, text, capture_output, timeout, check):
        assert "--skip-git-repo-check" in args
        assert "【客户长期记忆】" in input
        assert "用户之前咨询过水稻套餐" in input
        output_path = args[args.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(
                '{"should_reply": true, "reply_text": "这个是540元一套，一套大概15亩。", '
                '"need_human": false, "reason": "ok", "knowledge_used": ["product_rice_package"]}'
            )
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("features.auto_reply.reply.reply_provider.subprocess.run", fake_run)

    result = provider.generate("张三", "这个多少钱", [])

    assert result.should_reply
    assert "540元" in result.reply_text
    assert result.knowledge_used == ["product_rice_package"]
    assert result.metadata["reply_mode"] == "codex_cli_skill"
    assert result.metadata["memory"]["memory_summary"]["summary"] == "用户之前咨询过水稻套餐。"


def test_codex_cli_skill_provider_updates_memory_after_sent(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["skill_reply"]["use_knowledge"] = False
    config["skill_reply"]["require_knowledge"] = False
    (tmp_path / "product-sales-skill.md").write_text("只能使用知识库回答。", encoding="utf-8")
    (tmp_path / "knowledge").mkdir()
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    memory_store = ConversationMemoryStore(tmp_path / "memory")
    provider = CodexCliSkillReplyProvider(config, memory, memory_store=memory_store)

    def fake_run(args, input, text, capture_output, timeout, check):
        output_path = args[args.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(
                '{"should_reply": true, "reply_text": "先发下清楚照片，我帮你看是不是蓟马。", '
                '"need_human": false, "reason": "ok", "intent": "pest_diagnosis", '
                '"knowledge_used": []}'
            )
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("features.auto_reply.reply.reply_provider.subprocess.run", fake_run)

    result = provider.generate("张三", "我这里辣椒 有 蓟马", [])

    assert result.should_reply
    assert result.intent == "pest_diagnosis"

    provider.after_sent(result, "张三", "我这里辣椒 有 蓟马")

    saved = memory_store.load(None, "张三")
    assert saved["memory_summary"]["summary"]
    assert "辣椒" in saved["memory_summary"]["summary"]
    assert "蓟马" in saved["memory_summary"]["summary"]
    assert saved["conversation_history"][-1]["customer_message"] == "我这里辣椒有蓟马"
    assert saved["conversation_history"][-1]["agent_reply"] == result.reply_text
    assert saved["last_agent_reply"]["content"] == result.reply_text
    assert memory.is_processed(result.message_id)


def test_codex_cli_skill_provider_falls_back_when_knowledge_missing(tmp_path):
    config = make_config(tmp_path)
    (tmp_path / "product-sales-skill.md").write_text("只能使用知识库回答。", encoding="utf-8")
    (tmp_path / "knowledge").mkdir()
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    provider = CodexCliSkillReplyProvider(config, memory)

    result = provider.generate("张三", "这个能治玉米虫吗", [])

    assert result.should_reply
    assert "确认" in result.reply_text
    assert result.reason == "knowledge_not_found_fallback"


def test_codex_cli_skill_provider_skips_knowledge_when_disabled(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["skill_reply"]["use_knowledge"] = False
    config["skill_reply"]["require_knowledge"] = False
    (tmp_path / "product-sales-skill.md").write_text("按销售语气直接回复。", encoding="utf-8")
    (tmp_path / "knowledge").mkdir()
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    provider = CodexCliSkillReplyProvider(config, memory)

    def fake_run(args, input, text, capture_output, timeout, check):
        assert "本次运行已关闭本地知识库检索" in input
        assert "【本地知识库检索结果】" not in input
        output_path = args[args.index("--output-last-message") + 1]
        with open(output_path, "w", encoding="utf-8") as fh:
            fh.write(
                '{"should_reply": true, "reply_text": "大哥，这个我给你看下，先说说你种的是啥作物？", '
                '"need_human": false, "reason": "ok", "knowledge_used": []}'
            )
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("features.auto_reply.reply.reply_provider.subprocess.run", fake_run)

    result = provider.generate("张三", "你家有啥", [])

    assert result.should_reply
    assert "大哥" in result.reply_text
    assert result.metadata["knowledge_enabled"] is False
    assert result.metadata["knowledge_result_count"] == 0


def test_codex_cli_skill_provider_reports_empty_cli_output(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    config["skill_reply"]["use_knowledge"] = False
    config["skill_reply"]["require_knowledge"] = False
    (tmp_path / "product-sales-skill.md").write_text("只能使用知识库回答。", encoding="utf-8")
    (tmp_path / "knowledge").mkdir()
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    provider = CodexCliSkillReplyProvider(config, memory)

    def fake_run(args, input, text, capture_output, timeout, check):
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": "app-server failed"})()

    monkeypatch.setattr("features.auto_reply.reply.reply_provider.subprocess.run", fake_run)

    result = provider.generate("张三", "水稻套餐多少钱", [])

    assert not result.should_reply
    assert result.reason == "codex_cli_empty_output"
    assert result.metadata["stderr"] == "app-server failed"
