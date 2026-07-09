from copy import deepcopy

from core.config import DEFAULT_CONFIG
from core.memory import MessageMemory
from features.auto_reply.knowledge.knowledge_retriever import KnowledgeRetriever
from features.auto_reply.logs.reply_logger import ReplyLogger
from features.auto_reply.memory.conversation_memory import ConversationMemoryStore
from features.auto_reply.reply.reply_decision_engine import ReplyDecisionEngine


def make_config(tmp_path):
    config = deepcopy(DEFAULT_CONFIG)
    config["smart_reply"]["knowledge_dir"] = str(tmp_path / "knowledge")
    config["smart_reply"]["memory_dir"] = str(tmp_path / "memory")
    config["smart_reply"]["reply_log"] = str(tmp_path / "replies.log")
    config["auto_reply"]["contact_cooldown_seconds"] = 0
    return config


def test_knowledge_retriever_returns_relevant_result(tmp_path):
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "products.json").write_text(
        """
        [
          {
            "id": "product_thrips_a",
            "title": "蓟马防治A产品说明",
            "content": "适用于辣椒、茄子、黄瓜等作物蓟马防治，价格35元/瓶，具体使用方法按产品标签说明。"
          }
        ]
        """,
        encoding="utf-8",
    )
    retriever = KnowledgeRetriever(knowledge_dir, top_k=3, min_score=0.1)

    result = retriever.retrieve("这个药多少钱", [], {"summary": "用户之前咨询过辣椒蓟马问题，上次推荐蓟马防治A"})

    assert not result["knowledge_not_found"]
    assert result["results"][0]["id"] == "product_thrips_a"


def test_reply_decision_answers_price_from_knowledge_and_updates_memory(tmp_path):
    config = make_config(tmp_path)
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "products.json").write_text(
        """
        [
          {
            "id": "product_thrips_a",
            "title": "蓟马防治A",
            "content": "适用于辣椒蓟马防治，价格35元/瓶，具体使用方法按产品标签说明。"
          }
        ]
        """,
        encoding="utf-8",
    )
    memory_store = ConversationMemoryStore(tmp_path / "memory")
    memory = memory_store.load(None, "张三")
    memory["memory_summary"]["summary"] = "用户之前咨询过辣椒蓟马问题，上次推荐蓟马防治A。"
    memory_store.save(memory)
    engine = ReplyDecisionEngine(
        config,
        message_memory=MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json"),
        memory_store=memory_store,
        reply_logger=ReplyLogger(tmp_path / "replies.log"),
    )

    decision = engine.decide("张三", "这个药多少钱？")

    assert decision.should_reply
    assert not decision.need_human
    assert decision.intent == "price_inquiry"
    assert "35元" in decision.reply_text
    assert decision.knowledge_used == ["product_thrips_a"]

    engine.after_sent(decision)
    saved = memory_store.load(None, "张三")
    assert saved["conversation_state"]["last_intent"] == "price_inquiry"
    assert saved["last_agent_reply"]["content"] == decision.reply_text


def test_reply_decision_needs_human_when_knowledge_missing_for_price(tmp_path):
    config = make_config(tmp_path)
    engine = ReplyDecisionEngine(
        config,
        message_memory=MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json"),
        memory_store=ConversationMemoryStore(tmp_path / "memory"),
        reply_logger=ReplyLogger(tmp_path / "replies.log"),
    )

    decision = engine.decide("张三", "这个药多少钱？")

    assert not decision.should_reply
    assert decision.need_human
    assert decision.reason == "knowledge_not_found"


def test_reply_decision_uses_daily_communication_knowledge(tmp_path):
    config = make_config(tmp_path)
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir()
    (knowledge_dir / "daily_communication.json").write_text(
        """
        [
          {
            "id": "daily_greeting_available",
            "title": "日常问候 你好 在吗",
            "content": "在的，你这边想问水稻套餐、用法还是价格呀？我帮你看看。"
          }
        ]
        """,
        encoding="utf-8",
    )
    engine = ReplyDecisionEngine(
        config,
        message_memory=MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json"),
        memory_store=ConversationMemoryStore(tmp_path / "memory"),
        reply_logger=ReplyLogger(tmp_path / "replies.log"),
    )

    decision = engine.decide("张三", "你好，在吗？")

    assert decision.should_reply
    assert not decision.need_human
    assert decision.intent == "casual_chat"
    assert "水稻套餐" in decision.reply_text
    assert decision.knowledge_used == ["daily_greeting_available"]


def test_reply_decision_does_not_auto_reply_refund_or_complaint(tmp_path):
    config = make_config(tmp_path)
    engine = ReplyDecisionEngine(
        config,
        message_memory=MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json"),
        memory_store=ConversationMemoryStore(tmp_path / "memory"),
        reply_logger=ReplyLogger(tmp_path / "replies.log"),
    )

    decision = engine.decide("张三", "我要退款，效果太差了")

    assert not decision.should_reply
    assert decision.need_human
    assert decision.reason in {"blocked_keyword:退款", "refund"} or decision.reason.startswith("sensitive_keyword:退款")
