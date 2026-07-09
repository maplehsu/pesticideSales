from copy import deepcopy

from core.config import DEFAULT_CONFIG
from core.memory import MessageMemory, message_fingerprint
from features.auto_reply.reply_engine import generate_reply, should_reply


def make_config():
    return deepcopy(DEFAULT_CONFIG)


def test_should_reply_allows_normal_message(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()

    decision = should_reply("张三", "你好", state, config)

    assert decision.should_reply
    assert decision.reason == "ok"


def test_should_reply_blocks_sensitive_keyword(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()

    decision = should_reply("张三", "验证码是1234", state, config)

    assert not decision.should_reply
    assert decision.reason == "blocked_keyword:验证码"


def test_should_reply_blocks_wechat_recall_notice(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()

    decision = should_reply("张三", "你撤回了一条消息", state, config)

    assert not decision.should_reply
    assert decision.reason == "wechat_system_notice"


def test_should_reply_blocks_contact_with_ocr_spaces(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()

    decision = should_reply("腾讯 新 闻", "台风来了", state, config)

    assert not decision.should_reply
    assert decision.reason == "contact_blocked"


def test_should_reply_blocks_duplicate(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()
    message_id = message_fingerprint("张三", "你好")
    state.mark_processed(message_id, "张三", "你好", "sent")

    decision = should_reply("张三", "你好", state, config)

    assert not decision.should_reply
    assert decision.reason == "message_already_processed"


def test_should_reply_can_ignore_cooldown_for_test_run(tmp_path):
    state = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    config = make_config()
    state.update_cooldown("张三")
    config["run"]["ignore_cooldown"] = True

    decision = should_reply("张三", "新的问题", state, config)

    assert decision.should_reply


def test_generate_reply_uses_default_reply():
    config = make_config()
    config["auto_reply"]["default_reply"] = "收到"

    assert generate_reply("张三", "你好", config) == "收到"
