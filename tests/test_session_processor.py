from __future__ import annotations

from dataclasses import dataclass

from core.types import ActionResult, OCRResult, Point, Region, UnreadItem
from core.memory import message_fingerprint
from features.auto_reply.chat_reader import ChatListEntry
from features.auto_reply.session_processor import ChatSessionProcessor


class FakeLogger:
    def __init__(self):
        self.records = []

    def log_action(self, feature, action, target="", result="ok", reason="", screenshot_path=None, metadata=None):
        self.records.append({"action": action, "target": target, "result": result, "reason": reason, "metadata": metadata or {}})

    def save_screenshot(self, image, label):
        return f"{label}.png"


class FakeActions:
    dry_run = False

    def __init__(self):
        self.pasted = []
        self.sent = 0

    def safe_click(self, point, reason):
        return ActionResult(True, "click", reason, {"point": point.__dict__})

    def paste_text(self, text):
        self.pasted.append(text)
        return ActionResult(True, "paste_text", "ok")

    def press_enter(self, reason):
        self.sent += 1
        return ActionResult(True, "press_enter", reason)


class FakeReader:
    def __init__(self, messages, title="Sept-", selected_contact="Sept-", selected_confidence=0.95):
        self.messages = list(messages)
        self.title = title
        self.selected_contact = selected_contact
        self.selected_confidence = selected_confidence

    def read_latest_message(self, image):
        if self.messages:
            return OCRResult(self.messages.pop(0), 0.95)
        return OCRResult("", 0.0)

    def read_latest_incoming_message(self, image, chat_list_region=None):
        return self.read_latest_message(image)

    def read_current_chat_title(self, image, chat_list_region=None):
        return OCRResult(self.title, 0.95)

    def read_selected_chat_contact(self, image, chat_list_region=None):
        return OCRResult(self.selected_contact, self.selected_confidence)


class LowTitleFakeReader(FakeReader):
    def read_current_chat_title(self, image, chat_list_region=None):
        return OCRResult("", 0.0)


class BadTitleFakeReader(FakeReader):
    def read_current_chat_title(self, image, chat_list_region=None):
        return OCRResult("© © © | pesticideSal ~/Codex/pesticideSales 一", 0.95)


@dataclass
class FakeDecision:
    should_reply: bool
    reply_text: str = "收到"
    reason: str = "ok"
    message_id: str | None = "mid"
    intent: str = "casual_chat"
    need_human: bool = False
    knowledge_used: list[str] | None = None
    metadata: dict | None = None


class FakeEngine:
    def __init__(self):
        self.results = []

    def generate(self, contact, latest_message, recent_messages, ignore_cooldown=False):
        message_id = message_fingerprint(contact, latest_message)
        decision = FakeDecision(True, "收到", "ok", message_id)
        self.results.append(decision)
        return decision

    def after_sent(self, result, contact, message):
        pass


class FakeMemory:
    def __init__(self):
        self.processed = set()

    def is_processed(self, message_id):
        return message_id in self.processed


class StopFlag:
    stopped = False


@dataclass
class FakeWindow:
    bounds: Region = Region(0, 33, 1512, 861)


def make_entry(contact="Sept-"):
    item = UnreadItem(
        contact_region=Region(0, 0, 10, 10),
        message_region=Region(0, 10, 10, 10),
        click_point=Point(100, 100),
        click_image_point=Point(100, 100),
        row_center_image_y=100,
        red_dot_region=Region(0, 0, 5, 5),
        confidence=0.9,
    )
    return ChatListEntry(item, OCRResult(contact, 0.95), OCRResult("你好", 0.95), 0.95)


def make_config(wait_seconds=0.01, max_replies=3):
    return {
        "run": {"dry_run": False},
        "ocr": {"min_confidence": 0.7},
        "auto_reply": {
            "require_private_chat_confidence": 0.8,
            "blocked_contacts": [],
            "reply_mode": "fixed",
            "response_wait_seconds": wait_seconds,
            "max_consecutive_replies_per_chat": max_replies,
        },
        "current_chat": {"check_enabled": True, "ignore_cooldown": True},
    }


def test_session_times_out_after_reply(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(make_config(), FakeReader(["你好", "你好"]), actions, logger, engine, FakeMemory(), StopFlag())

    processor.process_entry(object(), make_entry())

    assert actions.sent == 1
    assert any(record["action"] == "session_wait_timeout" for record in logger.records)
    assert any(record["action"] == "session_complete" and record["reason"] == "wait_timeout" for record in logger.records)


def test_logs_latest_message_after_opening_unread_chat(monkeypatch, capsys):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    processor = ChatSessionProcessor(
        make_config(), FakeReader(["你家有什么产品", "你家有什么产品"]), FakeActions(), logger, FakeEngine(), FakeMemory(), StopFlag()
    )

    processor.process_entry(object(), make_entry(contact="农药-01"))

    latest_logs = [record for record in logger.records if record["action"] == "latest_message_read"]
    terminal_output = capsys.readouterr().out
    assert latest_logs
    assert latest_logs[0]["target"] == "农药-01"
    assert latest_logs[0]["metadata"]["latest_message"] == "你家有什么产品"
    assert latest_logs[0]["metadata"]["confidence"] == 0.95
    assert "打开未读私聊后读取最后一条消息" in terminal_output
    assert "message=你家有什么产品" in terminal_output


def test_session_continues_when_new_message_arrives(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(max_replies=2), FakeReader(["你好", "新消息", "新消息"]), actions, logger, engine, FakeMemory(), StopFlag()
    )

    processor.process_entry(object(), make_entry())

    assert actions.sent == 2
    assert any(record["action"] == "session_new_message" for record in logger.records)


def test_session_stops_at_max_consecutive_replies(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(max_replies=1), FakeReader(["你好", "新消息"]), actions, logger, engine, FakeMemory(), StopFlag()
    )

    processor.process_entry(object(), make_entry())

    assert actions.sent == 1
    assert any(record["reason"] == "max_consecutive_replies_reached" for record in logger.records)


def test_current_chat_replies_without_unread_red_dot(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(), FakeReader(["你家有什么产品"]), actions, logger, engine, FakeMemory(), StopFlag()
    )

    processor.process_current_chat(FakeWindow())

    assert actions.pasted == ["收到"]
    assert actions.sent == 1
    assert any(record["action"] == "focus_input" and record["result"] == "ok" for record in logger.records)
    assert any(record["action"] == "current_chat_check" and record["result"] == "ok" for record in logger.records)


def test_current_chat_skips_processed_message(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    memory = FakeMemory()
    memory.processed.add(message_fingerprint("Sept-", "你家有什么产品"))
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(), FakeReader(["你家有什么产品"]), actions, logger, engine, memory, StopFlag()
    )

    processor.process_current_chat(object())

    assert actions.sent == 0
    assert any(record["reason"] == "current_chat_message_already_processed" for record in logger.records)
    assert any(record["action"] == "focus_input" and record["result"] == "ok" for record in logger.records)


def test_current_chat_skips_recently_replied_same_message_with_ocr_spacing(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(), FakeReader(["抽穗期", "抽穗 期"], title="药 -01"), actions, logger, engine, FakeMemory(), StopFlag()
    )

    assert processor.process_current_chat(FakeWindow())
    assert not processor.process_current_chat(FakeWindow())

    assert actions.sent == 1
    assert any(record["reason"] == "current_chat_recently_replied" for record in logger.records)


def test_current_chat_uses_selected_chat_contact_when_title_ocr_low(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    processor = ChatSessionProcessor(
        make_config(), LowTitleFakeReader(["你家有什么产品"], selected_contact="Sept-"), actions, logger, engine, FakeMemory(), StopFlag()
    )

    processor.process_current_chat(object(), Region(80, 0, 360, 900))

    assert actions.sent == 1
    assert any(record["action"] == "current_chat_contact_fallback" and record["target"] == "Sept-" for record in logger.records)


def test_current_chat_allows_lower_confidence_selected_contact(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    config = make_config()
    config["current_chat"]["contact_min_confidence"] = 0.6
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    reader = LowTitleFakeReader(["你家有什么产品"], selected_contact="ept-", selected_confidence=0.656)
    processor = ChatSessionProcessor(config, reader, actions, logger, engine, FakeMemory(), StopFlag())

    processor.process_current_chat(object(), Region(80, 0, 360, 900))

    assert actions.sent == 1
    assert any(record["action"] == "current_chat_contact_fallback" for record in logger.records)


def test_current_chat_allows_soft_confidence_selected_contact(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    config = make_config()
    config["current_chat"]["contact_min_confidence"] = 0.6
    config["current_chat"]["selected_contact_soft_min_confidence"] = 0.4
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    reader = LowTitleFakeReader(["你家有什么产品"], selected_contact="iept-", selected_confidence=0.43)
    processor = ChatSessionProcessor(config, reader, actions, logger, engine, FakeMemory(), StopFlag())

    processor.process_current_chat(object(), Region(80, 0, 360, 900))

    assert actions.sent == 1
    assert any(
        record["action"] == "current_chat_contact_fallback"
        and record["reason"] == "selected_chat_list_soft_contact_used"
        for record in logger.records
    )


def test_current_chat_ignores_window_title_like_contact(monkeypatch):
    from features.auto_reply import session_processor

    monkeypatch.setattr(session_processor, "capture_wechat_window", lambda window: type("Shot", (), {"image": object()})())
    monkeypatch.setattr(session_processor, "activate_wechat", lambda window: True)
    monkeypatch.setattr(
        session_processor,
        "focus_wechat_window",
        lambda window: ActionResult(True, "focus", "ok"),
    )
    logger = FakeLogger()
    actions = FakeActions()
    engine = FakeEngine()
    reader = BadTitleFakeReader(["你家有什么产品"], selected_contact="农药-01", selected_confidence=0.94)
    processor = ChatSessionProcessor(make_config(), reader, actions, logger, engine, FakeMemory(), StopFlag())

    processor.process_current_chat(object(), Region(80, 0, 360, 900))

    assert actions.sent == 1
    assert any(
        record["action"] == "current_chat_contact_fallback"
        and record["target"] == "农药-01"
        for record in logger.records
    )
