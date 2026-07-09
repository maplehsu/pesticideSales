from core.memory import MessageMemory, message_fingerprint


def test_message_dedup_and_cooldown(tmp_path):
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    message_id = message_fingerprint("张三", "你好")

    assert not memory.is_processed(message_id)
    memory.mark_processed(message_id, "张三", "你好", "sent")
    memory.update_cooldown("张三")

    reloaded = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    assert reloaded.is_processed(message_id)
    assert reloaded.is_in_cooldown("张三", 300)
    assert reloaded.processed[message_id]["message"] == "你好"


def test_message_fingerprint_ignores_ocr_spaces():
    assert message_fingerprint("药 -01", "抽穗 期") == message_fingerprint("药-01", "抽穗期")


def test_processed_message_storage_removes_spaces(tmp_path):
    memory = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    message_id = message_fingerprint("药 -01", "抽穗 期")

    memory.mark_processed(message_id, "药 -01", "抽穗 期", "sent")

    reloaded = MessageMemory(tmp_path / "processed.json", tmp_path / "cooldown.json")
    assert reloaded.processed[message_id]["message"] == "抽穗期"
