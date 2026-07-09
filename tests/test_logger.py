import json
import os
import time

from core.logger import ActionLogger


def test_cleanup_screenshots_deletes_only_expired_pngs(tmp_path):
    screenshot_dir = tmp_path / "screenshots"
    action_log = tmp_path / "actions.log"
    logger = ActionLogger(action_log, screenshot_dir, console=False)
    old_png = screenshot_dir / "old.png"
    fresh_png = screenshot_dir / "fresh.png"
    old_txt = screenshot_dir / "old.txt"
    nested_dir = screenshot_dir / "nested"
    old_png.write_bytes(b"old")
    fresh_png.write_bytes(b"fresh")
    old_txt.write_text("old", encoding="utf-8")
    nested_dir.mkdir()

    now = time.time()
    os.utime(old_png, (now - 3700, now - 3700))
    os.utime(fresh_png, (now - 120, now - 120))
    os.utime(old_txt, (now - 3700, now - 3700))

    result = logger.cleanup_screenshots("auto_reply", 0.0416667)

    assert result["deleted"] == 1
    assert result["failed"] == 0
    assert not old_png.exists()
    assert fresh_png.exists()
    assert old_txt.exists()
    assert nested_dir.exists()

    record = json.loads(action_log.read_text(encoding="utf-8").strip())
    assert record["feature"] == "auto_reply"
    assert record["action"] == "cleanup_screenshots"
    assert record["metadata"]["retention_days"] == 0.0416667
    assert record["metadata"]["deleted"] == 1


def test_cleanup_screenshots_disabled_when_retention_non_positive(tmp_path):
    screenshot_dir = tmp_path / "screenshots"
    logger = ActionLogger(tmp_path / "actions.log", screenshot_dir, console=False)
    old_png = screenshot_dir / "old.png"
    old_png.write_bytes(b"old")
    old_time = time.time() - 7200
    os.utime(old_png, (old_time, old_time))

    result = logger.cleanup_screenshots("auto_reply", 0)

    assert result["deleted"] == 0
    assert old_png.exists()

    record = json.loads((tmp_path / "actions.log").read_text(encoding="utf-8").strip())
    assert record["result"] == "skip"
    assert record["reason"] == "retention_disabled"
