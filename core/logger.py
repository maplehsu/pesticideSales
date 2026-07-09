from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import cv2


class ActionLogger:
    def __init__(self, action_log: str | Path, screenshot_dir: str | Path, console: bool = True):
        self.action_log = Path(action_log)
        self.screenshot_dir = Path(screenshot_dir)
        self.console = console
        self.action_log.parent.mkdir(parents=True, exist_ok=True)
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)

    def log_action(
        self,
        feature: str,
        action: str,
        target: str = "",
        result: str = "ok",
        reason: str = "",
        screenshot_path: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "feature": feature,
            "action": action,
            "target": target,
            "result": result,
            "screenshot_path": screenshot_path,
            "reason": reason,
            "metadata": metadata or {},
        }
        with self.action_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self.console:
            target_text = f" target={target}" if target else ""
            reason_text = f" reason={reason}" if reason else ""
            screenshot_text = f" screenshot={screenshot_path}" if screenshot_path else ""
            metadata_text = ""
            if metadata:
                compact = " ".join(
                    f"{key}={value}"
                    for key, value in metadata.items()
                    if key
                    in {
                        "count",
                        "confidence",
                        "required",
                        "fallback_confidence",
                        "contact_source",
                        "reply_mode",
                        "generated_reply",
                        "codex_cli_stderr",
                        "codex_cli_stdout",
                        "codex_cli_output",
                    }
                )
                metadata_text = f" {compact}" if compact else ""
            print(
                f"[{record['timestamp']}] {feature}.{action} {result}{target_text}{reason_text}{screenshot_text}{metadata_text}",
                flush=True,
            )

    def save_screenshot(self, image: Any, label: str) -> str | None:
        if image is None:
            return None
        safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label)
        filename = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{safe_label}.png"
        path = self.screenshot_dir / filename
        cv2.imwrite(str(path), image)
        return str(path)

    def cleanup_screenshots(self, feature: str, retention_days: float | int | None) -> dict[str, int | float]:
        if retention_days is None:
            retention_days = 0
        retention_days = float(retention_days)
        deleted = 0
        failed = 0
        skipped = 0

        if retention_days <= 0:
            result = {
                "retention_days": retention_days,
                "deleted": deleted,
                "failed": failed,
                "skipped": skipped,
            }
            self.log_action(
                feature,
                "cleanup_screenshots",
                result="skip",
                reason="retention_disabled",
                metadata=result,
            )
            return result

        cutoff = time.time() - timedelta(days=retention_days).total_seconds()
        for path in self.screenshot_dir.iterdir():
            if not path.is_file() or path.suffix.lower() != ".png":
                skipped += 1
                continue
            try:
                if path.stat().st_mtime <= cutoff:
                    path.unlink()
                    deleted += 1
                else:
                    skipped += 1
            except OSError:
                failed += 1

        result = {
            "retention_days": retention_days,
            "deleted": deleted,
            "failed": failed,
            "skipped": skipped,
        }
        self.log_action(
            feature,
            "cleanup_screenshots",
            result="ok" if failed == 0 else "error",
            reason="screenshot_retention_applied",
            metadata=result,
        )
        return result
