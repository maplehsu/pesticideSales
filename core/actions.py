from __future__ import annotations

import time

from core.types import ActionResult, Point, Region


class UIActions:
    def __init__(self, dry_run: bool = False, bounds: Region | None = None):
        self.dry_run = dry_run
        self.bounds = bounds

    def safe_click(self, point: Point, reason: str) -> ActionResult:
        if self.bounds and not (
            self.bounds.x <= point.x <= self.bounds.right and self.bounds.y <= point.y <= self.bounds.bottom
        ):
            return ActionResult(False, "click", f"point outside active window: {reason}")
        if self.dry_run:
            return ActionResult(True, "click", f"dry-run: {reason}", {"point": point.__dict__})
        try:
            import pyautogui

            pyautogui.click(point.x, point.y)
            time.sleep(0.15)
            return ActionResult(True, "click", reason, {"point": point.__dict__})
        except Exception as exc:
            return ActionResult(False, "click", str(exc), {"point": point.__dict__})

    def paste_text(self, text: str) -> ActionResult:
        if self.dry_run:
            return ActionResult(True, "paste_text", "dry-run", {"text_length": len(text)})
        try:
            import pyautogui
            import pyperclip

            pyperclip.copy(text)
            pyautogui.hotkey("command", "v")
            time.sleep(0.15)
            return ActionResult(True, "paste_text", "pasted", {"text_length": len(text)})
        except Exception as exc:
            return ActionResult(False, "paste_text", str(exc), {"text_length": len(text)})

    def press_enter(self, reason: str) -> ActionResult:
        if self.dry_run:
            return ActionResult(True, "press_enter", f"dry-run: {reason}")
        try:
            import pyautogui

            pyautogui.press("enter")
            time.sleep(0.15)
            return ActionResult(True, "press_enter", reason)
        except Exception as exc:
            return ActionResult(False, "press_enter", str(exc))


_default_actions = UIActions()


def safe_click(point: Point, reason: str) -> ActionResult:
    return _default_actions.safe_click(point, reason)


def paste_text(text: str) -> ActionResult:
    return _default_actions.paste_text(text)


def press_enter(reason: str) -> ActionResult:
    return _default_actions.press_enter(reason)

