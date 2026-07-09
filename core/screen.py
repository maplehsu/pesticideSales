from __future__ import annotations

import time
from typing import Any

import numpy as np

from core.types import ActionResult, Point, Region, Screenshot, WindowInfo


def _bounds_from_quartz(bounds: dict[str, Any]) -> Region:
    return Region(
        int(bounds.get("X", 0)),
        int(bounds.get("Y", 0)),
        int(bounds.get("Width", 0)),
        int(bounds.get("Height", 0)),
    )


def find_wechat_window(app_name: str = "WeChat") -> WindowInfo | None:
    windows = list_wechat_windows(app_name)
    return windows[0] if windows else None


def _normalized_name(value: str) -> str:
    return "".join(value.lower().split())


def _is_wechat_owner(owner: str, app_name: str) -> bool:
    normalized = _normalized_name(owner)
    aliases = {_normalized_name(app_name), "wechat", "微信", "weixin"}
    if normalized in aliases:
        return True
    allowed_fragments = ("wechat", "微信")
    blocked_fragments = ("codex", "chrome", "safari", "terminal", "finder")
    return any(fragment in normalized for fragment in allowed_fragments) and not any(
        fragment in normalized for fragment in blocked_fragments
    )


def list_wechat_windows(app_name: str = "WeChat") -> list[WindowInfo]:
    try:
        import Quartz

        options = Quartz.kCGWindowListOptionOnScreenOnly | Quartz.kCGWindowListExcludeDesktopElements
        raw_windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID)
        if not raw_windows:
            return []
        matches: list[WindowInfo] = []
        for window in raw_windows:
            owner = window.get("kCGWindowOwnerName", "")
            title = window.get("kCGWindowName", "") or ""
            if not _is_wechat_owner(str(owner), app_name):
                continue
            if int(window.get("kCGWindowLayer", 0)) != 0:
                continue
            bounds = _bounds_from_quartz(window.get("kCGWindowBounds", {}))
            if bounds.width < 600 or bounds.height < 400:
                continue
            matches.append(
                WindowInfo(
                    window_id=int(window.get("kCGWindowNumber", 0)),
                    owner_name=owner,
                    title=title,
                    bounds=bounds,
                    pid=int(window.get("kCGWindowOwnerPID", 0)),
                )
            )
        return sorted(matches, key=lambda item: item.bounds.width * item.bounds.height, reverse=True)
    except Exception:
        return []


def activate_wechat(window: WindowInfo) -> bool:
    if window.pid:
        try:
            from AppKit import NSApplicationActivateIgnoringOtherApps, NSRunningApplication

            app = NSRunningApplication.runningApplicationWithProcessIdentifier_(window.pid)
            if app and app.activateWithOptions_(NSApplicationActivateIgnoringOtherApps):
                time.sleep(0.5)
                return True
        except Exception:
            pass
    try:
        import subprocess

        script = f'tell application "{window.owner_name}" to activate'
        result = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
        if result.returncode == 0:
            time.sleep(0.5)
            return True
    except Exception:
        pass
    for app_name in ("WeChat", "微信"):
        try:
            import subprocess

            script = f'tell application "{app_name}" to activate'
            result = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
            if result.returncode == 0:
                time.sleep(0.5)
                return True
        except Exception:
            continue
    return False


def set_wechat_window_bounds(window: WindowInfo, target: Region) -> ActionResult:
    ax_result = _set_window_bounds_with_accessibility(window, target)
    if ax_result.ok:
        return ax_result

    script_result = _set_window_bounds_with_applescript(window, target)
    if script_result.ok:
        return script_result

    return ActionResult(
        False,
        "set_window_bounds",
        f"accessibility failed: {ax_result.reason}; applescript failed: {script_result.reason}",
        {"bounds": target.__dict__, "pid": window.pid, "window_id": window.window_id},
    )


def _set_window_bounds_with_accessibility(window: WindowInfo, target: Region) -> ActionResult:
    try:
        import Quartz
        from ApplicationServices import (
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
            AXUIElementSetAttributeValue,
            AXValueCreate,
            kAXPositionAttribute,
            kAXSizeAttribute,
            kAXValueCGPointType,
            kAXValueCGSizeType,
            kAXWindowsAttribute,
        )
        from CoreFoundation import CGPoint, CGSize

        if not window.pid:
            return ActionResult(False, "set_window_bounds_ax", "missing pid", {"bounds": target.__dict__})

        app_ref = AXUIElementCreateApplication(window.pid)
        err, windows = AXUIElementCopyAttributeValue(app_ref, kAXWindowsAttribute, None)
        if err != 0 or not windows:
            trusted = Quartz.AXIsProcessTrusted()
            return ActionResult(
                False,
                "set_window_bounds_ax",
                f"cannot read AX windows err={err} trusted={trusted}",
                {"bounds": target.__dict__, "pid": window.pid},
            )

        selected = windows[0]
        position = AXValueCreate(kAXValueCGPointType, CGPoint(target.x, target.y))
        size = AXValueCreate(kAXValueCGSizeType, CGSize(target.width, target.height))
        pos_err = AXUIElementSetAttributeValue(selected, kAXPositionAttribute, position)
        size_err = AXUIElementSetAttributeValue(selected, kAXSizeAttribute, size)
        if pos_err == 0 and size_err == 0:
            time.sleep(0.5)
            return ActionResult(
                True,
                "set_window_bounds_ax",
                "fixed WeChat window bounds with Accessibility",
                {"bounds": target.__dict__, "pid": window.pid},
            )
        return ActionResult(
            False,
            "set_window_bounds_ax",
            f"set position err={pos_err} size err={size_err}",
            {"bounds": target.__dict__, "pid": window.pid},
        )
    except Exception as exc:
        return ActionResult(False, "set_window_bounds_ax", str(exc), {"bounds": target.__dict__, "pid": window.pid})


def _set_window_bounds_with_applescript(window: WindowInfo, target: Region) -> ActionResult:
    try:
        import subprocess

        names = [window.owner_name, "WeChat", "微信"]
        errors: list[str] = []
        for app_name in dict.fromkeys(names):
            script = (
                f'tell application "{app_name}"\n'
                "  if (count of windows) > 0 then\n"
                f"    set bounds of front window to {{{target.x}, {target.y}, {target.right}, {target.bottom}}}\n"
                "  end if\n"
                "end tell"
            )
            result = subprocess.run(["osascript", "-e", script], check=False, capture_output=True, text=True)
            if result.returncode == 0:
                time.sleep(0.5)
                return ActionResult(True, "set_window_bounds_applescript", "fixed WeChat window bounds with AppleScript", {"bounds": target.__dict__})
            errors.append((result.stderr or result.stdout or "").strip())
        return ActionResult(False, "set_window_bounds_applescript", "; ".join(error for error in errors if error) or "osascript failed")
    except Exception as exc:
        return ActionResult(False, "set_window_bounds_applescript", str(exc), {"bounds": target.__dict__})


def focus_wechat_window(window: WindowInfo) -> ActionResult:
    point = Point(window.bounds.x + window.bounds.width // 2, window.bounds.y + 24)
    try:
        import pyautogui

        pyautogui.click(point.x, point.y)
        time.sleep(0.35)
        return ActionResult(
            True,
            "focus_window_click",
            "clicked WeChat window before capture",
            {"point": point.__dict__},
        )
    except Exception as exc:
        return ActionResult(
            False,
            "focus_window_click",
            str(exc),
            {"point": point.__dict__},
        )


def capture_wechat_window(window: WindowInfo) -> Screenshot:
    monitor = {
        "left": window.bounds.x,
        "top": window.bounds.y,
        "width": window.bounds.width,
        "height": window.bounds.height,
    }
    try:
        import mss

        with mss.mss() as sct:
            raw = sct.grab(monitor)
        image = np.array(raw)
        if image.shape[-1] == 4:
            image = image[:, :, :3]
        return Screenshot(image=image, region=window.bounds)
    except ModuleNotFoundError as exc:
        if exc.name != "mss":
            raise RuntimeError(f"failed to capture WeChat window: {exc}") from exc
        try:
            import cv2
            import pyautogui

            raw = pyautogui.screenshot(
                region=(window.bounds.x, window.bounds.y, window.bounds.width, window.bounds.height)
            )
            image = cv2.cvtColor(np.array(raw), cv2.COLOR_RGB2BGR)
            return Screenshot(image=image, region=window.bounds)
        except Exception as fallback_exc:
            raise RuntimeError(
                "failed to capture WeChat window: mss is not installed and pyautogui fallback failed: "
                f"{fallback_exc}"
            ) from fallback_exc
    except Exception as exc:
        raise RuntimeError(f"failed to capture WeChat window: {exc}") from exc
