from __future__ import annotations

from collections.abc import Callable


class StopKeyListener:
    def __init__(self, stop_key: str, on_stop: Callable[[], None]):
        self.stop_key = stop_key.lower()
        self.on_stop = on_stop
        self._listener = None

    def start(self) -> None:
        try:
            from pynput import keyboard

            def on_press(key):
                name = getattr(key, "name", None) or getattr(key, "char", "")
                if str(name).lower() == self.stop_key:
                    self.on_stop()
                    return False
                return None

            self._listener = keyboard.Listener(on_press=on_press)
            self._listener.daemon = True
            self._listener.start()
        except Exception:
            self._listener = None

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()

