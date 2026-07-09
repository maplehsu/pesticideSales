from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DailyQuota:
    daily_limit: int
    sent_today: int = 0

    def can_send(self) -> bool:
        return self.sent_today < self.daily_limit

