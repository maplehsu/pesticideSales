from __future__ import annotations

import re
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

from core.memory import normalize_message_for_fingerprint


CROP_WORDS = ("辣椒", "黄瓜", "茄子", "番茄", "西红柿", "水稻", "玉米", "小麦", "果树", "柑橘", "葡萄")
PROBLEM_WORDS = ("蓟马", "蚜虫", "白粉虱", "红蜘蛛", "青虫", "病害", "虫害", "药害", "叶斑", "霜霉", "灰霉")
LOCATION_RE = re.compile(r"([\u4e00-\u9fff]{2,8})(?:这边|当地|地区|县|市|省)")
AREA_RE = re.compile(r"(\d+(?:\.\d+)?\s*(?:亩|棚|公顷|平方|垧))")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MemoryUpdater:
    def update_after_reply(
        self,
        old_memory: dict[str, Any],
        latest_message: str,
        agent_reply: str,
        intent: str,
        knowledge_used: list[str],
        now: str | None = None,
    ) -> dict[str, Any]:
        current = deepcopy(old_memory)
        now = now or utc_now_iso()
        stored_message = normalize_message_for_fingerprint(latest_message)
        profile = current.setdefault("user_profile", {})
        state = current.setdefault("conversation_state", {})
        product_history = current.setdefault("product_history", {"asked": [], "purchased": []})
        problem_history = current.setdefault("problem_history", [])
        conversation_history = current.setdefault("conversation_history", [])

        self._update_location(profile, stored_message)
        self._update_crops(profile, stored_message)
        self._update_problem_history(problem_history, stored_message, intent, now)
        conversation_history.append(
            {
                "time": now,
                "customer_message": stored_message,
                "agent_reply": agent_reply,
                "intent": intent,
                "knowledge_used": knowledge_used,
            }
        )
        del conversation_history[:-100]
        if intent in {"price_inquiry", "product_inquiry", "usage_inquiry"}:
            asked = product_history.setdefault("asked", [])
            for item in knowledge_used:
                if item and not any(existing.get("product_name") == item for existing in asked[-10:]):
                    asked.append({"product_name": item, "time": now, "result": intent})

        state["last_intent"] = intent
        state["stage"] = self._stage_for(intent, state.get("stage", "new_customer"))
        state["need_follow_up"] = intent in {"pest_diagnosis", "unclear"}
        current["last_agent_reply"] = {"content": agent_reply, "time": now}
        current["memory_summary"] = {"summary": self._summary(current), "updated_at": now}
        return current

    def _update_location(self, profile: dict[str, Any], text: str) -> None:
        if profile.get("location"):
            return
        match = LOCATION_RE.search(text)
        if match:
            profile["location"] = match.group(1)

    def _update_crops(self, profile: dict[str, Any], text: str) -> None:
        crops = profile.setdefault("crops", [])
        known = {crop.get("name") for crop in crops if isinstance(crop, dict)}
        area_match = AREA_RE.search(text)
        area = area_match.group(1).replace(" ", "") if area_match else ""
        for name in CROP_WORDS:
            if name in text and name not in known:
                crops.append({"name": name, "area": area, "growth_stage": ""})

    def _update_problem_history(self, history: list[dict[str, Any]], text: str, intent: str, now: str) -> None:
        if intent not in {"pest_diagnosis", "after_sale", "complaint"}:
            return
        problem = next((word for word in PROBLEM_WORDS if word in text), "")
        crop = next((word for word in CROP_WORDS if word in text), "")
        if problem:
            history.append({"date": now[:10], "crop": crop, "problem": problem, "solution": "", "status": "consulting"})

    def _stage_for(self, intent: str, previous: str) -> str:
        mapping = {
            "price_inquiry": "price_discussion",
            "product_inquiry": "recommend_product",
            "pest_diagnosis": "diagnosing",
            "usage_inquiry": "recommend_product",
            "after_sale": "after_sale",
            "logistics": "deal_pending",
            "complaint": "after_sale",
        }
        return mapping.get(intent, previous or "new_customer")

    def _summary(self, memory: dict[str, Any]) -> str:
        profile = memory.get("user_profile", {})
        state = memory.get("conversation_state", {})
        parts: list[str] = []
        if profile.get("location"):
            parts.append(f"地区:{profile['location']}")
        crops = [crop for crop in profile.get("crops", []) if isinstance(crop, dict) and crop.get("name")]
        if crops:
            crop_text = "、".join(
                f"{crop.get('name')}{' ' + crop.get('area') if crop.get('area') else ''}" for crop in crops[-5:]
            )
            parts.append(f"作物:{crop_text}")
        problems = memory.get("problem_history", [])[-5:]
        if problems:
            parts.append("问题:" + "、".join(item.get("problem", "") for item in problems if item.get("problem")))
        asked = memory.get("product_history", {}).get("asked", [])[-5:]
        if asked:
            parts.append("咨询:" + "、".join(item.get("product_name", "") for item in asked if item.get("product_name")))
        if state.get("stage"):
            parts.append(f"阶段:{state['stage']}")
        summary = "；".join(part for part in parts if part)
        return summary[:500]
