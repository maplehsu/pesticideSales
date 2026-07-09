from __future__ import annotations

from dataclasses import dataclass


INTENTS = {
    "price_inquiry",
    "product_inquiry",
    "pest_diagnosis",
    "usage_inquiry",
    "after_sale",
    "logistics",
    "complaint",
    "casual_chat",
    "unclear",
    "need_human",
}


@dataclass(frozen=True)
class IntentResult:
    intent: str
    confidence: float
    need_human: bool = False
    reason: str = ""


class IntentClassifier:
    def __init__(self, sensitive_keywords: list[str] | None = None):
        self.sensitive_keywords = sensitive_keywords or []

    def classify(self, latest_message: str, recent_messages: list[str] | None = None) -> IntentResult:
        text = " ".join([*(recent_messages or [])[-3:], latest_message]).strip()
        if not text:
            return IntentResult("unclear", 0.0, False, "empty_message")
        human_reason = self._human_reason(text)
        if human_reason:
            return IntentResult("need_human", 0.95, True, human_reason)
        if self._has(text, ("多少钱", "价格", "报价", "几块", "多少一", "怎么卖", "贵不贵")):
            return IntentResult("price_inquiry", 0.86)
        if self._has(text, ("怎么用", "用法", "用量", "兑水", "倍液", "一亩", "安全间隔期", "间隔期")):
            return IntentResult("usage_inquiry", 0.86)
        if self._has(text, ("物流", "发货", "快递", "单号", "几天到", "到货")):
            return IntentResult("logistics", 0.84)
        if self._has(text, ("售后", "没效果", "效果不好", "坏了", "漏了", "破损")):
            return IntentResult("after_sale", 0.82)
        if self._has(text, ("什么药", "哪个药", "推荐", "产品", "有药", "买药")):
            return IntentResult("product_inquiry", 0.8)
        if self._has(text, ("虫", "病", "叶子", "发黄", "蓟马", "蚜虫", "红蜘蛛", "白粉虱", "斑", "烂", "卷叶")):
            return IntentResult("pest_diagnosis", 0.78)
        if self._has(text, ("你好", "在吗", "谢谢", "收到", "好的", "早上好", "麻烦了", "辛苦了", "稍等", "等一下")):
            return IntentResult("casual_chat", 0.72)
        return IntentResult("unclear", 0.45)

    def _human_reason(self, text: str) -> str:
        for keyword in self.sensitive_keywords:
            if keyword and keyword in text:
                return f"sensitive_keyword:{keyword}"
        rules = {
            "user_requested_human": ("人工", "真人", "老板", "客服"),
            "refund": ("退款", "退货", "赔钱", "赔偿"),
            "complaint": ("投诉", "骗人", "生气", "差评", "不满意"),
            "mixing": ("混配", "混用", "能不能混", "一起打"),
            "crop_damage": ("药害", "烧苗", "烧叶", "死苗", "死棵"),
            "large_loss": ("大面积", "损失", "绝收"),
            "restricted_pesticide": ("禁用", "限用", "高毒"),
            "group_mention": ("@我", "@"),
        }
        for reason, keywords in rules.items():
            if self._has(text, keywords):
                return reason
        return ""

    def _has(self, text: str, keywords: tuple[str, ...]) -> bool:
        return any(keyword in text for keyword in keywords)
