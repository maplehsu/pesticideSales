from __future__ import annotations

import cv2
import re

from core.types import OCRResult, Region


class OCRProvider:
    def recognize_region(self, image, region: Region) -> OCRResult:
        raise NotImplementedError


class TesseractOCRProvider(OCRProvider):
    def recognize_region(self, image, region: Region) -> OCRResult:
        try:
            import pytesseract

            crop = image[region.y : region.bottom, region.x : region.right]
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            result = self._recognize_with_config(pytesseract, rgb, region, "")
            if self._should_retry_short_text(result):
                retries = [
                    self._recognize_with_config(pytesseract, rgb, region, "--psm 6"),
                    self._recognize_with_config(pytesseract, rgb, region, "--psm 11"),
                ]
                result = max([result, *retries], key=self._result_score)
            return result
        except Exception:
            return OCRResult(text="", confidence=0.0, bbox=region)

    def _recognize_with_config(self, pytesseract, image, region: Region, config: str) -> OCRResult:
        kwargs = {"output_type": pytesseract.Output.DICT, "lang": "chi_sim+eng"}
        if config:
            kwargs["config"] = config
        data = pytesseract.image_to_data(image, **kwargs)
        texts: list[str] = []
        confidences: list[float] = []
        for text, conf in zip(data.get("text", []), data.get("conf", [])):
            text = (text or "").strip()
            try:
                score = float(conf) / 100.0
            except (TypeError, ValueError):
                score = -1.0
            if text and score >= 0:
                texts.append(text)
                confidences.append(score)
        confidence = sum(confidences) / len(confidences) if confidences else 0.0
        return OCRResult(text=" ".join(texts).strip(), confidence=confidence, bbox=region)

    def _should_retry_short_text(self, result: OCRResult) -> bool:
        text = result.text.strip()
        return result.confidence < 0.75 or (0 < len(text) <= 4 and not self._contains_cjk(text))

    def _result_score(self, result: OCRResult) -> float:
        cjk_bonus = 0.08 if self._contains_cjk(result.text) else 0.0
        return result.confidence + cjk_bonus

    def _contains_cjk(self, text: str) -> bool:
        return bool(re.search(r"[\u4e00-\u9fff]", text))


_provider: OCRProvider = TesseractOCRProvider()


def set_provider(provider: OCRProvider) -> None:
    global _provider
    _provider = provider


def recognize_region(image, region: Region) -> OCRResult:
    return _provider.recognize_region(image, region)
