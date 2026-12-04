"""
Оценка гипотез номерного знака (Блок 14).
Взвешенная формула: S = w1*F + w2*C + w3*V + w4*Q
  F — частота появления и подтверждённость
  C — средняя OCR confidence
  V — временная стабильность
  Q — качество изображения
"""

import time
from typing import Union, Optional
from ocr.tesseract_engine import OCRResult
import config

PlateEntry = Union[tuple[str, float, str], OCRResult]


class HypothesisScorer:
    """Оценка и выбор лучшей гипотезы номера."""

    def __init__(self) -> None:
        self.w_freq: float = config.W_FREQUENCY
        self.w_conf: float = config.W_CONFIDENCE
        self.w_stab: float = config.W_STABILITY
        self.w_qual: float = config.W_QUALITY

    def score_group_detailed(
        self, group: list[PlateEntry], window_sec: Optional[float] = None
    ) -> dict:
        """
        Оценивает группу похожих результатов и возвращает детальную статистику.
        """
        if not group:
            return {
                "plate": "",
                "score": 0.0,
                "count": 0,
                "group_count": 0,
                "avg_confidence": 0.0,
                "avg_quality": 0.0,
                "time_span": 0.0,
            }

        plate_data: dict[str, dict] = {}
        now = time.time()
        all_timestamps: list[float] = []

        for entry in group:
            if isinstance(entry, tuple):
                plate, confidence, strategy = entry
                quality = float(confidence)
                timestamp = now
            else:
                plate = entry.text
                confidence = float(entry.confidence)
                strategy = entry.strategy
                quality = float(getattr(entry, "image_quality", confidence))
                timestamp = float(getattr(entry, "timestamp", now))

            all_timestamps.append(timestamp)
            if plate not in plate_data:
                plate_data[plate] = {
                    "count": 0,
                    "total_confidence": 0.0,
                    "total_quality": 0.0,
                    "strategies": set(),
                    "timestamps": [],
                }
            d = plate_data[plate]
            d["count"] += 1
            d["total_confidence"] += confidence
            d["total_quality"] += quality
            d["strategies"].add(strategy)
            d["timestamps"].append(timestamp)

        total_group_count = len(group)
        best_plate = ""
        best_score = -1.0

        for plate, data in plate_data.items():
            score = self._calculate_score(data, total_group_count, window_sec)
            if score > best_score:
                best_score = score
                best_plate = plate

        best_data = plate_data[best_plate]
        avg_conf = best_data["total_confidence"] / max(best_data["count"], 1)
        avg_qual = best_data["total_quality"] / max(best_data["count"], 1)
        span = (max(all_timestamps) - min(all_timestamps)) if len(all_timestamps) >= 2 else 0.0

        return {
            "plate": best_plate,
            "score": round(max(0.0, best_score), 2),
            "count": best_data["count"],
            "group_count": total_group_count,
            "avg_confidence": round(avg_conf, 2),
            "avg_quality": round(avg_qual, 2),
            "time_span": round(span, 3),
        }

    def score_group(
        self, group: list[PlateEntry], window_sec: Optional[float] = None
    ) -> tuple[str, float, int]:
        """
        Оценивает группу похожих результатов.
        Возвращает (лучший_номер, оценка, количество_подтверждений).
        """
        res = self.score_group_detailed(group, window_sec)
        return res["plate"], res["score"], res["count"]

    def _calculate_score(
        self, data: dict, total_group_count: int, window_sec: Optional[float] = None
    ) -> float:
        """S = w1*F + w2*C + w3*V + w4*Q. Все компоненты [0, 100]."""
        min_req = max(getattr(config, "MIN_CONFIRMATION_COUNT", 3), 1)
        consensus = data["count"] / max(total_group_count, 1)
        maturity = min(1.0, total_group_count / min_req)
        freq_score = consensus * maturity * 100.0

        conf_score = min(data["total_confidence"] / max(data["count"], 1), 100.0)

        if len(data["timestamps"]) >= 2:
            time_span = max(data["timestamps"]) - min(data["timestamps"])
            w = max(window_sec or config.STABILIZATION_WINDOW_SEC, 0.05)
            stab_score = min(time_span / w, 1.0) * 100.0
        else:
            stab_score = 0.0

        qual_score = min(data["total_quality"] / max(data["count"], 1), 100.0)

        return (
            self.w_freq * freq_score
            + self.w_conf * conf_score
            + self.w_stab * stab_score
            + self.w_qual * qual_score
        )

    def select_best_groups(
        self, groups: list[list[PlateEntry]], window_sec: Optional[float] = None
    ) -> list[tuple[str, float, int]]:
        """Выбирает лучшую гипотезу из каждой группы."""
        results: list[tuple[str, float, int]] = []
        for group in groups:
            plate, score, count = self.score_group(group, window_sec)
            if plate:
                results.append((plate, score, count))
        results.sort(key=lambda x: x[1], reverse=True)
        return results
