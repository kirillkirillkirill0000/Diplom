"""
Временная стабилизация номерных знаков (Блок 15).
Собирает OCR-наблюдения за временное окно, группирует похожие гипотезы,
проверяет межкадровый консенсус и взвешенный score для достижения ~99% точности
при минимальной задержке подтверждения.
"""

import time
from typing import Optional
import config
from ocr.tesseract_engine import OCRResult
from filtering.similarity import SimilarityGrouper
from filtering.scorer import HypothesisScorer

Observation = tuple[str, float, float, str, float, Optional[int]]  # plate, conf, quality, strategy, ts, frame_id


class PlateStabilizer:
    """
    Временная стабилизация распознанных номеров.
    За окно STABILIZATION_WINDOW_SEC собирает наблюдения,
    затем is_stable() определяет, готов ли номер к подтверждению.
    """

    def __init__(self) -> None:
        self.window_sec: float = config.STABILIZATION_WINDOW_SEC
        self.min_count: int = config.MIN_CONFIRMATION_COUNT
        self.min_score: float = config.MIN_SCORE
        self.min_consensus: float = getattr(config, "MIN_CONSENSUS_RATIO", 0.60)
        self.fast_track_conf: float = getattr(config, "FAST_TRACK_CONFIDENCE", 82.0)
        self.grouper = SimilarityGrouper()
        self.scorer = HypothesisScorer()
        self._buffers: dict[int, list[Observation]] = {}
        self._confirmed: dict[int, tuple[str, float, float]] = {}
        self._last_details: dict[int, dict] = {}

    def add_observation(
        self, track_id: int, plate: str,
        confidence: float = 0, quality: float = 0, strategy: str = "",
        frame_id: Optional[int] = None,
    ) -> None:
        """Добавляет наблюдение номера для конкретного трека."""
        now = time.time()
        if track_id not in self._buffers:
            self._buffers[track_id] = []
        self._buffers[track_id].append(
            (plate, float(confidence), float(quality), strategy, now, frame_id)
        )

    def _get_window_observations(self, track_id: int) -> list[Observation]:
        """Возвращает наблюдения в пределах временного окна."""
        if track_id not in self._buffers:
            return []
        now = time.time()
        return [obs for obs in self._buffers[track_id] if now - obs[4] <= self.window_sec]

    def get_best_hypothesis(self, track_id: int) -> Optional[dict]:
        """
        Группирует текущие наблюдения в окне и возвращает лучшую гипотезу
        даже до достижения порогов стабилизации.
        """
        observations = self._get_window_observations(track_id)
        if not observations:
            return None

        ocr_entries = [
            OCRResult(
                text=obs[0],
                confidence=obs[1],
                image_quality=obs[2],
                strategy=obs[3],
                timestamp=obs[4],
                frame_id=obs[5] or 0,
            )
            for obs in observations
        ]
        groups = self.grouper.group_plates(ocr_entries)
        best_detail: Optional[dict] = None
        for group in groups:
            detail = self.scorer.score_group_detailed(group, self.window_sec)
            distinct_frames = len({e.frame_id for e in group if e.frame_id})
            detail["distinct_frames"] = distinct_frames
            detail["consensus"] = round(detail["count"] / max(detail["group_count"], 1), 3)
            if best_detail is None or detail["score"] > best_detail["score"]:
                best_detail = detail

        if best_detail:
            self._last_details[track_id] = best_detail
        return best_detail

    def is_stable(self, track_id: int) -> tuple[Optional[str], float, int]:
        """
        Проверяет, стабилизировался ли номер для данного трека.
        Требует:
          - достаточное количество наблюдений (>= min_count)
          - высокий итоговый score (>= min_score)
          - доминирующий консенсус победителя (>= min_consensus), чтобы исключить спорные случаи 6/8 и 1/7
        Возвращает (plate, score, count) или (None, 0, 0).
        """
        observations = self._get_window_observations(track_id)
        if len(observations) < self.min_count:
            return None, 0, 0

        best = self.get_best_hypothesis(track_id)
        if not best or not best["plate"]:
            return None, 0, 0

        if best["group_count"] < self.min_count:
            return None, 0, 0

        if best["consensus"] < self.min_consensus:
            return None, 0, 0

        # Если наблюдения пришли из нескольких кадров и уверенность высока —
        # допускаем быстрое подтверждение даже при небольшом time_span (< 1 сек)
        fast_track_ok = (
            best.get("distinct_frames", 0) >= 2
            and best["avg_confidence"] >= self.fast_track_conf
            and best["consensus"] >= 0.70
        )
        if best["score"] >= self.min_score or fast_track_ok:
            return best["plate"], best["score"], best["count"]
        return None, 0, 0

    def get_last_details(self, track_id: int) -> dict:
        """Возвращает детальную статистику последней лучшей гипотезы трека."""
        return self._last_details.get(track_id, {})

    def confirm_passage(self, track_id: int) -> tuple[Optional[str], float, int]:
        """Фиксирует подтверждённый номер как событие проезда."""
        plate, score, count = self.is_stable(track_id)
        if plate:
            self._confirmed[track_id] = (plate, score, time.time())
            self._buffers.pop(track_id, None)
            return plate, score, count
        return None, 0, 0

    def is_confirmed(self, track_id: int) -> bool:
        return track_id in self._confirmed

    def get_confirmed(self, track_id: int) -> Optional[tuple[str, float, float]]:
        return self._confirmed.get(track_id)

    def cleanup_expired(self) -> None:
        now = time.time()
        expired = [
            tid for tid, obs in self._buffers.items()
            if all(now - o[4] > self.window_sec * 3 for o in obs)
        ]
        for tid in expired:
            self._buffers.pop(tid, None)
            self._last_details.pop(tid, None)

    def reset_track(self, track_id: int) -> None:
        self._buffers.pop(track_id, None)
        self._confirmed.pop(track_id, None)
        self._last_details.pop(track_id, None)

    def clear(self) -> None:
        self._buffers.clear()
        self._confirmed.clear()
        self._last_details.clear()

    def get_all_candidates(self) -> dict[int, dict]:
        result: dict[int, dict] = {}
        for track_id in self._buffers:
            plate, score, count = self.is_stable(track_id)
            if plate:
                result[track_id] = {"plate": plate, "score": score, "count": count}
        return result
