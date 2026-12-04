"""
Экспериментальное сравнение подходов (Блок 34).
Сравнение трёх методов распознавания:
  Метод 1: OCR без фильтрации (каждый результат = событие)
  Метод 2: OCR + простое голосование по частоте
  Метод 3: Разработанный алгоритм (нормализация + валидация + similarity +
           взвешенный score + временная стабилизация + подавление дублей)
"""

import time
from collections import Counter
from filtering.normalizer import PlateNormalizer
from filtering.validator import PlateValidator
from filtering.similarity import SimilarityGrouper
from filtering.scorer import HypothesisScorer
from ocr.tesseract_engine import OCRResult


class ExperimentResult:
    """Результат одного эксперимента."""

    def __init__(self, method_name: str):
        self.method_name = method_name
        self.total_ocr_results = 0
        self.unique_plates = 0
        self.false_plates = 0
        self.duplicates = 0
        self.correct_plates = 0
        self.wrong_access_decisions = 0
        self.processing_time = 0.0
        self.details = []

    def to_dict(self) -> dict:
        return {
            "method": self.method_name,
            "total_ocr": self.total_ocr_results,
            "unique_plates": self.unique_plates,
            "false_plates": self.false_plates,
            "duplicates": self.duplicates,
            "correct_plates": self.correct_plates,
            "wrong_access": self.wrong_access_decisions,
            "time_ms": round(self.processing_time * 1000, 2),
        }


class ExperimentComparator:
    """Сравнение трёх методов на одном наборе OCR-результатов."""

    def __init__(self, allowed_plates=None, ground_truth_plate: str = None):
        self.allowed_plates = set(allowed_plates or [])
        self.ground_truth_plate = ground_truth_plate
        self.normalizer = PlateNormalizer()
        self.validator = PlateValidator()
        self.grouper = SimilarityGrouper()
        self.scorer = HypothesisScorer()

    def run_comparison(self, ocr_results_per_frame) -> list[ExperimentResult]:
        """
        Запускает сравнение на наборе результатов одного проезда.
        ocr_results_per_frame: список списков (plate_text, confidence) по кадрам.
        Возвращает список ExperimentResult.
        """
        method1 = self._method1_raw_ocr(ocr_results_per_frame)
        method2 = self._method2_frequency_vote(ocr_results_per_frame)
        method3 = self._method3_full_algorithm(ocr_results_per_frame)
        return [method1, method2, method3]

    def _is_expected_allowed(self) -> bool:
        if self.ground_truth_plate is not None:
            return self.ground_truth_plate in self.allowed_plates
        return bool(self.allowed_plates)

    def _method1_raw_ocr(self, frames) -> ExperimentResult:
        """Метод 1: OCR без фильтрации. Каждый непустой результат = отдельное событие."""
        result = ExperimentResult("Метод 1: Без фильтрации")
        start = time.time()

        all_plates = []
        expected_allowed = self._is_expected_allowed()

        for frame_results in frames:
            for plate_text, conf in frame_results:
                result.total_ocr_results += 1
                all_plates.append(plate_text)
                if self.ground_truth_plate and plate_text != self.ground_truth_plate:
                    result.false_plates += 1
                decision_allowed = plate_text in self.allowed_plates
                if decision_allowed != expected_allowed:
                    result.wrong_access_decisions += 1

        unique = set(all_plates)
        result.unique_plates = len(unique)
        result.duplicates = max(0, len(all_plates) - 1) if all_plates else 0
        if self.ground_truth_plate:
            result.correct_plates = 1 if self.ground_truth_plate in unique else 0
        else:
            result.correct_plates = sum(1 for p in unique if p in self.allowed_plates)
            result.false_plates = sum(1 for p in unique if p not in self.allowed_plates)
        result.processing_time = time.time() - start
        return result

    def _method2_frequency_vote(self, frames) -> ExperimentResult:
        """Метод 2: Простое голосование по частоте (без нормализации и валидации)."""
        result = ExperimentResult("Метод 2: Голосование по частоте")
        start = time.time()

        counter = Counter()
        for frame_results in frames:
            for plate_text, conf in frame_results:
                result.total_ocr_results += 1
                counter[plate_text] += 1

        result.unique_plates = len(counter)
        result.duplicates = sum(c - 1 for c in counter.values() if c > 1)
        expected_allowed = self._is_expected_allowed()

        if counter:
            most_common = counter.most_common(1)[0][0]
            result.details.append(most_common)
            if self.ground_truth_plate:
                if most_common == self.ground_truth_plate:
                    result.correct_plates = 1
                else:
                    result.false_plates = 1
            else:
                if most_common in self.allowed_plates:
                    result.correct_plates = 1
                else:
                    result.false_plates = 1

            decision_allowed = most_common in self.allowed_plates
            if decision_allowed != expected_allowed:
                result.wrong_access_decisions = 1

        result.processing_time = time.time() - start
        return result

    def _method3_full_algorithm(self, frames) -> ExperimentResult:
        """Метод 3: Полный алгоритм фильтрации и стабилизации."""
        result = ExperimentResult("Метод 3: Полный алгоритм")
        start = time.time()

        all_normalized: list[OCRResult] = []
        base_ts = time.time()
        for idx, frame_results in enumerate(frames):
            for plate_text, conf in frame_results:
                result.total_ocr_results += 1
                clean = self.normalizer.full_normalize(plate_text)
                if self.validator.is_valid_format(clean):
                    all_normalized.append(
                        OCRResult(
                            text=clean,
                            confidence=float(conf),
                            image_quality=float(conf),
                            timestamp=base_ts + idx * 0.2,
                            strategy="frame",
                        )
                    )

        expected_allowed = self._is_expected_allowed()

        if not all_normalized:
            if expected_allowed:
                result.wrong_access_decisions = 1
            result.processing_time = time.time() - start
            return result

        groups = self.grouper.group_plates(all_normalized)
        best_results = self.scorer.select_best_groups(groups)

        if best_results:
            plate, score, count = best_results[0]
            result.unique_plates = len(best_results)
            # Благодаря подавлению дублей формируется 1 событие вместо len(all_normalized)
            result.duplicates = 0
            result.details.append((plate, score, count))

            if self.ground_truth_plate:
                if plate == self.ground_truth_plate:
                    result.correct_plates = 1
                else:
                    result.false_plates = 1
            else:
                if plate in self.allowed_plates:
                    result.correct_plates = 1
                else:
                    result.false_plates = 1

            decision_allowed = plate in self.allowed_plates
            if decision_allowed != expected_allowed:
                result.wrong_access_decisions = 1

        result.processing_time = time.time() - start
        return result


if __name__ == "__main__":
    # Демонстрационное сравнение (Блоки 34 и 36)
    scenario_allowed = [
        [("1234AB-7", 82), ("1234A87", 74)],
        [("1234 AB7", 89), ("1234AB1", 61)],
        [("BY 1234AB7", 91), ("1234A8-7", 76)],
        [("1234AB7", 94), ("I234AB7", 68)],
        [("1234АВ7", 92), ("1234ZZ7", 55)],
    ]
    comp = ExperimentComparator(allowed_plates=["1234АВ7"], ground_truth_plate="1234АВ7")
    print("=== Экспериментальное сравнение алгоритмов (Блок 34) ===")
    for res in comp.run_comparison(scenario_allowed):
        print(res.to_dict())
